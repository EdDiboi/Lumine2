"""Replay numbered 720p PNGs through a local MLX checkpoint in Instant mode.

Run once with --root pointing at a baseline checkout and --output baseline.json.
Repeat with the target checkout and --reference baseline.json to check every
input, sampled token sequence and block of compact verifier scores. No game,
input devices or HTTP service are involved.
"""

import argparse
from contextlib import redirect_stdout
from hashlib import sha256
from importlib.metadata import version
import io
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Checkout supplying both server and client")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--frames-dir", type=Path, required=True, help="Directory with 000.png, 001.png, ...")
    parser.add_argument("--offset", type=int, default=85)
    parser.add_argument("--frames", type=int, default=26)
    parser.add_argument("--history", type=int, default=2, help="Window including the current frame (2–135)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True, help="New JSON report")
    parser.add_argument("--reference", type=Path, help="Compare with a previous report")
    args = parser.parse_args()
    if args.frames < 3 or args.offset < 0:
        parser.error("Supply at least three frames and a nonnegative offset")
    if not 2 <= args.history <= 135:
        parser.error("History must be between 2 and 135 frames")
    if args.output.exists():
        parser.error("Choose a new output file")
    return args


def score_digest(blocks):
    """Include block boundaries so a different verification schedule is visible."""
    if not blocks:
        raise RuntimeError("The decoder did not verify any action scores")
    digest = sha256()
    for rows in blocks:
        digest.update(str(rows.shape).encode("ascii"))
        digest.update(rows.astype("<f4", copy=False).tobytes())
    return digest.hexdigest()


def replay(args):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    root = args.root.resolve()
    sys.path[:0] = [str(root / "server"), str(root / "client")]
    import cv2
    import mlx.core as mx
    import numpy as np
    from lumine2_client.cli import build_system_prompt, load_prompt
    from lumine2_client.model.action_protocol import parse_output
    from lumine2_client.model.inference import process_frame
    from sash import apple_backend
    from sash.apple_server import _decode_jpeg

    for function in (build_system_prompt, load_prompt, parse_output, process_frame, _decode_jpeg,
                     apple_backend.AppleBackend):
        module = sys.modules[function.__module__]
        if not Path(module.__file__).resolve().is_relative_to(root):
            raise RuntimeError(f"Loaded {module.__name__} outside the selected checkout")
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise RuntimeError("This benchmark requires Metal")
    mx.set_cache_limit(4 << 30)
    game = "genshin_impact_cn"
    config = json.loads((root / "client/config.json").read_text(encoding="utf-8"))
    with redirect_stdout(io.StringIO()):
        prompt = build_system_prompt(load_prompt(game, "instant"), config["games"][game]["instruction"], 0)
    settings = dict(history_frames=args.history, max_len=8192 if args.history == 2 else 131072,
                    seed=args.seed, draft_tokens=16, prefill_chunk=1024, action_temperature=1.0, action_top_p=0.99)
    backend = apple_backend.AppleBackend(args.model_path, **settings)
    verify = apple_backend._verify_draft
    blocks = []

    def record(rows, *pos, **kw):
        blocks.append(rows)
        return verify(rows, *pos, **kw)

    turns = []
    with patch.object(apple_backend, "_verify_draft", record):
        for i in range(args.frames):
            index = args.offset + i
            image = cv2.imread(str(args.frames_dir / f"{index:03}.png"))
            if image is None or image.shape != (720, 1280, 3):
                raise ValueError(f"Expected a 1280 x 720 PNG at frame {index}")
            blocks.clear()
            mx.synchronize()
            start = perf_counter()
            jpeg = process_frame(image, 95, frame_height=720)
            reply = backend.generate(prompt, _decode_jpeg(jpeg), 512, observation_index=i)
            thought, slices = parse_output(reply)
            wall_ms = (perf_counter() - start) * 1000
            if thought or len(slices) != 6:
                raise ValueError(f"Expected six Instant slices at frame {index}")
            tokens = np.asarray(backend._recent_replies[-1], dtype="<i4")
            turns.append(dict(index=index, jpeg=sha256(jpeg).hexdigest(), tokens=sha256(tokens.tobytes()).hexdigest(),
                              slices=sha256(json.dumps(slices, separators=(",", ":")).encode()).hexdigest(),
                              logits=score_digest(blocks), scores=sum(r.size for r in blocks),
                              wall_ms=round(wall_ms, 3), **backend.last_metrics))

    # Omit the first two turns. Longer windows can include both appends and slides.
    warm = [turn["wall_ms"] for turn in turns[2:]]
    summary = {"slides" if args.history == 2 else "warm_turns": len(warm),
               "p50_ms": round(float(np.median(warm)), 3), "p95_ms": round(float(np.percentile(warm, 95)), 3)}
    return dict(settings=settings, prompt=sha256(prompt.encode()).hexdigest(), mlx=mx.__version__,
                mlx_vlm=version("mlx-vlm"), model_config=sha256((args.model_path / "config.json").read_bytes()).hexdigest(),
                runtime=backend.runtime_info, summary=summary, turns=turns)


def compare(actual, reference):
    for field in ("settings", "prompt", "mlx", "mlx_vlm", "model_config"):
        if actual[field] != reference[field]:
            raise SystemExit(f"Different {field}")
    if len(actual["turns"]) != len(reference["turns"]):
        raise SystemExit("Different number of frames")
    for turn, expected in zip(actual["turns"], reference["turns"], strict=True):
        for field in ("index", "jpeg", "tokens", "slices", "logits"):
            if turn[field] != expected[field]:
                raise SystemExit(f"Mismatch at frame {turn['index']} in {field}")
    print(f"Matched all {len(actual['turns'])} turns and {sum(t['scores'] for t in actual['turns'])} scores")


if __name__ == "__main__":
    args = arguments()
    reference = json.loads(args.reference.read_text()) if args.reference else None
    report = replay(args)
    with args.output.open("x", encoding="utf-8") as output:
        print(json.dumps(report, indent=2), file=output)
    print(json.dumps(report["summary"]))
    if reference is not None:
        compare(report, reference)
