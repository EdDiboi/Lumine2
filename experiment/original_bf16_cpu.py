"""Run one cold Genshin observation on the original checkpoint with Linux MLX CPU."""

import argparse
import faulthandler
import json
from pathlib import Path
import platform
from time import perf_counter

import mlx.core as mx
from PIL import Image

from fetch_checkpoint import FILES, ORIGINAL_REVISION, ORIGINAL_SHARDS, verified
from lumine2_client.model.action_protocol import NUM_CHUNK, parse_output
from sash.apple_backend import AppleBackend


def milestone(directory, stage, evidence):
    if directory is not None:
        staging = directory / (stage + ".tmp")
        staging.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
        staging.replace(directory / (stage + ".json"))
    print(json.dumps(evidence, ensure_ascii=False), flush=True)


def run(checkpoint, screenshot, progress_directory=None):
    if platform.system() != "Linux" or not mx.is_available(mx.cpu):
        raise RuntimeError("This validation requires Linux MLX CPU")
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(0)
    if progress_directory is not None:
        progress_directory.mkdir(exist_ok=True, parents=True)
    for name, (size, digest) in (FILES | ORIGINAL_SHARDS).items():
        if not verified(checkpoint / name, size, digest):
            raise ValueError(f"Original trained checkpoint verification failed for {name}")
    print(f"Verified LumineResearch/Lumine2 at {ORIGINAL_REVISION}", flush=True)

    started = perf_counter()
    backend = AppleBackend(checkpoint, action_temperature=0, seed=42)
    load_seconds = perf_counter() - started
    runtime = backend.runtime_info
    print(f"Loaded after {load_seconds:.3f} s: {runtime}", flush=True)
    if (runtime["output_weight_dtype"] != "bfloat16" or "output_weight_bits" in runtime
            or runtime["device"] != str(mx.Device(mx.cpu))):
        raise ValueError(f"Unexpected runtime for original BF16 on CPU: {runtime}")

    milestone(progress_directory, "loaded", {
        "revision": ORIGINAL_REVISION, "runtime": runtime, "load_seconds": round(load_seconds, 3),
    })

    # Reduce the observation to two visual tokens for this CPU smoke test.
    with Image.open(screenshot) as source:
        frame = source.convert("RGB").resize((64, 32), Image.Resampling.LANCZOS)
    backend.processor.image_processor.min_pixels = 1024
    backend.processor.image_processor.max_pixels = 2048
    backend.reset()
    print("Starting cold, greedy Instant turn on the 64 x 32 combat observation", flush=True)
    started = perf_counter()
    reply = backend.generate("请继续游玩原神。", frame, max_tokens=16)
    thought, actions = parse_output(reply)
    turn_seconds = perf_counter() - started
    if thought or len(actions) != NUM_CHUNK or backend.last_metrics["cached_prefix_tokens"] != 0:
        raise ValueError(f"Expected a cold Instant reply with six parsed action slices: {reply!r}")

    milestone(progress_directory, "generated", {
        "revision": ORIGINAL_REVISION, "runtime": runtime, "load_seconds": round(load_seconds, 3),
        "turn_seconds": round(turn_seconds, 3), "generation": backend.last_metrics,
        "reply": reply, "parsed_actions": actions,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("screenshot", type=Path)
    parser.add_argument("--progress-directory", type=Path, help="Write atomic evidence files after load and generation")
    args = parser.parse_args()
    # Periodic Python stacks identify the active model stage if the host reaches its time bound.
    faulthandler.dump_traceback_later(120, repeat=True)
    try:
        run(args.checkpoint, args.screenshot, args.progress_directory)
    finally:
        faulthandler.cancel_dump_traceback_later()
