"""Run one cold Genshin observation on the original checkpoint with Linux MLX CPU."""

import argparse
import json
from pathlib import Path
import platform
from time import perf_counter

import mlx.core as mx
from PIL import Image

from fetch_checkpoint import FILES, ORIGINAL_REVISION, ORIGINAL_SHARDS, verified
from lumine2_client.model.action_protocol import NUM_CHUNK, parse_output
from sash.apple_backend import AppleBackend


def run(checkpoint, screenshot):
    if platform.system() != "Linux" or not mx.is_available(mx.cpu):
        raise RuntimeError("This validation requires Linux MLX CPU")
    mx.set_default_device(mx.cpu)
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

    # Reduce the observation to two visual tokens for this CPU smoke test.
    with Image.open(screenshot) as source:
        frame = source.convert("RGB").resize((64, 32), Image.Resampling.LANCZOS)
    backend.processor.image_processor.min_pixels = 1024
    backend.processor.image_processor.max_pixels = 2048
    backend.reset()
    print("Starting cold, greedy Instant turn on the 64 x 32 combat observation", flush=True)
    started = perf_counter()
    reply = backend.generate("请继续游玩原神。", frame, max_tokens=32)
    thought, actions = parse_output(reply)
    turn_seconds = perf_counter() - started
    if thought or len(actions) != NUM_CHUNK or backend.last_metrics["cached_prefix_tokens"] != 0:
        raise ValueError(f"Expected a cold Instant reply with six parsed action slices: {reply!r}")

    print(json.dumps({"revision": ORIGINAL_REVISION, "runtime": runtime,
                      "load_seconds": round(load_seconds, 3), "turn_seconds": round(turn_seconds, 3),
                      "generation": backend.last_metrics, "reply": reply, "parsed_actions": actions},
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("screenshot", type=Path)
    args = parser.parse_args()
    run(args.checkpoint, args.screenshot)
