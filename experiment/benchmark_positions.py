"""Time Qwen3.5 rotary position construction at full 720p history sizes.

Each sample includes creating MLX input IDs, checking the cached prefix and
evaluating the position tensor. Each timed image contributes 880 vision tokens.
"""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import random
from statistics import median
import sys
from time import perf_counter_ns
from types import SimpleNamespace

import mlx.core as mx
from mlx_vlm.models.qwen3_5.language import LanguageModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from sash import special_tokens as st
from sash.apple_backend import AppleBackend, _Prefix


class PositionModel:
    """Use the pinned model's position method and the released checkpoint's image layout."""

    get_rope_index = LanguageModel.get_rope_index
    config = SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2),
                             image_token_id=st.IMAGE_PAD_ID, video_token_id=248057,
                             vision_start_token_id=st.VISION_START_ID)


def make_case(backend, grids, system_tokens, text_per_image, trailing_tokens):
    token_ids = [2] * system_tokens
    for image_index, (temporal, height, width) in enumerate(grids):
        if image_index == len(grids) - 1:
            # The cached assistant reply is followed by text and the new image.
            prefix_length = len(token_ids) - trailing_tokens
        image_tokens = temporal * height * width // 4
        token_ids.extend([st.VISION_START_ID] + [st.IMAGE_PAD_ID] * image_tokens + [st.VISION_END_ID])
        token_ids.extend([2] * text_per_image)
    observations = [SimpleNamespace(grid=grid) for grid in grids]
    serials = tuple(range(1, len(grids) + 1))
    prefix_ids = token_ids[:prefix_length]
    _, prefix_delta = backend.lm.get_rope_index(mx.array([prefix_ids]), mx.array(grids[:-1]))
    prefix = _Prefix(prefix_ids, serials[:-1], [], prefix_length + prefix_delta.item())

    def full_positions():
        ids = mx.array([token_ids], dtype=mx.int32)
        positions, delta = backend.lm.get_rope_index(ids, mx.array(grids, dtype=mx.int32))
        if not prefix.matches(token_ids, serials):
            raise AssertionError("Expected a matching cached prefix")
        return positions[..., prefix_length:], len(token_ids) + delta.item()

    def cached_positions():
        backend._turn_prefix = prefix
        ids = mx.array([token_ids], dtype=mx.int32)
        _, start, cached, positions, next_position = backend._resume(
            token_ids, serials, system_tokens + 1, ids, observations)
        if start != prefix_length or cached != prefix_length:
            raise AssertionError("Expected to reuse the full cached prefix")
        return positions, next_position

    full, full_next = full_positions()
    cached, cached_next = cached_positions()
    if full_next != cached_next or not mx.array_equal(full, cached).item():
        raise AssertionError("Cached rotary positions differ from the full Qwen3.5 calculation")
    return full_positions, cached_positions, len(token_ids), len(token_ids) - prefix_length


def benchmark(repeats):
    backend = AppleBackend.__new__(AppleBackend)
    backend.mx = mx
    backend.lm = PositionModel()
    rng = random.Random(42)
    for _ in range(60):
        grids = [(1, rng.choice((2, 4, 6, 8)), rng.choice((2, 4, 6, 8))) for _ in range(rng.randrange(2, 10))]
        text_tokens = rng.randrange(3, 65)
        make_case(backend, grids, rng.randrange(1, 90), text_tokens, rng.randrange(1, text_tokens))

    cases = []
    for images in (120, 135):
        full, cached, tokens, suffix = make_case(backend, [(1, 44, 80)] * images, 1100, 35, 3)
        methods = [("full", full), ("cached", cached)]
        samples = {name: [] for name, _ in methods}
        for index in range(repeats):
            for name, evaluate in (methods if index % 2 == 0 else reversed(methods)):
                started = perf_counter_ns()
                positions, _ = evaluate()
                mx.eval(positions)
                samples[name].append(round((perf_counter_ns() - started) / 1e6, 3))
        cases.append({"images": images, "input_tokens": tokens, "suffix_tokens": suffix,
                      "median_ms": {name: median(values) for name, values in samples.items()},
                      "samples_ms": samples})
    return {"device": str(mx.default_device()), "platform": platform.platform(), "mlx": version("mlx"),
            "mlx_vlm": version("mlx-vlm"), "randomized_parity_cases": 60, "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "gpu"), help="Override the default MLX device")
    parser.add_argument("--repeats", type=int, default=11, help="Timed repetitions per method and history size")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.device:
        device = mx.cpu if args.device == "cpu" else mx.gpu
        if not mx.is_available(device):
            parser.error(f"MLX device {args.device} is unavailable")
        mx.set_default_device(device)
    print(json.dumps(benchmark(args.repeats), indent=2))
