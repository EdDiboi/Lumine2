"""Measure frame preprocessing, HTTP, model generation and action parsing at a chosen rate."""

import argparse
from contextlib import nullcontext, redirect_stdout
import json
import math
import os
import platform
from statistics import fmean
import sys
import time

import cv2

from support import ColorModel, SCREENSHOTS, fixture_app, serve
from lumine2_client.cli import build_system_prompt, load_prompt
from lumine2_client.model.action_protocol import (
    DEFAULT_FRAME_HEIGHT, FRAME_HEIGHTS, OBS_FPS, frame_dimensions, parse_output,
)
from lumine2_client.model.client import make_model_client
from lumine2_client.model.inference import process_frame


def percentiles(values):
    """Nearest-rank percentiles, including for small samples."""
    values = sorted(values)
    return {
        f"p{p}": round(values[math.ceil(len(values) * p / 100) - 1], 3)
        for p in (50, 95, 99)
    }


def benchmark(args):
    images = [cv2.imread(str(SCREENSHOTS / name)) for name in ("room.png", "corridor.png")]
    if any(image is None for image in images):
        raise RuntimeError("Cannot read the repository screenshot fixtures")
    if args.server_url:
        endpoint = nullcontext(args.server_url)
    else:
        endpoint = serve(fixture_app(ColorModel(), os.environ.get("MODEL_API_KEY")))
    totals, requests, encode, sizes = [], [], [], []
    server_metrics = {key: [] for key in (
        "server_total_ms", "generate_ms", "image_decode_ms", "vision_ms", "prefill_ms", "decode_ms",
        "input_tokens", "cached_prefix_tokens", "output_tokens", "peak_memory_bytes",
    )}
    misses = 0
    with endpoint as url, make_model_client(url) as client:
        config = client.check_server_config()
        prompt = build_system_prompt(load_prompt("genshin_impact_en", client.mode),
                                     "Progress through the main storyline",
                                     config.get("reasoning_history_rounds"))
        client.reset(system=prompt)
        system = {"role": "system", "content": prompt}
        period = 1 / args.rate_hz if args.rate_hz else 0
        deadline = time.perf_counter()
        for i in range(args.warmup + args.samples):
            start = time.perf_counter()
            if i == args.warmup:
                measured_start = deadline = start
            image = process_frame(images[i % len(images)], quality=args.jpeg_quality,
                                  frame_height=args.frame_height)
            encoded = time.perf_counter()
            reply = client.complete_frame(image, system, observation_index=i)
            _, slices = parse_output(reply)
            if len(slices) != 6:
                raise RuntimeError("Expected six parsed action slices")
            finished = time.perf_counter()
            latency = (finished - start) * 1000
            if i >= args.warmup:
                timing = client.last_request_timing
                totals.append(latency)
                requests.append((timing["response_received_monotonic"] - timing["request_started_monotonic"]) * 1000)
                encode.append((encoded - start) * 1000)
                sizes.append(timing["request_bytes"])
                misses += latency > 1000 / OBS_FPS
                stages = timing.get("server_timing", {})
                for key, values in server_metrics.items():
                    value = stages.get(key)
                    if type(value) in (int, float) and math.isfinite(value) and value >= 0:
                        values.append(value)
            if period:
                # Anchor to the target cadence so scheduler oversleep does not
                # accumulate. A slow generation starts the next turn fresh.
                deadline = max(deadline + period, finished)
                time.sleep(max(0, deadline - time.perf_counter()))
        elapsed = time.perf_counter() - measured_start
        result = {
            "source": "supplied server" if args.server_url else "loopback deterministic model",
            "system": platform.system(),
            "architecture": platform.machine(),
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "server_policy": config,
            "transport": config.get("transport", "json"),
            "mode": client.mode,
            "images": ["room.png", "corridor.png"],
            "encoded_resolution": list(frame_dimensions(args.frame_height)),
            "samples": args.samples,
            "warmup": args.warmup,
            "jpeg_quality": args.jpeg_quality,
            "paced_hz": args.rate_hz,
            "measured_seconds": round(elapsed, 3),
            "completed_hz": round(args.samples / elapsed, 3),
            "frame_to_parsed_action_ms": percentiles(totals),
            "image_encode_ms": percentiles(encode),
            "request_round_trip_ms": percentiles(requests),
            "requests_over_200_ms": misses,
            "mean_request_body_bytes": round(fmean(sizes)),
            "request_body_mbit_per_second": round(sum(sizes) * 8 / elapsed / 1e6, 3),
        }
        for key, values in server_metrics.items():
            if values:
                label = key if key.startswith("server_") else "server_" + key
                result[label] = max(values) if key == "peak_memory_bytes" else percentiles(values)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-url", help="Live server URL. For TLS use REQUESTS_CA_BUNDLE and MODEL_API_KEY.")
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--rate-hz", type=float, default=5, help="Target frequency, or 0 for unpaced throughput")
    parser.add_argument("--jpeg-quality", type=int, default=95, choices=range(1, 101), metavar="1-100")
    parser.add_argument("--frame-height", type=int, default=DEFAULT_FRAME_HEIGHT, choices=FRAME_HEIGHTS)
    args = parser.parse_args()
    if args.samples < 1 or args.warmup < 0 or not math.isfinite(args.rate_hz) or args.rate_hz < 0:
        parser.error("samples must be positive and warmup and rate-hz must be nonnegative")
    with redirect_stdout(sys.stderr):
        report = benchmark(args)
    print(json.dumps(report, indent=2))
