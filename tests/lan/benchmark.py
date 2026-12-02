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
from lumine2_client.model.action_protocol import OBS_FPS, parse_output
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
    model_ms = []
    misses = 0
    with endpoint as url, make_model_client(url) as client:
        config = client.check_server_config()
        prompt = build_system_prompt(load_prompt("genshin_impact_en", client.mode),
                                     "Progress through the main storyline",
                                     config.get("reasoning_history_rounds"))
        client.reset(system=prompt)
        system = {"role": "system", "content": prompt}
        for i in range(args.warmup + args.samples):
            if i == args.warmup:
                measured_start = time.perf_counter()
            start = time.perf_counter()
            image = process_frame(images[i % len(images)], quality=args.jpeg_quality)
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
                duration = timing.get("server_timing", {}).get("generate_ms")
                if duration is not None:
                    model_ms.append(duration)
            if args.rate_hz:
                time.sleep(max(0, 1 / args.rate_hz - (time.perf_counter() - start)))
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
            "encoded_resolution": [1280, 720],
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
        if model_ms:
            result["server_generate_ms"] = percentiles(model_ms)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-url", help="Live server URL. For TLS use REQUESTS_CA_BUNDLE and MODEL_API_KEY.")
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--rate-hz", type=float, default=5, help="Target frequency, or 0 for unpaced throughput")
    parser.add_argument("--jpeg-quality", type=int, default=95, choices=range(1, 101), metavar="1-100")
    args = parser.parse_args()
    if args.samples < 1 or args.warmup < 0 or not math.isfinite(args.rate_hz) or args.rate_hz < 0:
        parser.error("samples must be positive and warmup and rate-hz must be nonnegative")
    with redirect_stdout(sys.stderr):
        report = benchmark(args)
    print(json.dumps(report, indent=2))
