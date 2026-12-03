"""Check a complete checkpoint through the Mac service and the saved-image Genshin client."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()
PORT = 18328
URL = f"http://127.0.0.1:{PORT}"
SCREENSHOT = ROOT / "server/tests/test_data/screenshots/room.png"


def serve(model_path):
    import mlx.core as mx
    from sash.apple_server import main

    print("MLX device details", mx.device_info(), flush=True)
    if not mx.is_available(mx.gpu) or "gpu" not in str(mx.default_device()).lower():
        raise RuntimeError(f"Expected native Metal, found {mx.default_device()}")
    # Bound recycled allocations on the 7 GiB guest. Live weights and compute are unchanged.
    mx.set_cache_limit(32 * 1024**2)
    main(["--model-path", model_path, "--host", "127.0.0.1", "--port", str(PORT), "--seed", "42"])


def cli(frame_height, screenshot):
    import requests
    from lumine2_client.run import main

    def report_timing(response, **kwargs):
        if response.url.endswith("/v1/frames"):
            header = response.headers.get("X-Evaluation-Timing")
            if header:
                print("Frame timing from the service", header, flush=True)
        return response

    # Observe the real response header while the normal CLI handles requests and actions.
    class ObservedSession(requests.Session):
        def __init__(self):
            super().__init__()
            self.hooks["response"].append(report_timing)

    requests.Session = ObservedSession
    sys.argv = ["lumine2_client", "--server-url", URL, "--game", "genshin_impact_en",
                "--check-server", str(screenshot), "--frame-height", str(frame_height)]
    main()


def stop(process):
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def trial(args):
    import psutil

    env = {**os.environ, "PYTHONPATH": os.pathsep.join(str(ROOT / name) for name in ("server", "client")),
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
           "MODEL_MAX_TOKENS": "96", "MODEL_TIMEOUT": str(args.turn_timeout), "PYTHONUNBUFFERED": "1"}
    started = time.monotonic()
    server = subprocess.Popen([sys.executable, str(SCRIPT), "--serve", str(args.model_path.resolve())], env=env)
    client = None
    next_report = started
    process = psutil.Process(server.pid)

    def monitor(stage, deadline):
        nonlocal next_report
        if server.poll() is not None:
            raise RuntimeError(f"Service exited during {stage} with status {server.returncode}")
        now = time.monotonic()
        if now >= deadline:
            raise TimeoutError(f"Timed out during {stage} after {now - started:.1f} s of the trial")
        if now >= next_report:
            print(f"{stage}: elapsed={now - started:.1f}s service_rss={process.memory_info().rss} "
                  f"system_available={psutil.virtual_memory().available} swap_used={psutil.swap_memory().used}",
                  flush=True)
            next_report = now + 20

    try:
        while True:
            monitor("checkpoint load", started + args.load_timeout)
            try:
                with urlopen(URL + "/health", timeout=2) as response:
                    health = json.load(response)
                break
            except OSError:
                time.sleep(1)
        print("Ready after %.1f s" % (time.monotonic() - started), json.dumps(health, sort_keys=True), flush=True)
        runtime = health["runtime"]
        if (health["transport"] != "jpeg-v1" or runtime["framework"] != "MLX"
                or "gpu" not in runtime["device"].lower() or runtime.get("output_weight_bits") != 4):
            raise RuntimeError(f"Expected the full converted 4-bit Metal service, got {runtime}")
        expected_sampling = {"action_temperature": 1.0, "action_top_p": 0.99,
                             "reasoning_temperature": 1.0, "reasoning_top_p": 0.95, "seed": 42}
        if {k: health.get(k) for k in expected_sampling} != expected_sampling:
            raise RuntimeError(f"Unexpected sampler settings in health response: {health}")
        with tempfile.TemporaryFile() as log:
            cmd = [sys.executable, str(SCRIPT), "--client", str(args.frame_height), str(args.screenshot.resolve())]
            client = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + args.turn_timeout + 5
            try:
                while client.poll() is None:
                    monitor("Genshin saved-image turn", deadline)
                    time.sleep(1)
            finally:
                stop(client)
                log.seek(0)
                output = log.read().decode(errors="replace")
                print(output, end="", flush=True)
            if client.returncode != 0:
                raise RuntimeError(f"Saved-image client exited with status {client.returncode}")
            width = args.frame_height * 16 // 9
            if f"Sent a {width} x {args.frame_height} JPEG. Received 6 action slices" not in output:
                raise RuntimeError("Client did not report six parsed action slices at the requested resolution")
            if "Frame timing from the service" not in output:
                raise RuntimeError("Missing model timing on the generated frame")
    finally:
        stop(client)
        stop(server)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--serve":
        serve(sys.argv[2])
    elif len(sys.argv) == 4 and sys.argv[1] == "--client":
        cli(int(sys.argv[2]), sys.argv[3])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("model_path", type=Path)
        parser.add_argument("--screenshot", type=Path, default=SCREENSHOT)
        parser.add_argument("--frame-height", type=int, choices=[360, 540, 720], default=360)
        parser.add_argument("--load-timeout", type=int, default=420, help="Maximum seconds to wait for the model")
        parser.add_argument("--turn-timeout", type=int, default=900, help="Maximum seconds for the request")
        trial(parser.parse_args())
