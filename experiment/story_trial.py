"""Measure the stock original-checkpoint story server, saved-image CLI and a two-frame replay."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlopen

import psutil


ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:18328"
EXPECTED = dict(reasoning=True, force_thinking_steps=120, action_window_frames=120,
                reasoning_history_rounds=15, max_len=131072, transport="jpeg-v1",
                action_temperature=1.0, action_top_p=0.99, reasoning_temperature=1.0,
                reasoning_top_p=0.95, seed=42)


def saved_cli(path):
    from unittest.mock import patch
    import requests
    from lumine2_client.run import main

    class MeasuredSession(requests.Session):
        def __init__(self):
            super().__init__()
            self.hooks["response"].append(self.measure)

        def measure(self, response, **kwargs):
            if response.url.endswith("/v1/frames") and response.ok:
                result = response.json()["choices"][0]["message"]["content"]
                print("Saved-image completion", json.dumps(result, ensure_ascii=False), flush=True)
                print("Saved-image timing", response.headers["X-Evaluation-Timing"], flush=True)

    with patch.object(requests, "Session", MeasuredSession):
        main(["--game", "genshin_impact_cn", "--server-url", URL, "--frame-height", "720",
              "--check-server", str(path)])


def reset_story(client):
    from lumine2_client.cli import build_system_prompt, load_prompt

    game = "genshin_impact_cn"
    instruction = json.loads((ROOT / "client/config.json").read_text())["games"][game]["instruction"]
    health = client.check_server_config()
    prompt = build_system_prompt(load_prompt(game, client.mode), instruction, health["reasoning_history_rounds"])
    client.reset(system=prompt)
    assert client.session_id
    return prompt


def replay(paths):
    import cv2
    from lumine2_client.model.action_protocol import parse_output
    from lumine2_client.model.client import make_model_client
    from lumine2_client.model.inference import process_frame

    with make_model_client(URL) as client:
        prompt = reset_story(client)
        for index, path in enumerate(paths):
            before = time.monotonic()
            jpeg = process_frame(cv2.imread(str(path)), 95, frame_height=720)
            response = client.complete_frame(jpeg, {"role": "system", "content": prompt}, observation_index=index)
            thought, slices = parse_output(response)
            timing = client.last_request_timing["server_timing"]
            assert len(slices) == 6 and timing["input_tokens"] > 880
            assert (timing["cached_prefix_tokens"] > 0) == (index == 1)
            print("Replay", json.dumps(dict(index=index, source_seconds=index * 0.2, image=path.name,
                  image_size=[1280, 720], seconds=time.monotonic() - before, thought=thought,
                  slices=slices, timing=timing), ensure_ascii=False), flush=True)


def terminate(proc):
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def trial(args):
    env = dict(os.environ, MODEL_FRAME_TIMEOUT=str(args.turn_seconds), PYTHONUNBUFFERED="1",
               MODEL_MAX_TOKENS="512")
    started = time.monotonic()
    next_report = started
    with ExitStack() as cleanup:
        launcher = ["bash", str(ROOT / "deploy/macos/start.sh")]
        if args.checkpoint_loading:
            launcher.extend(["--checkpoint-loading", args.checkpoint_loading])
        server = subprocess.Popen([*launcher,
                "--model-path", str(args.model_path.resolve()), "--port", "18328", "--reasoning",
                "--max-len", "131072", "--history-frames", "120", "--reasoning-history-rounds", "15",
                "--force-thinking-steps", "120", "--seed", "42"], env=env)
        cleanup.callback(terminate, server)
        process = psutil.Process(server.pid)

        def monitor(stage, deadline):
            nonlocal next_report
            now = time.monotonic()
            if now >= next_report:
                rss = process.memory_info().rss if server.poll() is None else None
                print("Host sample", json.dumps(dict(stage=stage, elapsed=round(now - started, 1),
                      server_rss=rss, available=psutil.virtual_memory().available,
                      swap_used=psutil.swap_memory().used)), flush=True)
                next_report = now + 10
            if server.poll() is not None:
                raise RuntimeError(f"Service exited in {stage} after {now - started:.1f}s with code {server.returncode}")
            if now >= deadline:
                raise TimeoutError(f"Trial time bound reached during {stage} after {now - started:.1f}s")

        while True:
            monitor("checkpoint load", started + args.load_seconds)
            try:
                with urlopen(URL + "/health", timeout=2) as resp:
                    health = json.load(resp)
                break
            except OSError:
                time.sleep(1)
        print("Server ready", round(time.monotonic() - started, 2), json.dumps(health), flush=True)
        assert {k: health.get(k) for k in EXPECTED} == EXPECTED, health
        runtime = health["runtime"]
        assert runtime["framework"] == "MLX" and "gpu" in runtime["device"]
        if args.precision == "bf16":
            assert runtime["output_weight_dtype"] == "bfloat16" and "output_weight_bits" not in runtime
        else:
            assert runtime["output_weight_bits"] == 4
        expected_loading = args.checkpoint_loading or "auto"
        if expected_loading == "auto":
            expected_loading = "layerwise" if args.precision == "bf16" else "eager"
        assert runtime["checkpoint_loading"] == expected_loading
        if args.health_only:
            from lumine2_client.model.client import make_model_client
            with make_model_client(URL) as client:
                reset_story(client)
                print("Production client established a Chinese Genshin session", flush=True)
            return
        images = args.frames.resolve()
        stages = [("saved", [images / "gi08.webp"]), ("replay", [images / "river-0.png", images / "river-12.png"])]
        for name, files in stages:
            cmd = [sys.executable, str(Path(__file__).resolve()), name, *map(str, files)]
            proc = subprocess.Popen(cmd, env=env)
            cleanup.callback(terminate, proc)
            deadline = time.monotonic() + len(files) * args.turn_seconds + 15
            while proc.poll() is None:
                monitor(name, deadline)
                time.sleep(1)
            if proc.returncode:
                raise RuntimeError(f"{name} failed with code {proc.returncode}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "saved":
        saved_cli(Path(sys.argv[2]))
    elif len(sys.argv) > 1 and sys.argv[1] == "replay":
        replay([Path(value) for value in sys.argv[2:]])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("model_path", type=Path)
        parser.add_argument("frames", type=Path)
        parser.add_argument("--precision", choices=["bf16", "4bit"], required=True)
        loading = parser.add_mutually_exclusive_group()
        loading.add_argument("--checkpoint-loading", choices=["auto", "layerwise", "eager"])
        loading.add_argument("--staged", dest="checkpoint_loading", action="store_const", const="layerwise",
                             help="Alias for --checkpoint-loading layerwise")
        parser.add_argument("--health-only", action="store_true", help="Validate model startup and reset a client session")
        parser.add_argument("--load-seconds", type=int, default=300)
        parser.add_argument("--turn-seconds", type=int, default=900)
        trial(parser.parse_args())
