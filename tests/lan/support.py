"""Loopback fixture for the actual HTTP service with a deterministic, image-aware model."""

from contextlib import contextmanager
from pathlib import Path
import socket
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
SCREENSHOTS = ROOT / "server" / "tests" / "test_data" / "screenshots"
sys.path.insert(0, str(ROOT / "server"))
sys.path.insert(0, str(ROOT / "client"))


class ColorModel:
    max_len = 8192

    def __init__(self):
        self.inputs = []

    def reset(self):
        pass

    def generate(self, system, frame, max_tokens, *, action_only=True,
                 force_thought=False, observation_index=None):
        red, _, blue = frame.convert("RGB").getpixel((0, 0))
        key = "W" if blue > red else "D"
        self.inputs.append((system, frame.size, key))
        return "<|action_start|>0 0 0" + ("<|action_sep|> " + key) * 6 + "<|action_end|>"


@contextmanager
def serve(app, *, cert=None, key=None, startup_timeout=10):
    """Hold the ephemeral port from allocation until Uvicorn exits."""
    import uvicorn

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        server = uvicorn.Server(uvicorn.Config(
            app, ssl_certfile=cert, ssl_keyfile=key, access_log=False, log_level="warning", timeout_graceful_shutdown=4,
        ))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + startup_timeout
            while not server.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("Loopback service failed to start")
                time.sleep(0.01)
            scheme = "https" if cert else "http"
            yield f"{scheme}://127.0.0.1:{listener.getsockname()[1]}"
        finally:
            server.should_exit = True
            thread.join(6)
            if thread.is_alive():
                raise RuntimeError("Loopback service failed to stop")


def fixture_app(model, api_key):
    from sash.apple_server import create_app

    return create_app(model, api_key=api_key)
