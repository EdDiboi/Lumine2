"""Exercise the client CLI and a complete game loop across real TCP connections."""

import ast
from contextlib import closing, contextmanager
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

import numpy as np

from support import ColorModel, ROOT, SCREENSHOTS, fixture_app, serve
from lumine2_client import run
from lumine2_client.model.client import make_model_client
from lumine2_client.env.stop_hotkey import StopController


@contextmanager
def faulty_link(upstream):
    """Lose the first committed response and delay the next frame by 40 ms."""
    origin = urlsplit(upstream)
    frames = []

    class Forwarder(BaseHTTPRequestHandler):
        def relay(self):
            with closing(http.client.HTTPConnection(origin.hostname, origin.port, timeout=5)) as conn:
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                conn.request(self.command, self.path, body, dict(self.headers))
                reply = conn.getresponse()
                payload = reply.read()
                is_frame = self.path == "/v1/frames"
                if is_frame:
                    frames.append((int(self.headers["X-Frame-Index"]), reply.status))
                    if len(frames) == 1:
                        self.connection.shutdown(socket.SHUT_RDWR)
                        self.close_connection = True
                        return
                    if len(frames) == 2:
                        time.sleep(0.040)
                self.send_response(reply.status)
                for name in ("Content-Type", "X-Evaluation-Timing"):
                    if reply.getheader(name):
                        self.send_header(name, reply.getheader(name))
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        do_GET = do_POST = relay

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Forwarder) as proxy:
        thread = threading.Thread(target=proxy.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{proxy.server_port}", frames
        finally:
            proxy.shutdown()
            thread.join(3)


@contextmanager
def simulated_game():
    """Use real capture buffering, action slicing, scheduling and key handoff."""
    # Keep Windows API calls inside this test boundary. On non-Windows systems
    # windows_input binds user32 at import time.
    module_name = "lumine2_client.env.windows_input"
    inert_inputs = types.ModuleType(module_name)
    with patch.dict(sys.modules, {module_name: inert_inputs}):
        from lumine2_client.env import game_env

        class Game(game_env.GeneralGameEnv):
            def _init_capture(self):
                self.presses = []
                self.screen_bgr = (240, 0, 0)
                self.capture_screen()
                instances.append(self)

            def capture_screen(self):
                frame = np.empty((90, 160, 3), dtype=np.uint8)
                frame[:] = self.screen_bgr
                self._store_frame(frame)

            def observe(self, *, captured_after=None):
                if captured_after is not None:
                    self.capture_screen()
                return super().observe(captured_after=captured_after)

            def reset(self, **kwargs):
                return self._get_obs()

            def _set_key(self, key, pressed):
                self.presses.append((key, pressed))
                if pressed:
                    self.screen_bgr = (0, 0, 240) if key == "w" else (240, 0, 0)
                    self.capture_screen()
                return True

        instances = []
        with patch.object(game_env, "GeneralGameEnv", Game):
            yield instances


class LoopbackTests(unittest.TestCase):
    def test_cli_probe_sends_shipped_screenshot_and_rejects_bad_credential(self):
        key = secrets.token_urlsafe(24)
        backend = ColorModel()
        with tempfile.TemporaryDirectory() as tmp, serve(fixture_app(backend, key)) as url:
            arguments = [
                sys.executable, "-m", "lumine2_client", "--game", "genshin_impact_en",
                "--check-server", str(SCREENSHOTS / "room.png"), "--server-url", url,
                "--execution-data-path", str(Path(tmp) / "probe.jsonl"),
            ]
            for token, extra, success in [(key, [], True), (key, ["--frame-height", "360"], True),
                                          ("wrong", [], False)]:
                with self.subTest(success=success, extra=extra):
                    env = {**os.environ, "MODEL_API_KEY": token, "PYTHONPATH": str(ROOT / "client")}
                    p = subprocess.run(arguments + extra, env=env, cwd=tmp, capture_output=True,
                                       text=True, timeout=30)
                    self.assertEqual(p.returncode == 0, success, p.stdout + p.stderr)
                    if not success:
                        self.assertIn("401", p.stdout + p.stderr)
            self.assertEqual([size for _, size, _ in backend.inputs], [(1280, 720), (640, 360)])
            self.assertIn("Progress through the main storyline", backend.inputs[0][0])

    @unittest.skipUnless(sys.platform == "win32" and (ROOT / "client/.venv/Scripts/python.exe").is_file(),
                         "Requires the Windows deployment installer")
    def test_installed_windows_launcher_checks_saved_image(self):
        from PIL import Image

        backend = ColorModel()
        key = secrets.token_urlsafe(24)
        instruction = "Walk to the blue door."
        with tempfile.TemporaryDirectory() as tmp, serve(fixture_app(backend, key)) as url:
            screenshot = Path(tmp) / "blue scene.png"
            Image.new("RGB", (160, 90), "blue").save(screenshot)
            env = {**os.environ, "MODEL_API_KEY": key, "MODEL_TIMEOUT": "5"}
            env.pop("PYTHONPATH", None)
            result = subprocess.run([
                "powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                "-File", str(ROOT / "deploy/windows/start.ps1"),
                "-CheckServer", "-Screenshot", str(screenshot), "-ServerUrl", url,
                "-Language", "cn", "-Instruction", instruction, "-FrameHeight", "360",
                "-ProcessName", "LumineProbeFixture.exe", "-MaxSteps", "1",
            ], env=env, cwd=tmp, capture_output=True, encoding="utf-8", timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Received 6 action slices", result.stdout)
        self.assertEqual(ast.literal_eval(result.stdout.splitlines()[-1]), [((0, 0, 0), ["w"])] * 6)
        self.assertEqual(len(backend.inputs), 1)
        prompt, size, key_seen = backend.inputs[0]
        self.assertIn("原神", prompt)
        self.assertIn(instruction, prompt)
        self.assertEqual((size, key_seen), ((640, 360), "W"))

    def test_private_tls_certificate_must_be_trusted(self):
        key = secrets.token_urlsafe(24)
        with tempfile.TemporaryDirectory() as tmp:
            cert, private, config = (Path(tmp) / name for name in ("cert.pem", "key.pem", "tls.cnf"))
            config.write_text(
                "[req]\ndistinguished_name=dn\nx509_extensions=ext\n[dn]\n"
                "[ext]\nsubjectAltName=IP:127.0.0.1\nbasicConstraints=critical,CA:TRUE\n"
                "keyUsage=critical,digitalSignature,keyEncipherment,keyCertSign\n",
                encoding="ascii",
            )
            openssl = shutil.which("openssl")
            self.assertIsNotNone(openssl, "OpenSSL is required for the HTTPS integration test")
            subprocess.run([openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes",
                            "-days", "1", "-subj", "/CN=127.0.0.1", "-config", str(config),
                            "-keyout", str(private), "-out", str(cert)],
                           capture_output=True, check=True, timeout=15)
            with serve(fixture_app(ColorModel(), key), cert=str(cert), key=str(private)) as url, \
                    patch.dict(os.environ, {"MODEL_API_KEY": key, "REQUESTS_CA_BUNDLE": ""}):
                with make_model_client(url) as client:
                    with self.assertRaisesRegex(RuntimeError, "(?i)certificate"):
                        client.check_server_config()
                with patch.dict(os.environ, {"REQUESTS_CA_BUNDLE": str(cert)}), make_model_client(url) as client:
                    cfg = client.check_server_config()
                    self.assertEqual(cfg["transport"], "jpeg-v1")
                    client.reset(system="Advance the storyline.")
                    self.assertTrue(client.session_id)

    def test_lost_committed_response_and_delayed_success_in_game_loop(self):
        key = secrets.token_urlsafe(24)
        backend = ColorModel()
        with tempfile.TemporaryDirectory() as tmp, serve(fixture_app(backend, key)) as upstream, \
                faulty_link(upstream) as (url, frames), simulated_game() as games, \
                patch.dict(os.environ, {"MODEL_API_KEY": key}), \
                patch.object(StopController, "__enter__", lambda self: self):
            path = Path(tmp) / "play.jsonl"
            run.main(["--server-url", url, "--game", "genshin_impact_en", "--start-delay", "0",
                      "--max-steps", "5", "--execution-data-path", str(path)])
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["observation_index"] for r in rows], list(range(5)))
            self.assertEqual([r["action_status"] for r in rows], ["inference_error"] + ["executed"] * 4)
            self.assertTrue(rows[0]["retryable"])
            reset_finished = rows[0]["context_recovery_attempts"][-1]["finished_at_unix"]
            self.assertGreaterEqual(rows[1]["observation_captured_at_unix"], reset_finished)
            self.assertGreater(rows[1]["observation_frame_id"], rows[0]["observation_frame_id"])
            self.assertEqual(frames, [(i, 200) for i in range(5)])
            self.assertGreaterEqual(rows[1]["inference_latency_ms"], 35)
            self.assertEqual({key for _, _, key in backend.inputs}, {"W", "D"})
            self.assertTrue(games[0].stop_event.is_set())
            self.assertFalse(games[0].active_keys)
            self.assertEqual({key for key, down in games[0].presses if down}, {"w", "d"})


if __name__ == "__main__":
    unittest.main()
