"""Session ownership, replay, input bounds and bind policy of the Mac service."""

import base64
from contextlib import redirect_stderr
from http.client import HTTPConnection
import io
import json
import os
import socket
import threading
import time
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

from PIL import Image

from support import ColorModel, serve
from sash.apple_server import MAX_FRAME_BYTES, create_app, main


def jpeg(size=(8, 8)):
    out = io.BytesIO()
    Image.new("RGB", size, "red").save(out, "JPEG")
    return out.getvalue()


class ServiceTest(unittest.TestCase):
    key = "test-credential"

    def start(self, backend=None, **options):
        self.backend = backend or ColorModel()
        server = serve(create_app(self.backend, api_key=self.key, **options))
        self.url = urlsplit(server.__enter__())
        self.addCleanup(server.__exit__, None, None, None)

    def request(self, path, data=None, headers=None, *, method="POST", auth=True):
        fields = {"Authorization": f"Bearer {self.key}"} if auth else {}
        if isinstance(data, dict):
            fields["Content-Type"] = "application/json"
            data = json.dumps(data).encode()
        fields.update(headers or {})
        conn = HTTPConnection(self.url.hostname, self.url.port, timeout=3)
        try:
            conn.request(method, path, body=data, headers=fields)
            resp = conn.getresponse()
            return resp.status, json.loads(resp.read()), {k.lower(): v for k, v in resp.getheaders()}
        finally:
            conn.close()

    def reset(self, system="game instruction", owner=None, **headers):
        if owner:
            headers["X-Session-Id"] = owner
        return self.request("/reset", {"system": system}, headers)

    def frame(self, owner, index=0, data=None, **headers):
        return self.request("/v1/frames", jpeg() if data is None else data,
                            {"X-Session-Id": owner, "X-Frame-Index": str(index),
                             "Content-Type": "image/jpeg", **headers})

    def test_all_routes_are_authenticated(self):
        self.start()
        for path in ("/health", "/reset", "/release", "/v1/frames", "/v1/chat/completions"):
            with self.subTest(path=path):
                self.assertEqual(self.request(path, auth=False, method="GET" if path == "/health" else "POST")[0], 401)
        status, health, _ = self.request("/health", method="GET")
        self.assertEqual((status, health["transport"], health["busy"]), (200, "jpeg-v1", False))
        self.assertEqual(self.request("/reset", headers={"Origin": "http://example.test"})[0], 403)

    def test_reset_and_frame_replay_are_idempotent_and_owned(self):
        self.start()
        rid = {"X-Evaluation-Request-Id": "first-reset"}
        owner = self.reset(**rid)[1]["session_id"]
        self.assertEqual(self.reset(**rid)[1]["session_id"], owner)
        self.assertEqual(self.reset(system="changed", **rid)[0], 409)
        self.assertEqual(self.reset()[0], 409)
        self.assertEqual(self.request("/release", headers={"X-Session-Id": "foreign"})[0], 409)
        self.assertEqual(self.frame("foreign")[0], 409)
        self.backend.last_metrics = {"vision_ms": 1.25, "output_tokens": 13}
        first = self.frame(owner, index=3)
        self.assertEqual(first[0], 200)
        timing = json.loads(first[2]["x-evaluation-timing"])
        self.assertIn("generate_ms", timing)
        self.assertEqual(timing["vision_ms"], 1.25)
        self.assertEqual(timing["output_tokens"], 13)
        replay = self.frame(owner, index=3, **{"X-Evaluation-Request-Id": "retry"})
        self.assertEqual(replay[1], first[1])
        self.assertTrue(json.loads(replay[2]["x-evaluation-timing"])["replayed"])
        self.assertEqual(replay[2]["x-evaluation-request-id"], "retry")
        self.assertEqual(self.frame(owner, index=3, **{"X-Max-Tokens": "64"})[0], 409)
        self.assertEqual(self.frame(owner, index=2)[0], 409)
        self.assertEqual(len(self.backend.inputs), 1)
        self.assertEqual(self.frame(owner, index=5)[0], 200)
        new_owner = self.reset(owner=owner, **{"X-Evaluation-Request-Id": "resumed"})[1]["session_id"]
        self.assertNotEqual(new_owner, owner)
        self.assertEqual(self.reset(owner=owner, **{"X-Evaluation-Request-Id": "resumed"})[1]["session_id"], new_owner)
        self.assertEqual(self.frame(owner)[0], 409)
        self.assertEqual(self.frame(new_owner)[0], 200)
        self.assertEqual(self.request("/release", headers={"X-Session-Id": new_owner})[0], 200)
        self.assertEqual(self.reset()[0], 200)

    def test_invalid_payloads_do_not_take_an_index_or_mutate_model(self):
        self.start()
        owner = self.reset()[1]["session_id"]
        for bad, status in [(b"not a JPEG", 400), (jpeg((4097, 1)), 413)]:
            self.assertEqual(self.frame(owner, data=bad)[0], status)
        self.assertEqual(self.frame(owner, index=-1)[0], 400)
        self.assertEqual(self.frame(owner, **{"X-Max-Tokens": "513"})[0], 400)
        self.assertEqual(self.frame(owner, **{"Content-Type": "image/png"})[0], 415)
        self.assertEqual(self.reset(system="a" * 32769, owner=owner)[0], 413)
        # Two chunks exercise the streaming limit without a Content-Length.
        one_mb = b"0" * (MAX_FRAME_BYTES // 2)
        self.assertEqual(self.frame(owner, data=iter((one_mb, one_mb, b"0")))[0], 413)
        self.assertEqual(self.backend.inputs, [])
        self.assertEqual(self.frame(owner)[0], 200)

    def test_legacy_reset_cookie_and_stateless_json(self):
        self.start()
        uri = "data:image/jpeg;base64," + base64.b64encode(jpeg()).decode()
        chat = {"messages": [{"role": "system", "content": "play"},
                             {"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}}]}]}
        self.assertEqual(self.request("/v1/chat/completions", chat)[0], 200)
        _, reset, headers = self.request("/reset")
        cookie = headers["set-cookie"].split(";", 1)[0]
        self.assertEqual(self.request("/v1/chat/completions", chat)[0], 409)
        for _ in range(2):
            self.assertEqual(self.request("/v1/chat/completions", chat, {"Cookie": cookie})[0], 200)
        self.assertEqual(self.frame(reset["session_id"], 3)[0], 200)
        chat["messages"][-1]["content"][0]["image_url"] = "http://example.test/image.jpg"
        self.assertEqual(self.request("/v1/chat/completions", chat, {"Cookie": cookie})[0], 400)

    @patch("sash.apple_server.time", wraps=time)
    def test_expiry_allows_another_owner_and_rejects_delayed_frames(self, clock):
        # Advance only the service clock. HTTP round trips must not expire the next owner.
        clock.monotonic.return_value = 100.0
        self.start(session_idle_seconds=60)
        owner = self.reset()[1]["session_id"]
        clock.monotonic.return_value = 159.0
        self.assertEqual(self.reset()[0], 409)
        clock.monotonic.return_value = 160.0
        replacement = self.reset()[1]["session_id"]
        self.assertNotEqual(owner, replacement)
        self.assertEqual(self.frame(owner)[0], 409)
        self.assertEqual(self.reset(owner=owner)[0], 409)
        self.assertEqual(self.frame(replacement)[0], 200)

    def test_busy_inference_does_not_queue_resets_and_keeps_health_responsive(self):
        entered, finish = threading.Event(), threading.Event()

        class SlowModel(ColorModel):
            def generate(self, *args, **kwargs):
                entered.set()
                if not finish.wait(3):
                    raise RuntimeError("test worker timed out")
                return super().generate(*args, **kwargs)

        self.start(SlowModel())
        owner = self.reset()[1]["session_id"]
        responses = []
        worker = threading.Thread(target=lambda: responses.append(self.frame(owner)))
        worker.start()
        try:
            self.assertTrue(entered.wait(2))
            self.assertTrue(self.request("/health", method="GET")[1]["busy"])
            self.assertIn("slot is busy", self.reset(owner=owner)[1]["detail"])
            self.assertEqual(self.frame(owner, index=1)[0], 409)
        finally:
            finish.set()
            worker.join()
        self.assertEqual(responses[0][0], 200)
        self.assertEqual(self.frame(owner)[1], responses[0][1])

    def test_failed_generation_invalidates_lease_without_exposing_reply(self):
        class InvalidModel(ColorModel):
            def generate(self, *args, **kwargs):
                return "unusable output"

        self.start(InvalidModel())
        owner = self.reset()[1]["session_id"]
        with self.assertLogs("uvicorn.error", level="ERROR"):
            status, body, _ = self.frame(owner)
        self.assertEqual(status, 502)
        self.assertNotIn("unusable output", str(body))
        self.assertEqual(self.frame(owner)[0], 409)
        self.assertEqual(self.reset(owner=owner)[0], 200)

    def test_history_mode_conflict_allows_owner_to_resume_adaptive_mode(self):
        from sash.apple_backend import HistoryModeConflict

        class AdaptiveModel(ColorModel):
            last_reasoning_context = {"history": []}

            def generate(self, *args, action_only, **kwargs):
                if action_only and self.inputs:
                    raise HistoryModeConflict("Reset is required before action-only decoding")
                return super().generate(*args, **kwargs)

        self.start(AdaptiveModel(), reasoning=True)
        owner = self.reset()[1]["session_id"]
        self.assertEqual(self.frame(owner)[0], 200)
        uri = "data:image/jpeg;base64," + base64.b64encode(jpeg()).decode()
        chat = {"action_only": True, "messages": [{"role": "system", "content": "game instruction"},
                {"role": "user", "content": [{"type": "image_url", "image_url": uri}]}]}
        self.assertEqual(self.request("/v1/chat/completions", chat, {"X-Session-Id": owner})[0], 409)
        self.assertEqual(self.frame(owner, index=1)[0], 200)

    def test_model_budget_error_is_permanent_and_drops_modified_context(self):
        from sash.apple_backend import InputBudgetError

        class TooShort(ColorModel):
            def generate(self, *args, **kwargs):
                raise InputBudgetError("Current image and output budget exceed the MLX context limit")

        self.start(TooShort())
        owner = self.reset()[1]["session_id"]
        status, body, _ = self.frame(owner)
        self.assertEqual(status, 400)
        self.assertIn("context limit", body["detail"])
        self.assertEqual(self.frame(owner)[0], 409)

    def test_disconnected_client_can_replay_finished_inference(self):
        entered, finish = threading.Event(), threading.Event()

        class SlowModel(ColorModel):
            def generate(self, *args, **kwargs):
                entered.set()
                if not finish.wait(3):
                    raise RuntimeError("test worker timed out")
                return super().generate(*args, **kwargs)

        self.start(SlowModel())
        owner = self.reset()[1]["session_id"]
        conn = HTTPConnection(self.url.hostname, self.url.port, timeout=3)
        try:
            conn.request("POST", "/v1/frames", body=jpeg(), headers={
                "Authorization": f"Bearer {self.key}", "Content-Type": "image/jpeg",
                "X-Session-Id": owner, "X-Frame-Index": "0",
            })
            self.assertTrue(entered.wait(2))
            conn.sock.shutdown(socket.SHUT_RDWR)
            conn.close()
            self.assertEqual(self.reset(owner=owner)[0], 409)
        finally:
            finish.set()
            conn.close()
        deadline = time.monotonic() + 2
        while self.request("/health", method="GET")[1]["busy"]:
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.005)
        self.assertEqual(self.frame(owner)[0], 200)
        self.assertEqual(len(self.backend.inputs), 1)

    def test_reasoning_response_keeps_the_prefix_used_by_that_turn(self):
        class ReasoningModel(ColorModel):
            def generate(self, *args, action_only, observation_index):
                self.last_reasoning_context = {"history": [], "frame": observation_index}
                self.action_only = action_only
                return "<|thought_start|>look<|thought_end|>" + super().generate(*args)

        model = ReasoningModel()
        self.start(model, reasoning=True, reasoning_history_rounds=2)
        owner = self.reset()[1]["session_id"]
        status, body, _ = self.frame(owner, index=5)
        self.assertEqual(status, 200)
        self.assertEqual(body["reasoning_context"], {"history": [], "frame": 5})
        self.assertFalse(model.action_only)

    def test_bind_policy_and_server_arguments(self):
        base = ["--model-path", "unused", "--port", "8000"]
        tls = ["--tls-certfile", "mac.crt", "--tls-keyfile", "mac.key"]
        with redirect_stderr(io.StringIO()), patch.dict(os.environ, {"MODEL_API_KEY": self.key}), patch("uvicorn.run") as run:
            for host in ("8.8.8.8", "0.0.0.0", "::", "ff02::1", "224.0.0.1"):
                with self.subTest(host=host), self.assertRaises(SystemExit):
                    main(base + tls + ["--host", host])
            with self.assertRaises(SystemExit):
                main(base + ["--host", "192.168.5.4"])
            with patch.dict(os.environ, {"MODEL_API_KEY": ""}), self.assertRaises(SystemExit):
                main(base + tls + ["--host", "192.168.5.4"])
            run.assert_not_called()
            main(base + tls + ["--host", "192.168.5.4"])
            self.assertEqual(run.call_args.kwargs["host"], "192.168.5.4")
            self.assertFalse(run.call_args.kwargs["proxy_headers"])
            main(base)
            self.assertEqual(run.call_args.kwargs["host"], "127.0.0.1")

    def test_sampling_options_reach_model_and_health(self):
        defaults = dict(action_temperature=1.0, action_top_p=0.99, reasoning_temperature=1.0,
                        reasoning_top_p=0.95, seed=None)

        def make_backend(*args, **kwargs):
            self.assertEqual(kwargs["cache_limit_bytes"], 2**29 if flags else 4 * 2**30)
            backend = ColorModel()
            backend.sampling = {name: kwargs[name] for name in defaults}
            return backend

        custom = ["--action-temperature", "0", "--action-top-p", "1", "--reasoning-temperature", "0.8",
                  "--reasoning-top-p", "0.91", "--seed", "42", "--mlx-cache-gb", "0.5"]
        for flags, expected in [
            ([], defaults),
            (custom, dict(action_temperature=0.0, action_top_p=1.0, reasoning_temperature=0.8,
                          reasoning_top_p=0.91, seed=42)),
        ]:
            with self.subTest(flags=flags), patch("sash.apple_backend.AppleBackend", make_backend), \
                    patch("uvicorn.run") as run, patch.dict(os.environ, {"MODEL_API_KEY": self.key}):
                main(["--model-path", "unused", *flags])
                with serve(run.call_args.args[0]) as url:
                    self.url = urlsplit(url)
                    status, health, _ = self.request("/health", method="GET")
                    self.assertEqual(status, 200)
                    self.assertEqual({name: health[name] for name in defaults}, expected)

        for option, value in [("--action-temperature", "nan"), ("--reasoning-top-p", "0"), ("--seed", "-1")]:
            with self.subTest(option=option), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["--model-path", "unused", option, value])


if __name__ == "__main__":
    unittest.main()
