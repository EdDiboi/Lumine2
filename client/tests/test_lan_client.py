"""Client negotiation, lease recovery and input release without a live game."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import Mock, patch
from urllib.parse import urlsplit

import cv2
import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lumine2_client.model import client, inference
from lumine2_client.model.action_protocol import parse_output
from lumine2_client import cli, run
from lumine2_client.step_log import format_record


HEALTH = {"reasoning": False, "max_len": 8192, "force_thinking_steps": -1, "action_window_frames": 2}
ACTION = "<|action_start|>0 0 0<|action_sep|>W<|action_end|>"
REPLY = {"choices": [{"message": {"content": ACTION}}]}
SYSTEM = {"role": "system", "content": "Game prompt"}


class LocalService(requests.adapters.BaseAdapter):
    def __init__(self, handle):
        self.handle = handle
        self.requests = []

    def send(self, request, **kwargs):
        self.requests.append(request)
        status, result = self.handle(urlsplit(request.url).path, request)
        response = requests.Response()
        response.request = request
        response.url = request.url
        response.status_code = status
        response._content = json.dumps(result).encode("utf-8")
        return response

    def close(self):
        pass


class LanClientTests(unittest.TestCase):
    def test_model_frame_deadline_preserves_general_timeout_and_explicit_overrides(self):
        for env, expected in [
            ({}, (5.0, 240.0)),
            ({"MODEL_TIMEOUT": "3"}, (3.0, 3.0)),
            ({"MODEL_TIMEOUT": "3", "MODEL_FRAME_TIMEOUT": "180"}, (3.0, 180.0)),
        ]:
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True), \
                    patch.object(client, "_DOTENV_LOADED", True), client.make_model_client() as model, \
                    patch.object(model, "_completion") as send:
                model.raw_frames = True
                model.session_id = "lease"
                try:
                    model.complete_frame(b"image", SYSTEM, observation_index=0)
                    self.assertEqual(send.call_args.args[-1], expected)
                    model.complete([SYSTEM])
                    self.assertEqual(send.call_args.args[-1], float(env.get("MODEL_TIMEOUT", 60)))
                finally:
                    model.session_id = None

    def test_jpeg_encoder_supports_three_16_by_9_sizes(self):
        frame = np.zeros((90, 160, 3), dtype=np.uint8)
        for height, width in ((360, 640), (540, 960), (720, 1280)):
            with self.subTest(height=height):
                jpeg = inference.process_frame(frame, frame_height=height)
                decoded = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                self.assertEqual(decoded.shape, (height, width, 3))
        self.assertEqual(inference.process_frame(frame), inference.process_frame(frame, frame_height=720))

    def connect(self, handle):
        service = LocalService(handle)
        model = client.ModelClient("https://mac/v1/chat/completions", "Lumine2",
                                   api_key="test-token", direct=True)
        model._session.mount("https://", service)
        self.addCleanup(model.close)
        return model, service

    def test_jpeg_session_retries_lost_reset_and_releases(self):
        resets = []

        def handle(path, request):
            if path == "/health":
                return 200, dict(HEALTH, transport="jpeg-v1")
            if path == "/reset":
                self.assertEqual(json.loads(request.body), {"system": SYSTEM["content"]})
                resets.append(request.headers["X-Evaluation-Request-Id"])
                if len(resets) == 1:
                    raise requests.ConnectionError("reset acknowledgment lost")
                return 200, {"session_id": "lease"}
            self.assertEqual(request.headers["X-Session-Id"], "lease")
            if path == "/v1/frames":
                self.assertEqual(request.headers["Content-Type"], "image/jpeg")
                self.assertEqual(request.headers["X-Frame-Index"], "7")
                self.assertEqual(request.headers["X-Max-Tokens"], "512")
                self.assertEqual(request.body, b"jpeg")
                return 200, REPLY
            self.assertEqual(path, "/release")
            return 200, {}

        model, service = self.connect(handle)
        with model:
            model.check_server_config()
            model.reset(system=SYSTEM["content"])
            _, actions, record = inference.infer_action(model, b"jpeg", "task", SYSTEM, 7,
                                                        bytes, parse_output)
            self.assertEqual(actions[0][1], ["w"])
            self.assertEqual(format_record(record, 8, None)["processed_frame"], "anBlZw==")
        self.assertEqual(len(resets), 2)
        self.assertEqual(resets[0], resets[1])
        paths = [urlsplit(request.url).path for request in service.requests]
        self.assertEqual(paths, ["/health", "/reset", "/reset", "/v1/frames", "/release"])
        for request in service.requests:
            self.assertEqual(request.headers["Authorization"], "Bearer test-token")

    def test_cuda_json_reset_and_frame(self):
        def handle(path, request):
            if path == "/health":
                return 200, HEALTH
            if path == "/reset":
                self.assertIsNone(request.body)
                return 200, {}
            body = json.loads(request.body)
            self.assertEqual(path, "/v1/chat/completions")
            self.assertTrue(body["action_only"])
            self.assertEqual(body["messages"][0], SYSTEM)
            self.assertEqual(body["messages"][-1]["content"][0]["image_url"], "data:image/jpeg;base64,anBlZw==")
            return 200, REPLY

        model, service = self.connect(handle)
        with model:
            model.check_server_config()
            model.reset(system=SYSTEM["content"])
            _, actions, record = inference.infer_action(model, b"jpeg", "task", SYSTEM, 0,
                                                        bytes, parse_output, log_frames=False)
            self.assertEqual(actions[0][1], ["w"])
            self.assertIsNone(record["processed_frame"])
        self.assertEqual(len(service.requests), 3)

    def test_close_releases_lease_from_an_abandoned_reset(self):
        arrived, resume = threading.Event(), threading.Event()

        def handle(path, request):
            if path == "/reset":
                arrived.set()
                self.assertTrue(resume.wait(3))
                return 200, {"session_id": "late-lease"}
            self.assertEqual(path, "/release")
            self.assertEqual(request.headers["X-Session-Id"], "late-lease")
            return 200, {}

        model, service = self.connect(handle)
        model.raw_frames = True
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(model.reset, system=SYSTEM["content"])
            try:
                self.assertTrue(arrived.wait(3))
                model.close()
                self.assertEqual(len(service.requests), 1)
            finally:
                resume.set()
            future.result(timeout=3)
        self.assertEqual(len(service.requests), 2)

    def test_explicit_url_uses_local_token_file_and_ca_without_a_proxy(self):
        with tempfile.TemporaryDirectory() as temp:
            token = Path(temp) / "key"
            token.write_text("private-token\n")
            env = {"MODEL_API_KEY_FILE": str(token), "REQUESTS_CA_BUNDLE": "local-ca.pem",
                   "MODEL_API_URL": "https://old-server", "HTTPS_PROXY": "http://proxy"}
            with patch.dict(os.environ, env, clear=True), patch.object(client, "_DOTENV_LOADED", True):
                with client.make_model_client("https://mac:8000/v1/") as model:
                    self.assertEqual(model.api_url, "https://mac:8000/v1/chat/completions")
                    self.assertEqual(model.api_key, "private-token")
                    self.assertFalse(model._session.trust_env)
                    self.assertEqual(model._session.verify, "local-ca.pem")

    def test_input_is_released_when_capture_stalls_during_a_batch(self):
        win_inputs = "lumine2_client.env.windows_input"
        with patch.dict(sys.modules, {win_inputs: types.ModuleType(win_inputs)}):
            from lumine2_client.env.game_env import GeneralGameEnv
        with patch.object(GeneralGameEnv, "_init_capture"):
            game = GeneralGameEnv()
        self.addCleanup(game.close)
        events = []
        game.frame_captured_monotonic = time.monotonic()

        def set_key(key, pressed):
            events.append((key, pressed))
            if pressed:
                game.frame_captured_monotonic -= 3
            return True

        with patch.object(game, "_set_key", side_effect=set_key):
            with self.assertRaisesRegex(RuntimeError, "capture stalled"):
                game.step([((0, 0, 0), ["w"])])
        self.assertEqual(events, [("w", True), ("w", False)])
        self.assertFalse(game.active_keys)

    def test_focus_recovery_does_not_restore_keys_after_capture_failure(self):
        win_inputs = "lumine2_client.env.windows_input"
        gui = Mock()
        gui.IsWindow.return_value = True
        with patch.dict(sys.modules, {win_inputs: types.ModuleType(win_inputs), "win32gui": gui}):
            from lumine2_client.env.game_env import GeneralGameEnv
            for failure in ("stopped", "stalled"):
                with self.subTest(failure=failure), patch.object(GeneralGameEnv, "_init_capture"):
                    game = GeneralGameEnv()
                    self.addCleanup(game.close)
                    game.game_hwnd = 1
                    gui.GetForegroundWindow.return_value = game.game_hwnd
                    game.frame_captured_monotonic = time.monotonic()
                    events = []

                    def set_key(key, pressed):
                        events.append((key, pressed))
                        if pressed:
                            gui.GetForegroundWindow.return_value = 2
                        return True

                    def regain_focus(timeout):
                        if failure == "stopped":
                            game.capture_closed.set()
                        else:
                            game.frame_captured_monotonic -= game.max_frame_age_seconds + 1
                        gui.GetForegroundWindow.return_value = game.game_hwnd
                        return True

                    with patch.object(game, "_set_key", side_effect=set_key), \
                            patch.object(game, "_wait_for_game_focus", side_effect=regain_focus), \
                            self.assertRaisesRegex(RuntimeError, f"capture {failure}"):
                        game.step([((0, 0, 0), ["w"])])
                    self.assertEqual(events, [("w", True), ("w", False)])
                    self.assertFalse(game.active_keys)

    def test_post_action_observation_and_compact_log(self):
        order = []
        game = Mock(stop_event=threading.Event(), action_duration=1 / 30)

        def observe(*, captured_after=None):
            if order:
                self.assertEqual(order[-1][0], "action")
                self.assertGreaterEqual(captured_after, order[-1][1])
            order.append(("observe", time.monotonic()))
            return np.zeros((12, 16, 3), dtype=np.uint8), {}

        def step(action, *, keep_inputs):
            self.assertFalse(keep_inputs())
            order.append(("action", time.monotonic()))

        game.observe.side_effect = observe
        game.step.side_effect = step
        model = Mock(last_request_timing=None, last_reasoning_context=None, mode="instant")
        model.complete_frame.return_value = ACTION
        args = cli.parse_args(["--game", "genshin_impact_en", "--max-steps", "3", "--frame-height", "540",
                               "--capture-after-action", "--no-frame-log"])
        args.instruction = "game"
        args.handoff_release_keys = frozenset()
        log = io.StringIO()
        with redirect_stdout(io.StringIO()):
            run.run_loop(game, model, args, log, system_prompt=SYSTEM["content"])
        self.assertEqual([name for name, _ in order], ["observe", "action"] * 3)
        records = [json.loads(line) for line in log.getvalue().splitlines()]
        self.assertEqual(len(records), 3)
        for call in model.complete_frame.call_args_list:
            frame = cv2.imdecode(np.frombuffer(call.args[0], dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(frame.shape[:2], (540, 960))
        for record in records:
            self.assertEqual(record["encoded_resolution"], [960, 540])
            self.assertIsNone(record["processed_frame"])
            self.assertEqual(record["action_status"], "executed")

    def test_recovered_session_starts_with_a_post_reset_frame_in_both_modes(self):
        for options in ([], ["--capture-after-action"]):
            with self.subTest(options=options):
                game = Mock(stop_event=threading.Event(), action_duration=1 / 30)
                model = Mock(raw_frames=True, mode="instant", last_request_timing=None,
                             last_reasoning_context=None)
                model.complete_frame.side_effect = [requests.ConnectionError("lost reply"), ACTION]
                reset_times = []
                model.reset_context.side_effect = lambda: reset_times.append(time.monotonic())

                def observe(*, captured_after=None):
                    if reset_times:
                        self.assertGreaterEqual(captured_after, reset_times[-1])
                    else:
                        self.assertIsNone(captured_after)
                    # A capture provider may still have the first frame buffered.
                    value = 0 if captured_after is None else 255
                    return np.full((9, 16, 3), value, dtype=np.uint8), {}

                game.observe.side_effect = observe
                args = cli.parse_args(["--max-steps", "2", "--no-frame-log", *options])
                args.instruction = "game"
                args.handoff_release_keys = frozenset()
                with patch.object(run, "RETRY_BACKOFF_SECONDS", 0), redirect_stdout(io.StringIO()):
                    run.run_loop(game, model, args, io.StringIO(), system_prompt=SYSTEM["content"])

                model.reset_context.assert_called_once()
                game.step.assert_called_once()
                values = []
                for call in model.complete_frame.call_args_list:
                    frame = cv2.imdecode(np.frombuffer(call.args[0], dtype=np.uint8), cv2.IMREAD_COLOR)
                    values.append(int(frame[0, 0, 0]))
                self.assertEqual(values, [0, 255])
