"""Idle prefill scheduling on the real ASGI app without sockets, weights or sleeps."""

import asyncio
from contextlib import asynccontextmanager
from functools import partial
import io
import json
import threading
import time
import unittest
from unittest.mock import Mock, patch

import httpx
from PIL import Image

from support import ColorModel
from sash import apple_server


class PrepareNextFrameTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        out = io.BytesIO()
        Image.new("RGB", (8, 8), "red").save(out, "JPEG")
        self.jpeg = out.getvalue()

    @asynccontextmanager
    async def service(self, *options, enabled=True, after_frame=None):
        self.model = ColorModel()
        self.model.last_reasoning_context = {}
        self.model.prime_system = Mock()
        self.model.prepare_next_frame = Mock()
        self.timers = []
        loop = asyncio.get_running_loop()
        call_later = loop.call_later

        def schedule(delay, callback, *args, **kwargs):
            # Control only model submissions. Keep timeouts on the real clock.
            if getattr(callback, "__name__", None) != "submit":
                return call_later(delay, callback, *args, **kwargs)
            handle = asyncio.TimerHandle(loop.time() + delay, callback, args, loop)
            self.timers.append((delay, handle, partial(callback, *args)))
            return handle

        with patch.object(apple_server, "model_api_key", return_value=None), patch("uvicorn.run") as run:
            flags = ["--prepare-next-frame"] if enabled else []
            apple_server.main(["--model-path", "unused", *flags, *options])
            app = run.call_args.args[0]

        async def asgi(scope, receive, send):
            async def respond(message):
                await send(message)
                if after_frame and scope["path"] == "/v1/frames" and message["type"] == "http.response.body":
                    await after_frame()
            await app(scope, receive, respond)

        with patch("sash.apple_backend.AppleBackend", return_value=self.model), \
                patch.object(loop, "call_later", schedule):
            async with app.router.lifespan_context(app), httpx.AsyncClient(
                transport=httpx.ASGITransport(app=asgi), base_url="http://test"
            ) as self.client:
                yield

    def fire(self):
        delay, handle, submit = self.timers[-1]
        self.assertIn(delay, (0.0, 0.006, apple_server.FRAME_GRACE_SECONDS))
        self.assertFalse(handle.cancelled())
        return asyncio.wrap_future(submit())

    async def reset(self, system="first"):
        response = await self.client.post("/reset", json={"system": system})
        self.assertEqual(response.status_code, 200, response.json().get("detail"))
        # Match ModelClient, including on systems with stricter cookie policies.
        lease = response.json()["session_id"]
        self.client.headers["X-Session-Id"] = lease
        self.client.cookies.clear()
        return lease

    async def frame(self, index=0, status=200, data=None):
        response = await self.client.post("/v1/frames", content=self.jpeg if data is None else data, headers={
            "Content-Type": "image/jpeg", "X-Frame-Index": str(index),
        })
        self.assertEqual(response.status_code, status, response.json().get('detail'))
        return response

    async def test_already_completed_dispatch_releases_slot_inline(self):
        async with self.service():
            loop = asyncio.get_running_loop()

            def immediate(executor, fn, *args):
                # An already finished Future schedules callbacks for the next
                # event-loop turn. Awaiting it succeeds immediately.
                result = loop.create_future()
                result.set_result(fn(*args))
                return result

            with patch.object(loop, "run_in_executor", immediate):
                await self.reset()
                await self.frame()
                self.assertFalse((await self.client.get("/health")).json()["busy"])

    async def test_prepare_runs_only_after_send_on_model_thread(self):
        threads = []
        async with self.service():
            for name in ("prime_system", "prepare_next_frame", "reset"):
                setattr(self.model, name, Mock(side_effect=lambda *args: threads.append(threading.get_ident())))
            await self.reset()
            self.model.prime_system.assert_not_called()
            await self.fire()
            self.model.prime_system.assert_called_once_with("first")
            first = await self.frame()
            self.model.prepare_next_frame.assert_not_called()
            await self.fire()
            self.model.prepare_next_frame.assert_called_once_with("first")
            self.assertEqual(len(set(threads)), 1)
            self.assertNotIn(threading.get_ident(), threads)
            replay = await self.frame()
            self.assertEqual(replay.content, first.content)
            timing = json.loads(replay.headers["X-Evaluation-Timing"])
            self.assertTrue(timing["replayed"])
            self.assertGreaterEqual(timing["queue_ms"], 0)
            self.assertEqual((len(self.model.inputs), len(self.timers)), (1, 2))

    async def test_back_to_back_frames_reset_release_and_shutdown_cancel_pending_work(self):
        async with self.service():
            owner = await self.reset()
            await self.frame()
            await self.frame(1)
            self.assertNotEqual(await self.reset("next"), owner)
            self.assertEqual([h.cancelled() for _, h, _ in self.timers], [True, True, True, False])
            await self.fire()
            self.model.prime_system.assert_called_once_with("next")
            await self.frame()
            self.assertEqual((await self.client.post("/release")).status_code, 200)
            self.assertEqual(len(self.timers), 5)
            self.assertTrue(self.timers[-1][1].cancelled())
            await self.frame(1, status=409)
            await self.reset()
            pending = self.timers[-1][1]
            self.assertFalse(pending.cancelled())
        self.assertTrue(pending.cancelled())

    async def test_superseded_submission_cannot_prepare_a_new_session(self):
        async with self.service():
            await self.reset()
            await self.frame()
            submit = self.timers[-1][2]
            await self.reset("replacement")
            await asyncio.wrap_future(submit())
            self.model.prepare_next_frame.assert_not_called()
            await self.fire()
            self.model.prime_system.assert_called_once_with("replacement")

    async def test_fast_frames_use_grace_then_switch_after_a_pause(self):
        async with self.service():
            await self.reset()
            loop = asyncio.get_running_loop()
            for i, gap in enumerate((0.008, 0.025, 0.009)):
                delay, timer, _ = self.timers[-1]
                with patch.object(loop, "time", return_value=timer.when() - delay + gap):
                    await self.frame(i)
                grace = apple_server.FRAME_GRACE_SECONDS
                self.assertEqual(self.timers[-1][0], 0 if gap > grace else grace)

    async def test_late_response_cannot_arm_timer_after_new_reset(self):
        async def supersede():
            self.assertEqual(len(self.timers), 1)
            await self.reset("replacement")

        async with self.service(after_frame=supersede):
            await self.reset()
            await self.frame()
            self.assertEqual(len(self.timers), 2)
            await self.fire()
            self.model.prime_system.assert_called_once_with("replacement")
            self.model.prepare_next_frame.assert_not_called()

    async def test_running_prepare_leaves_one_request_slot_and_health_available(self):
        started, accepted, finish = asyncio.Event(), asyncio.Event(), threading.Event()
        loop = asyncio.get_running_loop()

        def block(system):
            loop.call_soon_threadsafe(started.set)
            finish.wait(5)

        async def body():
            accepted.set()  # The service claims the slot before reading a frame.
            yield self.jpeg

        async with self.service():
            self.model.prepare_next_frame.side_effect = block
            await self.reset()
            await self.frame()
            pending = self.fire()
            try:
                await asyncio.wait_for(started.wait(), 2)
                self.assertFalse((await self.client.get("/health")).json()["busy"])
                request = asyncio.create_task(self.frame(1, data=body()))
                await asyncio.wait_for(accepted.wait(), 2)
                self.assertTrue((await self.client.get("/health")).json()["busy"])
                self.assertEqual(len(self.model.inputs), 1)
                self.assertEqual((await self.client.post("/release")).status_code, 409)
            finally:
                finish.set()
            await pending
            await request
            self.assertEqual(len(self.model.inputs), 2)

    async def test_image_can_decode_during_prepare_but_cannot_bypass_validation(self):
        loop = asyncio.get_running_loop()
        started, decoded = asyncio.Event(), asyncio.Event()
        finish = threading.Event()
        workers = []

        def block(system):
            workers.append(threading.get_ident())
            loop.call_soon_threadsafe(started.set)
            finish.wait(5)

        decode = apple_server._decode_jpeg

        def notify(data):
            workers.append(threading.get_ident())
            try:
                return decode(data)
            finally:
                loop.call_soon_threadsafe(decoded.set)

        async with self.service():
            self.model.prepare_next_frame.side_effect = block
            await self.reset()
            await self.frame()
            with patch.object(apple_server, "_decode_jpeg", notify):
                for index, body, status in ((0, b"invalid", 409), (1, b"invalid", 400), (1, self.jpeg, 200)):
                    if index == 1:
                        # An error has no background task. Explicitly re-arm after a new lease.
                        await self.reset()
                        await self.frame()
                    workers.clear()
                    started.clear()
                    decoded.clear()
                    finish.clear()
                    pending = self.fire()
                    try:
                        await asyncio.wait_for(started.wait(), 2)
                        request = asyncio.create_task(self.frame(index, status=status, data=body))
                        await asyncio.wait_for(decoded.wait(), 2)
                        self.assertFalse(request.done())
                        self.assertEqual(len(set(workers)), 2)
                    finally:
                        finish.set()
                    await pending
                    response = await request
            timing = json.loads(response.headers["X-Evaluation-Timing"])
            self.assertGreaterEqual(timing["image_decode_ms"], 0)
            self.assertGreaterEqual(timing["image_wait_ms"], 0)

    async def test_later_frame_uses_idle_time_and_reports_worker_wait(self):
        async with self.service():
            await self.reset()
            self.assertGreater(self.timers[-1][0], 0)
            loop = asyncio.get_running_loop()
            now = loop.time()
            with patch.object(loop, "time", return_value=now + 0.2):
                response = await self.frame()
            self.assertEqual(self.timers[-1][0], 0)
            timing = json.loads(response.headers["X-Evaluation-Timing"])
            self.assertGreaterEqual(timing["queue_ms"], 0)
            await self.fire()
            self.model.prepare_next_frame.assert_called_once_with("first")

    async def test_worker_wait_cannot_expire_a_timely_request(self):
        loop = asyncio.get_running_loop()
        submit = loop.run_in_executor
        async with self.service("--session-idle-seconds", "1"):
            with patch.object(apple_server, "time", wraps=time) as clock:
                def delayed(executor, fn, *args):
                    # Accept the complete request just before the deadline.
                    # The worker only picks it up after the deadline passes.
                    clock.monotonic.return_value = 6.05
                    return submit(executor, fn, *args)

                clock.monotonic.return_value = 5.0
                await self.reset()
                clock.monotonic.return_value = 5.95
                with patch.object(loop, "run_in_executor", delayed):
                    response = await self.frame()
                timing = json.loads(response.headers["X-Evaluation-Timing"])
                self.assertEqual(timing["queue_ms"], 100.0)
                clock.monotonic.return_value = 7.06
                await self.frame(1, status=409)

    async def test_expired_lease_is_not_prepared_or_extended(self):
        async with self.service("--session-idle-seconds", "1"):
            with patch.object(apple_server, "time", wraps=time) as clock:
                clock.monotonic.return_value = 5
                await self.reset()
                await self.frame()
                clock.monotonic.return_value = 6
                await self.fire()
                self.model.prepare_next_frame.assert_not_called()
                await self.frame(1, status=409)
                self.assertEqual(len(self.timers), 2)

    async def test_optional_errors_keep_lease_and_invalid_inputs_do_not_schedule(self):
        async with self.service():
            self.model.prime_system.side_effect = self.model.prepare_next_frame.side_effect = ValueError()
            with self.assertLogs("uvicorn.error", level="WARNING") as logs:
                await self.reset()
                await self.fire()
                await self.frame()
                await self.fire()
            self.assertEqual(len(logs.records), 2)
            await self.frame(1, status=400, data=b"bad")
            self.assertEqual(len(self.timers), 2)
            await self.frame(1)
            self.assertEqual(len(self.model.inputs), 2)
            self.model.generate = Mock(side_effect=ValueError())
            with self.assertLogs("uvicorn.error", level="ERROR"):
                await self.frame(2, status=502)
            await self.frame(2, status=409)
            self.assertEqual(len(self.timers), 3)

    async def test_only_opted_in_two_frame_instant_schedules_work(self):
        for enabled, options in [(False, ()), (True, ("--history-frames", "3")), (True, ("--reasoning",))]:
            with self.subTest(enabled=enabled, options=options):
                async with self.service(*options, enabled=enabled):
                    await self.reset()
                    await self.frame()
                    self.assertEqual(self.timers, [])
                    self.model.prime_system.assert_not_called()
                    self.model.prepare_next_frame.assert_not_called()
