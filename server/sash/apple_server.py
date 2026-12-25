"""Local HTTP service for the Apple Silicon Lumine backend.

Run from server/ with python -m sash.apple_server --model-path DIR.
"""

import argparse
import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
import hashlib
import hmac
import io
import ipaddress
import json
import logging
import math
import secrets
import sys
import threading
import time
import uuid

from PIL import Image, UnidentifiedImageError
from starlette.applications import Starlette
from starlette.background import BackgroundTask
from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from sash.apple_backend import MAX_OUTPUT_TOKENS, HistoryModeConflict, InputBudgetError, sampling_settings
from sash.config import model_api_key
from sash.protocol.action_validation import validate_action_reply
from sash.protocol.reasoning_history import check_thought_format
from sash.special_tokens import ACTION_START, IM_END

MAX_FRAME_BYTES = 2 * 1024 * 1024
MAX_PROMPT_BYTES = 32 * 1024
MAX_JSON_BYTES = ((MAX_FRAME_BYTES + 2) // 3) * 4 + 6 * MAX_PROMPT_BYTES + 4096
MAX_INDEX = (1 << 53) - 1
# A split prefill has a small cost even before worker queueing. Allow
# back-to-back clients to finish encoding their JPEG before taking the slot.
FRAME_GRACE_SECONDS = 0.016
COOKIE = "lumine_session"
LAN_NETWORKS = tuple(map(ipaddress.ip_network, (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7", "fe80::/10",
)))
log = logging.getLogger("uvicorn.error")


def _integer(value, label, low, high):
    if isinstance(value, str) and value.isascii() and value.isdecimal() and len(value) <= 16:
        value = int(value)
    if type(value) is not int or not low <= value <= high:
        raise HTTPException(400, f"{label} must be an integer from {low} to {high}")
    return value


def _system_prompt(value):
    if not isinstance(value, str) or not value.strip():
        raise HTTPException(400, "A non-empty system prompt is required")
    try:
        size = len(value.encode())
    except UnicodeEncodeError:
        raise HTTPException(400, "Invalid Unicode in system prompt") from None
    if size > MAX_PROMPT_BYTES:
        raise HTTPException(413, "System prompt exceeds 32 KiB")
    return value


def _json_object(data):
    try:
        value = json.loads(data)
    except (ValueError, UnicodeError, RecursionError):
        raise HTTPException(400, "Invalid JSON") from None
    if not isinstance(value, dict):
        raise HTTPException(400, "Expected a JSON object")
    return value


async def _read_body(request, limit):
    length = request.headers.get("content-length")
    if length is not None:
        if not length.isascii() or not length.isdecimal() or len(length) > 12:
            raise HTTPException(400, "Invalid Content-Length")
        if int(length) > limit:
            raise HTTPException(413, "Request body is too large")
    data = bytearray()
    try:
        async with asyncio.timeout(10):
            async for chunk in request.stream():
                if len(data) + len(chunk) > limit:
                    raise HTTPException(413, "Request body is too large")
                data.extend(chunk)
    except (TimeoutError, ClientDisconnect):
        raise HTTPException(408, "Incomplete request body") from None
    return bytes(data)


def _decode_jpeg(data):
    if len(data) > MAX_FRAME_BYTES:
        raise HTTPException(413, "JPEG exceeds 2 MiB")
    try:
        with Image.open(io.BytesIO(data), formats=["JPEG"]) as frame:
            if max(frame.size) > 4096 or frame.width * frame.height > 4_194_304:
                raise HTTPException(413, "JPEG dimensions are too large")
            return frame.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(400, "Expected a complete JPEG image") from None


def _timed_decode(data):
    """Decode on the CPU without touching model or session state."""
    started = time.perf_counter()
    frame = _decode_jpeg(data)
    return frame, (time.perf_counter() - started) * 1000


@dataclass
class Turn:
    system: str
    frame: bytes
    index: int
    max_tokens: int
    action_only: bool
    include_context: bool


def _chat_turn(data, next_index, reasoning):
    body = _json_object(data)
    for flag in ("stream", "action_only", "include_reasoning_context"):
        if flag in body and type(body[flag]) is not bool:
            raise HTTPException(400, f"{flag} must be a JSON boolean")
    if body.get("stream"):
        raise HTTPException(400, "Streaming is unavailable on the Apple backend")
    messages = body.get("messages")
    if (not isinstance(messages, list) or len(messages) < 2
            or not isinstance(messages[0], dict) or messages[0].get("role") != "system"
            or not isinstance(messages[-1], dict) or messages[-1].get("role") != "user"):
        raise HTTPException(400, "Expected a system prompt and a current user frame")
    system = _system_prompt(messages[0].get("content"))
    content = messages[-1].get("content")
    if (not isinstance(content, list) or len(content) != 1
            or not isinstance(content[0], dict) or content[0].get("type") != "image_url"):
        raise HTTPException(400, "Expected one image_url in the current user turn")
    image_url = content[0].get("image_url")
    if isinstance(image_url, dict):
        image_url = image_url.get("url")
    prefix = "data:image/jpeg;base64,"
    if not isinstance(image_url, str) or not image_url.startswith(prefix):
        raise HTTPException(400, "Expected an inline base64 JPEG")
    try:
        frame = base64.b64decode(image_url[len(prefix):], validate=True)
    except ValueError:
        raise HTTPException(400, "Invalid base64 JPEG") from None
    index = _integer(messages[-1].get("observation_index", next_index), "observation_index", 0, MAX_INDEX)
    budget = _integer(body.get("max_completion_tokens", body.get("max_tokens", MAX_OUTPUT_TOKENS)),
                      "max_tokens", 1, MAX_OUTPUT_TOKENS)
    return Turn(system, frame, index, budget, not reasoning or body.get("action_only", False),
                reasoning and body.get("include_reasoning_context", False))


class Session:
    """Accessed only by the dedicated model thread, including resets and replay."""

    def __init__(self, backend, idle_seconds, reasoning):
        self.backend = backend
        self.idle_seconds = idle_seconds
        self.reasoning = reasoning
        self.clear()

    def clear(self):
        self.session_id = None
        self.system = None
        self.reset_id = self.reset_owner = self.reset_system = None
        self.last_used = 0.0
        self.last_index = -1
        self.last_signature = self.last_body = None

    def dispatch(self, path, data, headers, owner, secure_cookie, submitted_at=None, image_job=None):
        # Test the lease at submission, after reading the entire request.
        # Waiting behind optional prefill does not count as client idle time.
        now = time.monotonic()
        arrived = now if submitted_at is None else submitted_at
        queued = (now - arrived) * 1000
        if self.session_id and arrived - self.last_used >= self.idle_seconds:
            self.backend.reset()
            self.clear()
        request_id = headers.get("x-evaluation-request-id")
        if request_id is not None and (not request_id.isascii() or not request_id.isprintable()
                                       or not 1 <= len(request_id) <= 128):
            raise HTTPException(400, "Invalid X-Evaluation-Request-Id")
        if path == "/reset":
            body = _json_object(data) if data else {}
            system = _system_prompt(body["system"]) if "system" in body else None
            repeated = request_id and request_id == self.reset_id and owner in (self.reset_owner, self.session_id)
            if repeated:
                if self.reset_system != system:
                    raise HTTPException(409, "Reset request ID reused with a different prompt")
            else:
                if self.session_id and owner != self.session_id:
                    raise HTTPException(409, "session already active")
                self.backend.reset()
                self.clear()
                self.session_id = secrets.token_urlsafe(32)
                self.system = self.reset_system = system
                self.reset_id, self.reset_owner = request_id, owner
            self.last_used = time.monotonic()
            response = JSONResponse({"status": "ok", "session_id": self.session_id})
            response.set_cookie(COOKIE, self.session_id, httponly=True, secure=secure_cookie, samesite="strict")
            return response

        if owner != self.session_id or (path != "/v1/chat/completions" and not self.session_id):
            raise HTTPException(409, "session expired")
        if path == "/release":
            self.backend.reset()
            self.clear()
            response = JSONResponse({"status": "ok"})
            response.delete_cookie(COOKIE)
            return response

        if path == "/v1/frames":
            if self.system is None:
                raise HTTPException(400, "Supply a system prompt in POST /reset before sending raw frames")
            turn = Turn(self.system, data,
                        _integer(headers.get("x-frame-index"), "X-Frame-Index", 0, MAX_INDEX),
                        _integer(headers.get("x-max-tokens", MAX_OUTPUT_TOKENS), "X-Max-Tokens", 1, MAX_OUTPUT_TOKENS),
                        not self.reasoning, self.reasoning)
        else:
            turn = _chat_turn(data, self.last_index + 1, self.reasoning)

        return self.complete(turn, queued, image_job)

    def complete(self, turn, queue_ms=0.0, image_job=None):
        # A JSON completion without a lease is a one-shot request. The normal
        # Windows client owns a lease from /reset throughout a game.
        one_shot = self.session_id is None
        changed_prompt = self.system != turn.system
        signature = (hashlib.sha256(turn.frame).digest(), turn.max_tokens, turn.action_only, turn.include_context)
        if not changed_prompt and turn.index <= self.last_index:
            if turn.index == self.last_index and signature == self.last_signature:
                self.last_used = time.monotonic()
                return Response(self.last_body, media_type="application/json", headers={
                    "X-Evaluation-Timing": json.dumps({
                        "replayed": True, "generate_ms": 0.0, "queue_ms": round(queue_ms, 3),
                    }, separators=(",", ":")),
                })
            raise HTTPException(409, "Stale or conflicting frame index")
        started = time.perf_counter()
        frame, decode_ms = _timed_decode(turn.frame) if image_job is None else image_job.result()
        decoded = time.perf_counter()
        if changed_prompt:
            self.backend.reset()
            self.last_index = -1
            self.last_signature = self.last_body = None
            self.system = turn.system
        try:
            generation_started = time.perf_counter()
            reply = self.backend.generate(turn.system, frame, turn.max_tokens,
                                          action_only=turn.action_only, observation_index=turn.index)
            generated = time.perf_counter()
            validate_action_reply(reply)
            content = reply.removesuffix(IM_END)
            thought = check_thought_format(content)
            if (thought and not thought["accepted"]) or (turn.action_only and not content.startswith(ACTION_START)):
                raise ValueError("Invalid model reply for the selected mode")
            result = {
                "id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion",
                "created": int(time.time()), "model": "Lumine2",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            }
            if turn.include_context:
                result["reasoning_context"] = self.backend.last_reasoning_context
            response = JSONResponse(result)
            finished = time.perf_counter()
            response.headers["X-Evaluation-Timing"] = json.dumps({
                **getattr(self.backend, "last_metrics", {}),
                "queue_ms": round(queue_ms, 3),
                "image_decode_ms": round(decode_ms, 3),
                "image_wait_ms": round((decoded - started) * 1000, 3),
                "generate_ms": round((generated - generation_started) * 1000, 3),
                "server_total_ms": round((finished - started) * 1000, 3),
            }, separators=(",", ":"))
        except HistoryModeConflict as exc:
            raise HTTPException(409, str(exc)) from None
        except Exception as exc:
            # Generation can fail after a backend mutates its history. Fail the
            # lease closed so retrying the frame starts from a known state.
            if not one_shot:
                self.clear()
                self.backend.reset()
            if isinstance(exc, InputBudgetError):
                raise HTTPException(400, str(exc)) from None
            log.exception("Apple inference failed")
            raise HTTPException(502, "Model generation failed. Reset the session.") from None
        finally:
            if one_shot:
                self.clear()
                self.backend.reset()
        if not one_shot:
            self.last_used = time.monotonic()
            self.last_index, self.last_signature, self.last_body = turn.index, signature, response.body
        return response


def create_app(backend=None, *, backend_factory=None, api_key=None, history_frames=2,
               session_idle_seconds=60.0, reasoning=False, reasoning_history_rounds=0, force_thinking_steps=0,
               prepare_next_frame=False):
    if (backend is None) == (backend_factory is None):
        raise ValueError("Provide one backend or backend_factory")
    if not math.isfinite(session_idle_seconds) or session_idle_seconds <= 0:
        raise ValueError("session_idle_seconds must be positive and finite")
    bearer = f"Bearer {api_key}".encode() if api_key else None
    session = Session(backend, session_idle_seconds, reasoning)
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lumine-model")
    image_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lumine-image")
    preparing = threading.Event()
    image_slot = threading.BoundedSemaphore()
    busy = False
    prepare_timer = None
    last_sent = None
    ticket = 0
    prepare = prepare_next_frame and not reasoning and history_frames == 2

    def prepare_prefix(path, request_ticket):
        # All MLX state belongs to this worker. Do not hold the HTTP busy
        # flag while the next observation is being collected.
        # A newer request can arrive after the timer fired but before
        # the worker started. Leave the queued slot to that request.
        if request_ticket != ticket or not session.session_id or session.system is None:
            return
        if time.monotonic() - session.last_used >= session.idle_seconds:
            return
        preparing.set()
        try:
            if path == "/reset":
                session.backend.prime_system(session.system)
            else:
                session.backend.prepare_next_frame(session.system)
        except Exception:
            # Preparation builds a private branch and publishes only when
            # complete. A miss or unsupported shape can use ordinary prefill.
            log.warning("Skipped optional prefill for the next frame.")
        finally:
            preparing.clear()

    async def after_send(path, request_ticket, idle):
        nonlocal prepare_timer, last_sent
        if request_ticket == ticket:
            # Give continuous clients a chance to send the next frame.
            # If the last frame followed a pause, start as soon as its
            # reply leaves the server. This never delays the response.
            loop = asyncio.get_running_loop()
            last_sent = loop.time()
            grace = 0.006 if path == "/reset" else FRAME_GRACE_SECONDS
            prepare_timer = loop.call_later(
                0.0 if idle else grace, executor.submit, prepare_prefix, path, request_ticket)

    def unload_backend():
        # MLX streams belong to the creating thread. Release the model and
        # retire its streams before shutting down this single-worker executor.
        session.backend = None
        mx = sys.modules.get("mlx.core")
        if mx is not None:
            mx.clear_streams()

    @asynccontextmanager
    async def lifespan(app):
        nonlocal ticket
        try:
            if backend_factory is not None:
                session.backend = await asyncio.get_running_loop().run_in_executor(executor, backend_factory)
            yield
        finally:
            ticket += 1
            if prepare_timer is not None:
                prepare_timer.cancel()
            try:
                await asyncio.get_running_loop().run_in_executor(executor, unload_backend)
            finally:
                executor.shutdown(wait=True)
                image_executor.shutdown(wait=True, cancel_futures=True)

    async def handle(request: Request):
        nonlocal busy, ticket
        if bearer is not None and not hmac.compare_digest(request.headers.get("authorization", "").encode(), bearer):
            raise HTTPException(401, "Bearer authentication required", headers={"WWW-Authenticate": "Bearer"})
        if "origin" in request.headers:
            raise HTTPException(403, "Browser origins are unsupported")
        path = request.url.path
        if path == "/health":
            return JSONResponse({
                "status": "ok", "engine": "apple", "transport": "jpeg-v1", "busy": busy,
                "runtime": getattr(session.backend, "runtime_info", {}),
                **getattr(session.backend, "sampling", {}),
                "reasoning": reasoning, "force_thinking_steps": force_thinking_steps,
                "action_window_frames": history_frames, "reasoning_history_rounds": reasoning_history_rounds,
                "max_len": session.backend.max_len, "max_output_tokens": MAX_OUTPUT_TOKENS,
            })
        if busy:
            raise HTTPException(409, "Model inference slot is busy", headers={"Retry-After": "1"})
        busy = True
        ticket += 1
        request_ticket = ticket
        idle = (path == "/v1/frames" and last_sent is not None
                and asyncio.get_running_loop().time() - last_sent > FRAME_GRACE_SECONDS)
        if prepare_timer is not None:
            prepare_timer.cancel()
        future = None

        def release_slot(completed):
            nonlocal busy
            busy = False
            # Retrieve a possible exception even if the HTTP task disconnected.
            if not completed.cancelled():
                completed.exception()

        try:
            kind = request.headers.get("content-type", "").partition(";")[0].lower()
            if path == "/v1/frames" and kind != "image/jpeg":
                raise HTTPException(415, "Expected Content-Type image/jpeg")
            limit = {"/v1/frames": MAX_FRAME_BYTES, "/reset": 6 * MAX_PROMPT_BYTES + 64,
                     "/release": 0, "/v1/chat/completions": MAX_JSON_BYTES}[path]
            data = await _read_body(request, limit)
            if path != "/v1/frames" and data and kind != "application/json":
                raise HTTPException(415, "Expected Content-Type application/json")
            owner = request.headers.get("x-session-id", request.cookies.get(COOKIE))
            submitted = time.monotonic()
            image_job = None
            # Only overlap a JPEG while a known owner is waiting for model work.
            # The model thread still checks the lease, replay and frame index
            # before looking at the result, including any decoding error.
            if (path == "/v1/frames" and preparing.is_set() and owner and owner == session.session_id
                    and image_slot.acquire(blocking=False)):
                try:
                    image_job = image_executor.submit(_timed_decode, data)
                except RuntimeError:
                    image_slot.release()
                else:
                    image_job.add_done_callback(lambda _: image_slot.release())
            future = asyncio.get_running_loop().run_in_executor(
                executor, session.dispatch, path, data, request.headers, owner, request.url.scheme == "https",
                submitted, image_job,
            )
            response = await asyncio.shield(future)
            response.headers["Cache-Control"] = "no-store"
            if prepare and path in ("/reset", "/v1/frames") and isinstance(response, JSONResponse):
                response.background = BackgroundTask(after_send, path, request_ticket, idle)
            request_id = request.headers.get("x-evaluation-request-id")
            if request_id:
                response.headers["X-Evaluation-Request-Id"] = request_id
            return response
        finally:
            if future is None:
                busy = False
            elif future.done():
                # Awaiting an already completed dispatch need not yield to
                # the loop. Free the slot before sending the response.
                release_slot(future)
            else:
                # A disconnected request must keep its slot while the model
                # is still running, even though its HTTP task has ended.
                future.add_done_callback(release_slot)

    async def http_error(request, exc):
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code, headers=exc.headers)

    routes = [Route("/health", handle, methods=["GET"])]
    routes.extend(Route(path, handle, methods=["POST"])
                  for path in ("/reset", "/release", "/v1/frames", "/v1/chat/completions"))
    return Starlette(routes=routes, lifespan=lifespan, exception_handlers={HTTPException: http_error})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--checkpoint-loading", choices=("auto", "layerwise", "eager"), default="auto",
                        help="Auto evaluates dense checkpoint layers individually and quantized checkpoints together.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--tls-certfile")
    parser.add_argument("--tls-keyfile")
    parser.add_argument("--prepare-next-frame", action="store_true",
                        help="Use idle time after reset and between two-frame Instant requests for prefill.")
    parser.add_argument("--history-frames", type=int, default=2, help="Action window including the current frame")
    parser.add_argument("--history-trim", type=int, default=1, help="Evict this many action frames per slide")
    parser.add_argument("--max-len", type=int, default=8192)
    parser.add_argument("--reasoning", action="store_true")
    parser.add_argument("--reasoning-history-rounds", type=int, default=2)
    parser.add_argument("--force-thinking-steps", type=int, default=0)
    parser.add_argument("--session-idle-seconds", type=float, default=60.0)
    parser.add_argument("--episode-trim", type=int, default=1,
                        help="Evict this many episodes when the episodic window is full (default %(default)s)")
    parser.add_argument("--draft-tokens", type=int, default=16,
                        help="Longest copied draft verified per forward pass while sampling an action; "
                             "0 samples one token per pass (default %(default)s)")
    parser.add_argument("--prefill-chunk", type=int, default=1024,
                        help="Tokens per language prefill pass (default %(default)s)")
    parser.add_argument("--mlx-cache-gb", type=float, default=4.0,
                        help="Upper bound on MLX's cache of freed buffers (default %(default)s GB). "
                             "Context lengths change every turn, so an unbounded cache keeps growing.")
    sampling_options = parser.add_argument_group("decoding")
    sampling_options.add_argument("--action-temperature", type=float,
                                  help="Action temperature (default %(default)s). Set to 0 for greedy actions.")
    sampling_options.add_argument("--action-top-p", type=float,
                                  help="Action nucleus probability (default %(default)s).")
    sampling_options.add_argument("--reasoning-temperature", type=float,
                                  help="Thought temperature (default %(default)s). Set to 0 for greedy thoughts.")
    sampling_options.add_argument("--reasoning-top-p", type=float,
                                  help="Thought nucleus probability (default %(default)s).")
    sampling_options.add_argument("--seed", type=int, help="Optional unsigned 32-bit sampling seed.")
    defaults = sampling_settings()
    parser.set_defaults(**defaults)
    args = parser.parse_args(argv)
    if args.host == "localhost":
        args.host = "127.0.0.1"
    try:
        address = ipaddress.ip_address(args.host)
    except ValueError:
        parser.error("--host must be localhost or a numeric IP address")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be from 1 to 65535")
    try:
        api_key = model_api_key()
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if api_key and (not api_key.isascii() or not api_key.isprintable() or any(c.isspace() for c in api_key)):
        parser.error("MODEL_API_KEY must contain printable ASCII characters without whitespace")
    if bool(args.tls_certfile) != bool(args.tls_keyfile):
        parser.error("Supply both --tls-certfile and --tls-keyfile")
    if not address.is_loopback and not any(address in network for network in LAN_NETWORKS):
        parser.error("--host must be a loopback or a specific private LAN interface address")
    if not address.is_loopback and not (api_key and args.tls_certfile):
        parser.error("LAN binding requires MODEL_API_KEY, --tls-certfile and --tls-keyfile")
    if args.history_frames < 1 or args.max_len < 1 or min(args.reasoning_history_rounds, args.force_thinking_steps) < 0:
        parser.error("History window and max length must be positive and reasoning settings must be nonnegative")
    max_trim = max(1, args.history_frames - 1)
    if not 1 <= args.history_trim <= max_trim:
        parser.error(f"--history-trim must be between 1 and {max_trim} for this window")
    if not math.isfinite(args.session_idle_seconds) or args.session_idle_seconds <= 0:
        parser.error("--session-idle-seconds must be positive and finite")
    if args.draft_tokens < 0 or args.prefill_chunk < 1:
        parser.error("--draft-tokens must be nonnegative and --prefill-chunk positive")
    if not 1 <= args.episode_trim <= max(1, args.reasoning_history_rounds if args.reasoning else 0):
        parser.error("--episode-trim must be between 1 and the number of reasoning history rounds")
    if not math.isfinite(args.mlx_cache_gb) or args.mlx_cache_gb < 0:
        parser.error("--mlx-cache-gb must be zero or a positive number")
    try:
        sampling = sampling_settings(**{name: getattr(args, name) for name in defaults})
    except ValueError as exc:
        parser.error(str(exc))
    rounds = args.reasoning_history_rounds if args.reasoning else 0
    force_steps = args.force_thinking_steps if args.reasoning else 0

    def load_backend():
        from sash.apple_backend import AppleBackend
        return AppleBackend(args.model_path, args.history_frames, reasoning_history_rounds=rounds,
                            force_thinking_steps=force_steps, max_len=args.max_len, history_trim=args.history_trim,
                            checkpoint_loading=args.checkpoint_loading, draft_tokens=args.draft_tokens,
                            prefill_chunk=args.prefill_chunk, episode_trim=args.episode_trim,
                            cache_limit_bytes=int(args.mlx_cache_gb * 1024**3), **sampling)

    app = create_app(backend_factory=load_backend, api_key=api_key, history_frames=args.history_frames,
                     reasoning=args.reasoning, reasoning_history_rounds=rounds, force_thinking_steps=force_steps,
                     session_idle_seconds=args.session_idle_seconds, prepare_next_frame=args.prepare_next_frame)
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, ssl_certfile=args.tls_certfile, ssl_keyfile=args.tls_keyfile,
                limit_concurrency=32, timeout_keep_alive=5, proxy_headers=False)


if __name__ == "__main__":
    main()
