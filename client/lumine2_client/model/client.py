"""Model client for an already-running Lumine model server.

  Set MODEL_API_URL or MODEL_BASE_URL to connect to the server; there is no
  lifecycle management. Sampling (temperature, top-p) is configured on the
  server and is not sent by this client.

Configuration:
  MODEL_NAME                  model name in requests (default: Lumine2)
  MODEL_API_KEY               bearer token (optional for local servers)
  MODEL_API_KEY_FILE          read token from this file when MODEL_API_KEY is unset
  MODEL_MAX_TOKENS            default 512
  MODEL_TIMEOUT               general request timeout in seconds (default 60)
  MODEL_FRAME_TIMEOUT         Apple JPEG response timeout in seconds (default 240,
                              or MODEL_TIMEOUT when explicitly configured)

Usage:
  with make_model_client() as client:
      content = client.complete(messages)
"""

import base64
import json
import math
import os
import threading
import uuid
from datetime import datetime
from pathlib import Path
from time import perf_counter, time as wall_time
from urllib.parse import urlsplit

import orjson
import requests

from lumine2_client.paths import CLIENT_ROOT

_DOTENV_LOADED = False

DEFAULT_BASE_URL = "http://localhost:8000"
DEFAULT_MODEL    = "Lumine2"
# The server's /health "reasoning" flag (start.sh --reasoning / --no-reasoning)
# selects the evaluation mode, and each mode has its own prompt ending in
# prompts/modes/:
#   true  -> reasoning: Adaptive Thinking with sparse reasoning history
#   false -> instant:   actions only, a plain sliding window of frames
MODES = {True: "reasoning", False: "instant"}


def make_model_client(server_url=None):
    """Return a context manager that yields a ready ModelClient."""
    _load_dotenv()
    key = _getenv("MODEL_API_KEY")
    key_file = _getenv("MODEL_API_KEY_FILE")
    if not key and key_file:
        key = Path(key_file).read_text(encoding="utf-8-sig").strip()
        if not key:
            raise ValueError("MODEL_API_KEY_FILE is empty")
    return ModelClient(
        api_url=_resolve_api_url(server_url),
        model=_getenv("MODEL_NAME", default=DEFAULT_MODEL),
        api_key=key,
        direct=server_url is not None,
        max_tokens=int(_getenv("MODEL_MAX_TOKENS", default="512")),
        timeout=float(_getenv("MODEL_TIMEOUT", default="60.0")),
        frame_timeout=float(_getenv("MODEL_FRAME_TIMEOUT", "MODEL_TIMEOUT", default="240.0")),
    )



class ModelClient:
    """Lumine client supporting Sash chat completions and session-bound JPEG frames."""

    def __init__(self, api_url, model, api_key=None, max_tokens=512, timeout=60.0, *, direct=False,
                 frame_timeout=None):
        self.api_url = api_url
        self.base_url = api_url.removesuffix("/chat/completions").removesuffix("/v1")
        self.model = model
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.frame_timeout = timeout if frame_timeout is None else frame_timeout
        if max_tokens <= 0 or not all(math.isfinite(t) and t > 0 for t in (timeout, self.frame_timeout)):
            raise ValueError("MODEL_MAX_TOKENS, MODEL_TIMEOUT and MODEL_FRAME_TIMEOUT must be positive and finite")
        if api_key and (not api_key.isascii() or not api_key.isprintable() or any(c.isspace() for c in api_key)):
            raise ValueError("The model API key must be a single ASCII token")
        self._session = requests.Session()
        if direct:
            # Explicit two-machine connections never forward frames via a system proxy.
            self._session.trust_env = False
            self._session.verify = _getenv("REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", default=True)
        if api_key:
            self._session.headers["Authorization"] = f"Bearer {api_key}"
        self._session_lock = threading.Lock()
        self._active_requests = 0
        self._closing = False
        self.server_reasoning = None
        self.server_config = None
        self.raw_frames = False
        self.session_id = None
        self._reset_id = None
        self.last_reasoning_context = None
        self.last_request_timing = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        """Close now, or let the last in-flight request close its own session."""
        with self._session_lock:
            if self._closing:
                return
            self._closing = True
            idle = self._active_requests == 0
        if idle:
            self._close_session()

    def _close_session(self):
        try:
            if self.session_id:
                self._session.post(self.base_url + "/release",
                                   headers={"X-Session-Id": self.session_id},
                                   allow_redirects=False, timeout=1)
        except requests.RequestException:
            pass  # The server expires abandoned leases.
        finally:
            self._session.close()

    def _request(self, method, url, *, on_response=None, **kwargs):
        # StopController may abandon its wait while requests is still blocked.
        # Never close or reuse that session until the worker has returned.
        with self._session_lock:
            if self._closing:
                raise RuntimeError("Model client is closed")
            self._active_requests += 1
        try:
            response = getattr(self._session, method)(url, allow_redirects=False, **kwargs)
            if response.is_redirect:
                raise RuntimeError("Model server redirected the request. Configure its final URL.")
            if on_response is not None:
                on_response(response)
            return response
        finally:
            with self._session_lock:
                self._active_requests -= 1
                close = self._closing and self._active_requests == 0
            if close:
                self._close_session()

    @property
    def mode(self):
        """Evaluation mode chosen by the server, set by check_server_config()."""
        return MODES.get(self.server_reasoning)

    @property
    def reasoning_history(self):
        return self.server_reasoning is True

    def check_server_config(self, *, log_path=None):
        """Validate server-owned context policy, select the mode, and log it."""
        health_url = self.base_url + "/health"
        try:
            response = self._request("get", health_url, timeout=self.timeout)
            response.raise_for_status()
            health = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise RuntimeError(f"Cannot read model server configuration at {health_url}: {exc}") from exc

        if not isinstance(health, dict):
            raise RuntimeError("Server /health must return a JSON object")
        reasoning = health.get("reasoning")
        if type(reasoning) is not bool:
            raise RuntimeError("Server /health must expose a boolean \"reasoning\" "
                               "(start the server with --reasoning or --no-reasoning)")
        mode = MODES[reasoning]
        required = ["reasoning", "force_thinking_steps", "action_window_frames", "max_len"]
        if reasoning:
            required.append("reasoning_history_rounds")
        missing = [key for key in required if key not in health]
        if missing:
            raise RuntimeError(f"Server /health must expose {', '.join(missing)} in {mode} mode")
        config = {key: health[key] for key in required}
        self.raw_frames = health.get("transport") == "jpeg-v1"
        if self.raw_frames:
            config["transport"] = "jpeg-v1"
            if isinstance(health.get("runtime"), dict):
                config["runtime"] = health["runtime"]
        if type(config["force_thinking_steps"]) is not int:
            raise RuntimeError("Server /health must expose integer force_thinking_steps")
        if reasoning:
            rounds = config["reasoning_history_rounds"]
            if type(rounds) is not int or rounds < 0:
                raise RuntimeError("Server /health must expose reasoning_history_rounds >= 0")
        sampling_keys = ["action_temperature", "action_top_p", "seed"]
        if reasoning:
            sampling_keys = ["reasoning_temperature", "reasoning_top_p", *sampling_keys]
        for key in sampling_keys:
            if key in health:
                config[key] = health[key]
        print(f"Model server configuration ({mode} mode): "
              + json.dumps(config, ensure_ascii=False), flush=True)

        self.server_reasoning = reasoning
        self.server_config = config
        if log_path is None:
            return config
        config_path = Path(str(log_path) + ".server.jsonl")
        config_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "api_url": self.api_url,
            "mode": mode,
            "reasoning": reasoning,
            "server_config": config,
        }
        with config_path.open("a", encoding="utf-8") as fout:
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
        return config

    def reset(self, system=None) -> None:
        """Call POST /reset on the server to clear KV cache and history."""
        self.last_reasoning_context = None
        self.last_request_timing = None
        reset_url = self.base_url + "/reset"
        try:
            if self.raw_frames:
                if not system:
                    raise ValueError("A system prompt is required for a JPEG session")
                # A lost reply may have rotated the lease. Repeat the same reset
                # ID on recovery so the server can return the committed result.
                if self._reset_id is None:
                    self._reset_id = uuid.uuid4().hex
                headers = {"X-Evaluation-Request-Id": self._reset_id}
                if self.session_id:
                    headers["X-Session-Id"] = self.session_id
                for attempt in range(2):
                    try:
                        self._request("post", reset_url, json={"system": system}, headers=headers,
                                      timeout=self.timeout, on_response=self._adopt_session)
                    except requests.exceptions.SSLError:
                        raise
                    except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
                        if attempt:
                            raise
                    else:
                        break
            else:
                self._request("post", reset_url, timeout=10).raise_for_status()
        except requests.HTTPError as exc:
            raise RuntimeError(f"Server reset failed (HTTP {exc.response.status_code}): "
                               f"{exc.response.text[:500]}") from exc
        except requests.RequestException as exc:
            raise RuntimeError(f"Server reset failed: {exc}") from exc


    def _adopt_session(self, response):
        # Record the new lease before the last in-flight request can be closed.
        response.raise_for_status()
        body = response.json()
        lease = body.get("session_id") if isinstance(body, dict) else None
        if not isinstance(lease, str) or not lease.strip():
            raise RuntimeError("Server /reset must return a non-empty session_id")
        self.session_id = lease
        self._reset_id = None

    def complete_frame(self, jpeg, system_message, *, observation_index):
        if self.raw_frames:
            if not self.session_id:
                raise RuntimeError("Reset the server before submitting a JPEG frame")
            headers = {"Content-Type": "image/jpeg", "X-Session-Id": self.session_id,
                       "X-Frame-Index": str(observation_index), "X-Max-Tokens": str(self.max_tokens)}
            # A cold model may need a long read deadline. Detect an unavailable
            # LAN host quickly when opening a fresh connection.
            deadlines = (min(5.0, self.timeout, self.frame_timeout), self.frame_timeout)
            return self._completion(self.base_url + "/v1/frames", jpeg, headers, 0, deadlines)
        encoded = base64.b64encode(jpeg).decode("ascii")
        content = [{"type": "image_url", "image_url": "data:image/jpeg;base64," + encoded}]
        return self.complete([system_message, {"role": "user", "content": content}],
                             observation_index=observation_index)

    def complete(self, messages: list, model=None, *, observation_index=None) -> str:
        payload = {
            "model": model or self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        headers = {"Content-Type": "application/json"}
        if self.reasoning_history:
            payload["include_reasoning_context"] = True
            if observation_index is not None:
                # The server keeps this field in its history, so logged
                # reasoning rounds can be matched to locally saved frames.
                payload["messages"] = [dict(message) for message in messages]
                payload["messages"][-1]["observation_index"] = observation_index
        else:
            # Instant mode: the server forces <|action_start|> and masks all
            # thought markers (action_only_v1), so replies are actions only.
            payload["action_only"] = True
        encode_started = perf_counter()
        encoded_payload = orjson.dumps(payload)
        encode_ms = (perf_counter() - encode_started) * 1000
        return self._completion(self.api_url, encoded_payload, headers, encode_ms, self.timeout)

    def _completion(self, url, encoded_payload, headers, encode_ms, timeout):
        self.last_reasoning_context = None
        self.last_request_timing = None
        request_id = uuid.uuid4().hex
        headers["X-Evaluation-Request-Id"] = request_id
        try:
            timing = {
                "request_id": request_id,
                "request_bytes": len(encoded_payload),
                "request_json_encode_ms": encode_ms,
                "request_started_at_unix": wall_time(),
                "request_started_monotonic": perf_counter(),
            }
            # Publish immutable snapshots so StopController teardown never races dict mutation.
            self.last_request_timing = dict(timing)
            try:
                resp = self._request("post", url, data=encoded_payload, headers=headers, timeout=timeout)
            finally:
                timing.update(
                    response_received_at_unix=wall_time(),
                    response_received_monotonic=perf_counter(),
                )
                self.last_request_timing = dict(timing)
            resp.raise_for_status()
            timing["response_bytes"] = len(resp.content)
            server_timing = resp.headers.get("X-Evaluation-Timing")
            if isinstance(server_timing, str):
                try:
                    parsed_timing = orjson.loads(server_timing)
                    if isinstance(parsed_timing, dict):
                        timing["server_timing"] = parsed_timing
                except ValueError:
                    pass  # Diagnostic headers must not break inference.
            decode_started = perf_counter()
            body = orjson.loads(resp.content)
            timing["response_json_decode_ms"] = (perf_counter() - decode_started) * 1000
            self.last_request_timing = dict(timing)
        except requests.HTTPError as exc:
            raise RuntimeError(
                f"Model API HTTP {exc.response.status_code}: {exc.response.text[:500]}"
            ) from exc
        except requests.RequestException as exc:
            raise RuntimeError(f"Model API request failed: {exc}") from exc

        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(
                f"Unexpected API response: {json.dumps(body)[:500]}"
            ) from exc

        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("Model API returned an empty message")
        if not self.reasoning_history:
            # Instant mode: the server owns the sliding window; nothing to track here.
            return content
        # The server returns the sparse reasoning prefix it actually used, as
        # text with image_ref placeholders; images live in the observation log.
        context = body.get("reasoning_context")
        if not isinstance(context, dict) or not isinstance(context.get("history"), list):
            raise RuntimeError("Server must return reasoning_context.history in reasoning mode")
        self.last_reasoning_context = context
        return content



def _resolve_api_url(server_url=None):
    base = (server_url or _getenv("MODEL_API_URL", "MODEL_BASE_URL", default=DEFAULT_BASE_URL)).rstrip("/")
    parts = urlsplit(base)
    if (parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None
            or parts.password is not None or parts.query or parts.fragment):
        raise ValueError("Use an HTTP(S) server URL without credentials, query or fragment")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


def _getenv(*names, default=None):
    for name in names:
        v = os.environ.get(name)
        if v:
            return v
    return default


def _load_dotenv():
    global _DOTENV_LOADED
    if _DOTENV_LOADED:
        return
    _DOTENV_LOADED = True
    protected = set(os.environ)
    for path in _dotenv_candidates():
        _load_file(path, protected)


def _dotenv_candidates():
    return [CLIENT_ROOT / ".env", Path.cwd() / ".env"]


def _load_file(path, protected):
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, sep, val = line.partition("=")
        if not sep:
            continue
        key = key.strip()
        if not key or key in protected:
            continue
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        os.environ[key] = val
