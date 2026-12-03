"""Per-step inference worker for the real-time evaluation loop."""

import copy
from http.client import IncompleteRead
import json
import time

import cv2
import numpy as np
import requests

from lumine2_client.model.action_protocol import DEFAULT_FRAME_HEIGHT, empty_action_batch, frame_dimensions


def error_details(exc, phase):
    """Keep transport failures distinct from permanent client/config errors."""
    causes = []
    current = exc
    while current is not None and all(current is not item for item in causes):
        causes.append(current)
        current = current.__cause__ or current.__context__
    for cause in causes:
        response = getattr(cause, "response", None)
        status = getattr(response, "status_code", None)
        if isinstance(status, int):
            body_text = ""
            try:
                body_text = (getattr(response, "text", "") or "").lower()
            except Exception:
                pass
            busy_409 = status == 409 and "slot is busy" in body_text
            expired = status == 409 and "session expired" in body_text
            return dict(error_type=type(cause).__name__, http_status=status,
                        session_expired=expired,
                        retryable=status in {408, 429} or busy_409 or expired or 500 <= status < 600)
    cause = causes[-1]
    invalid_request = any(isinstance(item, (
        requests.exceptions.InvalidURL, requests.exceptions.InvalidSchema,
        requests.exceptions.MissingSchema, requests.exceptions.InvalidHeader, requests.exceptions.SSLError,
    )) for item in causes)
    # Requests wraps low-level errors (e.g. IncompleteRead) in transport
    # exceptions. Inspect the whole chain, not just its innermost cause.
    retryable = not invalid_request and any(isinstance(item, (
        requests.RequestException, TimeoutError, ConnectionError, json.JSONDecodeError,
        IncompleteRead,
    )) for item in causes)
    if phase == "parse" and isinstance(cause, ValueError):
        retryable = True
    return dict(error_type=type(cause).__name__, retryable=retryable)


def infer_action(model_client, frame, instruction, system_message,
                 observation_index, process_frame, parse_output, *, log_frames=True):
    """Return an action and its log record; only the caller writes the log."""
    started = time.perf_counter()
    record = {"observation_index": observation_index, "instruction": instruction,
              "processed_frame": None, "raw_output": None,
              "request_started_at_unix": None, "response_received_at_unix": None,
              "inference_started_monotonic": started,
              "inference_started_at_unix": time.time()}
    phase = "preprocess"
    try:
        processed = process_frame(frame)
        if log_frames:
            record["processed_frame"] = processed
        phase = "request"
        record.update(request_started_at_unix=time.time(),
                      request_started_monotonic=time.perf_counter())
        try:
            output = model_client.complete_frame(processed, system_message,
                                                 observation_index=observation_index)
        finally:
            # Stamp in the worker, before history parsing or coordinator waits.
            record.update(response_received_at_unix=time.time(),
                          response_received_monotonic=time.perf_counter())
            transport_timing = getattr(model_client, "last_request_timing", None)
            if isinstance(transport_timing, dict):
                record["transport_timing"] = copy.deepcopy(transport_timing)
                for key in ("request_started_at_unix", "response_received_at_unix",
                            "request_started_monotonic", "response_received_monotonic"):
                    value = transport_timing.get(key)
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        record[key] = value
        record["raw_output"] = output
        phase = "history"
        record["mode"] = getattr(model_client, "mode", None)
        context = getattr(model_client, "last_reasoning_context", None)
        if isinstance(context, dict):
            record["system_message"] = copy.deepcopy(system_message)
            record["reasoning_context"] = {key: value for key, value in context.items() if key != "history"}
            record["reasoning_history"] = [_history_result(pair, parse_output, log_frames=log_frames)
                                           for pair in context["history"]]
        phase = "parse"
        thought, action = parse_output(output)
    except Exception as exc:
        thought, action = "", empty_action_batch()
        record.update(error=str(exc), error_phase=phase, fallback="empty_action",
                      **error_details(exc, phase))
        # After a lost reply, the Mac may have committed a turn that never ran.
        # A fresh session must begin with a new screenshot.
        if (phase == "request" and getattr(model_client, "raw_frames", False)
                and record["retryable"] and (record.get("session_expired")
                or record.get("http_status") not in {409, 429})):
            record["reset_before_retry"] = True
    finished = time.perf_counter()
    record.update(inference_finished_monotonic=finished,
                  inference_finished_at_unix=time.time())
    latency_start = record.get("request_started_monotonic") or started
    latency_end = record.get("response_received_monotonic") or finished
    emitted = bool(thought)
    record.update(thought=thought, action_string=action,
                  inference_status="error" if "error" in record else "completed",
                  inference_latency_ms=(latency_end - latency_start) * 1000,
                  reasoning_emitted=emitted,
                  reasoning_received_at_unix=record["response_received_at_unix"] if emitted else None)
    return thought, action, record


def process_frame(frame, quality=95, *, frame_height=DEFAULT_FRAME_HEIGHT):
    if frame is None:
        raise ValueError("No frame was captured")
    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8:
        frame = np.asarray(np.clip(frame, 0, 255), dtype=np.uint8)
    resized = cv2.resize(frame, frame_dimensions(frame_height), interpolation=cv2.INTER_LINEAR)
    ok, encoded = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode captured frame")
    return encoded.tobytes()


def cancelled_record(model_client, observation_index, metadata, *, cancelled):
    """Log an interrupted request without borrowing timing from an older request."""
    record = dict(metadata)
    transport = getattr(model_client, "last_request_timing", None)
    if (not cancelled and isinstance(transport, dict)
            and transport.get("request_started_at_unix", float("-inf"))
            >= metadata["request_queued_at_unix"]):
        record.update(transport)
    record.update(observation_index=observation_index, action_status="cancelled",
                  inference_status="cancelled", processed_frame=None, raw_output=None,
                  thought="", action_string=[], reasoning_emitted=False,
                  reasoning_received_at_unix=None, inference_finished_at_unix=time.time(),
                  error="Stopped before an inference result was collected")
    return record


def _history_result(pair, parse_output, *, log_frames=True):
    """Reference local images while retaining the server's actual prior reply."""
    user, assistant = pair
    content = user["content"]
    user_text = "\n".join(part.get("text", "") for part in content if part.get("type") == "text")
    raw_output = assistant["content"]
    try:
        thought, action = parse_output(raw_output)
    except Exception:
        thought, action = "", raw_output
    record = {"observation_index": user.get("observation_index"),
              "user_text": user_text, "raw_output": raw_output,
              "thought": thought, "action_string": action}
    if log_frames and not isinstance(user.get("observation_index"), int):
        image = next((part["image_url"] for part in content if part.get("type") == "image_url"), None)
        if image is None:
            return record
        image = image["url"] if isinstance(image, dict) else image
        record["processed_frame"] = image.split(",", 1)[1] if image.startswith("data:") else image
    return record
