"""Single-session, native MLX inference for the Lumine2 Qwen3.5 checkpoint."""

from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
import json
import logging
from math import isfinite
from numbers import Integral, Real
from pathlib import Path
from time import perf_counter

import numpy as np

from sash import special_tokens as st
from sash.apple_history import AppleHistory
from sash.protocol.action_grammar import ALLOWED_KEYS, ActionDFA, compile_token_table, tokenizer_token_bytes
from sash.protocol.action_only import ActionOnlyViolation, validate_clean_history, validated_decoder_policy
from sash.protocol.action_validation import validate_action_reply
from sash.protocol.reasoning_history import check_thought_format


MAX_OUTPUT_TOKENS = 512


def _checkpoint_loading(path, requested):
    if requested in ("eager", "layerwise"):
        return requested
    if requested != "auto":
        raise ValueError("checkpoint_loading must be auto, layerwise, or eager")
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    quantized = (config.get("quantization") or config.get("quantization_config")
                 or (config.get("text_config") or {}).get("quantization_config")
                 or (path / "hf_quant_config.json").is_file())
    return "eager" if quantized else "layerwise"


def _report_loading(snapshot):
    # mlx-vlm materializes each language layer separately when an observer is supplied.
    if snapshot["stage"] == "evaluating_layers":
        logging.getLogger("uvicorn.error").info("Evaluated checkpoint layers %d/%d",
                                               snapshot["completed_layers"], snapshot["total_layers"])


class InputBudgetError(ValueError):
    """The current observation and requested output must fit in the model context."""


class HistoryModeConflict(ActionOnlyViolation):
    """An Instant request follows an Adaptive Thinking episode in this session."""


def sampling_settings(*, action_temperature=1.0, action_top_p=0.99,
                      reasoning_temperature=1.0, reasoning_top_p=0.95, seed=None):
    """Validate the two target distributions before loading the checkpoint."""
    settings = {}
    for name, value in (("action_temperature", action_temperature), ("action_top_p", action_top_p),
                        ("reasoning_temperature", reasoning_temperature), ("reasoning_top_p", reasoning_top_p)):
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
            raise ValueError(f"{name} must be a finite number")
        if name.endswith("_top_p") and not 0 < value <= 1:
            raise ValueError(f"{name} must be in (0, 1]")
        if value < 0:
            raise ValueError(f"{name} must be nonnegative")
        settings[name] = float(value)
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**32):
        raise ValueError("seed must be an integer between 0 and 4294967295")
    settings["seed"] = None if seed is None else int(seed)
    return settings


def _sample_token(mx, logits, legal, temperature, top_p, key):
    """Return a single token column, or -1 when the grammar has no finite candidate."""
    logits = logits.reshape(-1).astype(mx.float32)
    masked = mx.where(legal & mx.isfinite(logits), logits, -float("inf"))
    if temperature == 0:
        column = mx.argmax(masked)
    else:
        scores = masked - mx.max(masked)
        if temperature != 1:
            # Keep very small positive temperatures meaningful for tied maxima.
            limits = np.finfo(np.float32)
            scores = scores / min(max(temperature, float(limits.tiny)), float(limits.max))
        if top_p < 1:
            # MLX argsort is stable. Both heads use ascending token IDs, so ties
            # break by token ID as in the CUDA sparse nucleus kernel.
            order = mx.argsort(-scores)
            ordered = scores[order]
            before = mx.cumsum(mx.softmax(ordered), inclusive=False)
            keep = before < max(top_p, float(np.finfo(np.float32).tiny))
            rank = mx.random.categorical(mx.where(keep, ordered, -float("inf")), key=key)
            column = order[rank]
        else:
            column = mx.random.categorical(scores, key=key)
    return mx.where(mx.isfinite(masked[column]), column.astype(mx.int32), -1)


def _action_distribution(logits, legal, temperature, top_p):
    """Host copy of _sample_token's distribution: grammar mask, temperature, then nucleus."""
    masked = np.where(legal & np.isfinite(logits), logits.astype(np.float32), -np.inf)
    if not np.isfinite(masked).any():
        return None
    if temperature == 0:
        probs = np.zeros_like(masked)
        probs[int(np.argmax(masked))] = 1
        return probs
    scores = masked - masked.max()
    if temperature != 1:
        limits = np.finfo(np.float32)
        scores = scores / min(max(temperature, float(limits.tiny)), float(limits.max))
    weights = np.exp(scores)
    probs = weights / weights.sum()
    if top_p < 1:
        # Stable descending order breaks ties by ascending column, as the MLX path does.
        order = np.argsort(-scores, kind="stable")
        before = np.cumsum(probs[order]) - probs[order]
        keep = np.zeros_like(probs, dtype=bool)
        keep[order] = before < max(top_p, float(np.finfo(np.float32).tiny))
        probs = np.where(keep, probs, 0)
        probs /= probs.sum()
    return probs


def _verify_draft(rows, draft_columns, distribution, rng, bonus=True):
    """Speculative sampling with a deterministic draft.

    rows[i] is the target distribution after i accepted draft tokens. Each draft
    column is kept with its target probability; the first rejection resamples from
    the target with that column removed. The emitted sequence therefore has exactly
    the target distribution. Returns (accepted draft count, next column). Without
    a bonus position, a fully accepted draft returns column None.
    """
    for i, column in enumerate(draft_columns):
        probs = distribution(i)
        if probs is None:
            return i, -1
        if rng.random() < probs[column]:
            continue
        rest = probs.copy()
        rest[column] = 0
        total = rest.sum()
        if total <= 0:
            return i, -1
        return i, int(rng.choice(len(rest), p=rest / total))
    if not bonus:
        return len(draft_columns), None
    probs = distribution(len(draft_columns))
    if probs is None:
        return len(draft_columns), -1
    return len(draft_columns), int(rng.choice(len(probs), p=probs))


@dataclass(eq=False)
class _Observation:
    serial: int
    features: object
    grid: tuple[int, int, int]
    projected: object = None


@dataclass
class _Prefix:
    ids: list[int]
    observations: tuple[int, ...]
    cache: list
    next_position: int

    def matches(self, ids, observations):
        return (len(self.ids) < len(ids)
                and ids[:len(self.ids)] == self.ids
                and observations[:len(self.observations)] == self.observations)


@dataclass
class _FirstProposal:
    block: list[int]
    rows: np.ndarray
    terminal: list


@dataclass
class _StaticPrompt:
    features: object
    ids: list[int]
    chunk: int
    next_position: int
    cache: list
    replay: object
    # Once the forced marker has run on the cloned layout, cache includes it.
    marker: np.ndarray | None = None
    proposal: _FirstProposal | None = None
    # An independent branch ending before the second image. Kept only
    # while the prompt contains two copies of the same observation.
    retained: _Prefix | None = None


@dataclass
class _InitialImage:
    features: object
    prefix: _Prefix
    replay: object


@dataclass
class _Arrival:
    ids: list[int]
    offset: int
    positions: object
    following: int
    text: tuple[object, object]


@dataclass
class _Prepared:
    prefix: _Prefix
    grid: tuple[int, int, int]
    length: int
    elapsed_ms: float
    replay: object
    arrival: _Arrival | None = None


def _image_positions(token_ids, observations, config):
    """Return None for malformed or unsupported layouts, so Qwen can validate them."""
    merge = config.vision_config.spatial_merge_size
    tokens = np.asarray(token_ids, dtype=np.int32)
    starts = np.flatnonzero(tokens == config.vision_start_token_id) + 1
    if len(starts) != len(observations):
        return None
    image = tokens == config.image_token_id
    n = len(tokens)
    result = np.empty((3, n), dtype=np.int32)
    cursor = position = image_count = 0
    for start, observation in zip(starts.tolist(), observations, strict=True):
        t, h, w = observation.grid
        h, w = h // merge, w // merge
        count = t * h * w
        if min(t, h, w) <= 0 or start < cursor or start + count > n or not image[start:start + count].all():
            return None
        result[:, cursor:start] = position + np.arange(start - cursor, dtype=np.int32)
        position += start - cursor
        result[:, start:start + count] = position + np.indices((t, h, w), dtype=np.int32).reshape(3, -1)
        position += max(t, h, w)
        cursor = start + count
        image_count += count
    if image_count != image.sum():
        return None
    result[:, cursor:] = position + np.arange(n - cursor, dtype=np.int32)
    return result[:, None, :], position + n - cursor


def _branch_entry(entry, pending, *, capacity=0):
    from mlx_vlm.apc_adapters import clone_cache_entry
    from mlx_vlm.models.cache import ArraysCache, KVCache

    if capacity and type(entry) is KVCache and 0 < entry.offset < capacity:
        # A staged branch needs an independent buffer with a zero tail.
        # Pad the live prefix directly. Cloning it before growing the
        # allocation would copy the entire system prompt twice.
        import mlx.core as mx

        branch = KVCache()
        step = branch.step
        length = ((capacity + step - 1) // step) * step
        widths = [(0, 0), (0, 0), (0, length - entry.offset), (0, 0)]
        branch.keys, branch.values = (mx.pad(x, widths) for x in entry.state)
        branch.offset = entry.offset
        return branch

    if (type(entry) is ArraysCache and not getattr(entry, "is_speculating", True)
            and entry.left_padding is None and entry.lengths is None):
        # On a single unpadded row, both GDN updates replace their slots.
        # Share their input tensors but not their mutable list of slots.
        return ArraysCache.from_state(list(entry.state), entry.meta_state)
    return clone_cache_entry(entry, min_capacity_tokens=capacity, eval_targets=pending)


def _branch_cache(mx, cache):
    pending = []
    branch = [_branch_entry(entry, pending) for entry in cache]
    mx.eval(pending)
    return branch


def _snapshot_copy(mx, cache):
    """Let the live branch continue if the optional copy cannot be saved."""
    try:
        return _branch_cache(mx, cache)
    except (MemoryError, RuntimeError, ValueError):
        logging.getLogger(__name__).warning("Skipped optional prefill snapshot.")
        return None


def _completion_costs(grammar):
    """Minimum tokens to finish after each candidate edge in the sparse grammar."""
    edges = grammar.transitions
    # The final element also serves as the lookup for the INVALID (-1) edge.
    unreachable = np.iinfo(np.int32).max // 2
    distance = np.full(len(edges) + 1, unreachable, dtype=np.int32)
    distance[np.flatnonzero(grammar.complete_states)] = 0
    while True:
        shortest = np.minimum(distance[:-1], 1 + distance[edges].min(axis=1))
        if np.array_equal(shortest, distance[:-1]):
            break
        distance[:-1] = shortest
    action_state = grammar.next_state(grammar.initial_state, st.ACTION_START_ID)
    if distance[action_state] == unreachable:
        raise ValueError("Tokenizer cannot express a complete Lumine action")
    return distance[edges], int(distance[action_state]) + 1


class AppleBackend:
    """One caller at a time. All model and image processing stays on this host."""

    def __init__(self, model_path, history_frames=2, *, reasoning_history_rounds=0,
                 force_thinking_steps=0, max_len=8192, history_trim=1,
                 action_temperature=1.0, action_top_p=0.99,
                 reasoning_temperature=1.0, reasoning_top_p=0.95, seed=None, checkpoint_loading="auto",
                 draft_tokens=16, prefill_chunk=256, episode_trim=1, cache_limit_bytes=None):
        sampling = sampling_settings(action_temperature=action_temperature, action_top_p=action_top_p,
                                     reasoning_temperature=reasoning_temperature, reasoning_top_p=reasoning_top_p,
                                     seed=seed)
        if cache_limit_bytes is not None:
            import mlx.core as mx
            mx.set_cache_limit(cache_limit_bytes)
        from mlx_vlm import load

        path = Path(model_path).expanduser()
        if not path.is_dir():
            raise ValueError(f"Expected a local Lumine2 checkpoint directory at {path}")
        loading = _checkpoint_loading(path, checkpoint_loading)
        model, processor = load(str(path.resolve()), strict=True, local_files_only=True, trust_remote_code=False,
                                progress_callback=_report_loading if loading == "layerwise" else None)
        self._setup(model, processor, history_frames, reasoning_history_rounds,
                    force_thinking_steps, max_len, history_trim, sampling=sampling, draft_tokens=draft_tokens,
                    prefill_chunk=prefill_chunk, episode_trim=episode_trim)
        self.runtime_info["checkpoint_loading"] = loading
        from sash.apple_vision import enable
        enable(self)
        if getattr(self, "_fast_vision", None) and all(
                layer.is_linear or getattr(layer.self_attn.rotary_emb, "fused_apply", False)
                for layer in self.lm.model.layers):
            from sash import apple_draft, apple_replay
            self._replay = apple_replay
            self._slide_layout = (apple_replay.two_frame_layout(self.lm.model)
                                  if history_frames == 2 and prefill_chunk == 1024 else None)
            self._joint_weights_supported = (
                self._slide_layout is not None and apple_draft.supported()
                and apple_replay.joint_weights_supported(self.lm.model))
            self.runtime_info["m5_fast_path"] = "packed-vision-recurrent-replay"
            if self._slide_layout == "bf16" and self._joint_weights_supported:
                from sash.apple_compact import initialize
                from sash.apple_gdn import initialize_prefill

                self._compact_decode = initialize(self.lm.model)
                self.runtime_info["compact_decode"] = self._compact_decode
                self.runtime_info["packed_prefill"] = initialize_prefill(self.lm.model)

    def _setup(self, model, processor, history_frames, reasoning_history_rounds,
               force_thinking_steps, max_len, history_trim=1, *, sampling=None, draft_tokens=0,
               prefill_chunk=256, episode_trim=1):
        import mlx.core as mx

        if model.config.model_type != "qwen3_5":
            raise ValueError("Expected a Lumine2 Qwen3.5 vision-language checkpoint")
        if not 1 <= max_len <= model.config.text_config.max_position_embeddings:
            raise ValueError("max_len must be within the model's context window")
        if force_thinking_steps < 0:
            raise ValueError("force_thinking_steps must be nonnegative")
        self.mx = mx
        self.model = model
        self.lm = model.language_model
        self.processor = processor
        self.tokenizer = processor.tokenizer
        st.validate(self.tokenizer)
        pieces, reserved, markers, digest = tokenizer_token_bytes(self.tokenizer)
        self._action_sep = markers[st.ACTION_SEP]
        self.grammar = compile_token_table(ActionDFA(ALLOWED_KEYS), pieces, reserved, markers,
                                           model.config.text_config.vocab_size, digest)
        self.history = AppleHistory(history_frames, reasoning_history_rounds, history_trim=history_trim,
                                    episode_trim=episode_trim)
        self.force_thinking_steps = force_thinking_steps
        self.max_len = max_len
        self.sampling = sampling_settings() if sampling is None else sampling
        self._serial = 0
        if type(draft_tokens) is not int or draft_tokens < 0:
            raise ValueError("draft_tokens must be a nonnegative integer")
        self.draft_tokens = draft_tokens
        if type(prefill_chunk) is not int or prefill_chunk < 1:
            raise ValueError("prefill_chunk must be a positive integer")
        self.prefill_chunk = prefill_chunk
        self._recent_replies = deque(maxlen=4)
        self._column = {int(token): column for column, token in enumerate(self.grammar.token_ids)}

        # The action vocabulary is sparse. Project the last hidden state only
        # onto rows that have a legal action transition, including the markers.
        # Preserve packed quantization scales and biases alongside their rows.
        self._columns = mx.array(self.grammar.token_ids)
        costs, self._action_budget = _completion_costs(self.grammar)
        self._costs = mx.array(costs)
        self._costs_host = costs
        self._ordinary = mx.array(self.grammar.ordinary_token_mask)
        # At the final available thought-body position, require a standalone
        # nonblank UTF-8 token. Partial bytes and spaces can still occur earlier.
        nonblank = self.grammar.ordinary_token_mask.copy()
        for token in np.flatnonzero(nonblank):
            nonblank[token] = bool(pieces[token].decode("utf-8", errors="ignore").replace("\ufffd", "").strip())
        self._nonblank = mx.array(nonblank)
        self._thought_mask = mx.array(self.grammar.allowed_token_mask(self.grammar.thought_state))
        head = self.lm.lm_head
        self.runtime_info = {
            "framework": "MLX", "device": str(mx.default_device()),
            "output_weight_dtype": str(head.weight.dtype).removeprefix("mlx.core."),
        }
        if hasattr(head, "bits"):
            self.runtime_info["output_weight_bits"] = head.bits
        self._head_rows = {key: weight[self._columns] for key, weight in head.items()
                           if key in {"weight", "scales", "biases", "bias"}}
        mx.eval(self._head_rows, self._costs, self._thought_mask, self._nonblank)
        self.reset()

    def reset(self):
        seed = self.sampling["seed"]
        self._sampling_key = None if seed is None else self.mx.random.key(seed)
        self.history.reset()
        self.last_reasoning_context = None
        self.last_metrics = {}
        self._panel_schedule = None
        self._recent_replies.clear()
        self.last_draft_stats = None
        self._rng = np.random.default_rng(seed)
        self._prepared = None
        self._last_rgb = self._last_image = self._static = self._initial_image = None
        self._system_prefix = None
        self._episode_prefix = None
        self._turn_prefix = None

    def _cache_system(self, system_ids, ids, positions):
        length = len(system_ids)
        cache = self.lm.make_cache()
        self._prefill(ids, None, positions, cache, 0, length, need_hidden=False)
        self._system_prefix = _Prefix(system_ids, (), cache, length)

    def prime_system(self, system):
        """Evaluate only the causal prefix of a newly leased, empty session."""
        if system is None or self._system_prefix is not None:
            return
        # A single placeholder lets the normal chat template and rotary layout
        # identify the exact text prefix. No image features enter this prefill.
        merge = self.model.config.vision_config.spatial_merge_size
        placeholder = _Observation(0, np.empty((1, 0)), (1, merge, merge))
        try:
            tokens, starts, observations = self._prompt(system, [], placeholder)
        except ValueError:
            return  # Leave malformed prompts to the normal frame validation.
        length = starts[0]
        # Bound optional reset work and skip prompts that cannot fit any image.
        if not 0 < length <= 4096 or len(tokens) + self._action_budget > self.max_len:
            return
        layout = _image_positions(tokens, observations, self.lm.config)
        if layout is None:
            return
        ids = self.mx.array([tokens], dtype=self.mx.int32)
        self._cache_system(tokens[:length], ids, self.mx.array(layout[0]))

    def _observe(self, frame, max_tokens):
        mx = self.mx
        # Compare exact RGB bytes, never a perceptual hash. Give each
        # observation a new serial so a slide cannot look like an append.
        from PIL import Image

        rgb = (frame.size, frame.tobytes()) if isinstance(frame, Image.Image) and frame.mode == "RGB" else None
        if rgb is not None and rgb == self._last_rgb:
            previous = self._last_image
            if previous.features.shape[0] + max_tokens > self.max_len:
                raise InputBudgetError("Current image and output budget exceed the MLX context limit")
            self._serial += 1
            # Refresh the serial and retain only the latest image projections.
            # They are checked against the feature and weight objects on use.
            self._last_image = _Observation(self._serial, previous.features, previous.grid,
                                            previous.projected)
            return self._last_image
        tower = self.model.vision_tower
        resize_rgb = getattr(self, "_resize_rgb720", None)
        if (resize_rgb is not None and rgb is not None and rgb[0] == (1280, 720)
                and tuple(self._patch_pixels.processor._resolved_size(720, 1280, factor=32)) == (704, 1280)):
            prepared = resize_rgb(rgb[1])
        else:
            prepared = self._patch_pixels(frame) if getattr(self, "_patch_pixels", None) else None
        if prepared is None:
            pixels = self.processor.image_processor(images=[frame], return_tensors="np")
            thw = tuple(int(v) for v in pixels["image_grid_thw"][0])
            values = mx.array(pixels["pixel_values"]).astype(tower.patch_embed.proj.weight.dtype)
        else:
            values, thw = prepared
        grid = mx.array([thw], dtype=mx.int32)
        merge = self.model.config.vision_config.spatial_merge_size
        feature_count = thw[0] * thw[1] * thw[2] // merge ** 2
        if feature_count + max_tokens > self.max_len:
            raise InputBudgetError("Current image and output budget exceed the MLX context limit")
        if getattr(self, "_fast_vision", None) is not None:
            features = self._fast_vision(values, grid, thw)
        else:
            features, _ = tower(values, grid)
        if features.shape[0] != feature_count:
            raise ValueError("Checkpoint image processor and vision tower grids disagree")
        mx.async_eval(features)
        self._serial += 1
        self._last_rgb = rgb
        self._last_image = _Observation(self._serial, features, thw)
        return self._last_image

    def _prompt(self, system, entries, current, *, staging=False):
        observations = [obs for obs, _ in entries] + [current]
        image_turn = {"role": "user", "content": [{"type": "image"}]}
        messages = [{"role": "system", "content": system}]
        for _, reply in entries:
            messages.extend([image_turn, {"role": "assistant", "content": reply}])
        messages.append(image_turn)
        rendered = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        rendered += "<|im_start|>assistant\n"
        ids, starts = [], []
        # Only the private preparation branch can use a tentative prefix.
        # The actual request always encodes the whole prompt. _can_resume
        # and _can_reuse_text check its IDs before using the prepared rows.
        if staging:
            prefix = self._system_prefix.ids
            marker = rendered.find(st.IMAGE_PAD)
            if (prefix and prefix[-1] == st.VISION_START_ID and marker >= 0
                    and rendered[:marker].endswith(st.VISION_START)
                    and rendered.count(st.IMAGE_PAD) == len(observations)):
                ids = prefix.copy()
                rendered = rendered[marker:]
        template_ids = self.tokenizer.encode(rendered, add_special_tokens=False)
        for token in template_ids:
            if token == st.IMAGE_PAD_ID:
                if len(starts) == len(observations):
                    raise ValueError("Prompt contains an unexpected image placeholder")
                count = observations[len(starts)].features.shape[0]
                starts.append(len(ids))
                ids.extend([token] * count)
            else:
                ids.append(token)
        if len(starts) != len(observations):
            raise ValueError("Prompt and observation counts differ")
        return ids, starts, observations

    def _prefill(self, ids, embeddings, positions, cache, start, stop, *, need_hidden=True, image=None):
        """Bound transient language activations on a cold or sliding prefix."""
        schedule = nullcontext()
        if (image is not None and not need_hidden and start == 0 and self.prefill_chunk == 1024
                and getattr(self, "_slide_layout", None) == "bf16"):
            from sash.apple_dense import PanelSchedule

            if self._panel_schedule is None:
                self._panel_schedule = PanelSchedule()
            schedule = self._panel_schedule.measure(stop)
        with schedule:
            return self._prefill_chunks(ids, embeddings, positions, cache, start, stop, need_hidden, image)

    def _prefill_chunks(self, ids, embeddings, positions, cache, start, stop, need_hidden, image):
        # Keep the original reduction shapes for the narrow projections
        # that change arithmetic on a merged two-image slide. The 8-bit
        # GDN gates and the dense BF16 K/V projections differ here.
        layout = getattr(self, "_slide_layout", None)
        merge = (layout is not None and self.prefill_chunk == 1024
                 and start == 0 and 1776 <= stop <= 1900 and not need_hidden
                 and embeddings is not None and embeddings.shape == (1, stop, 4096)
                 and embeddings.dtype == self.mx.bfloat16
                 and positions.shape == (3, 1, stop) and positions.dtype == self.mx.int32
                 and self.mx.default_device() == self.mx.gpu
                 and self._replay._supported(self.lm.model, cache))
        # For a fresh text prefix, share the large projections across both
        # chunks. Narrow reductions and attention retain the original split.
        if (layout in ("bf16", "affine8") and self.prefill_chunk == 1024
                and start == 0 and 1280 <= stop < 1536 and not need_hidden
                and embeddings is None and image is None
                and ids.ndim == 2 and ids.shape[0] == 1 and ids.shape[1] >= stop
                and ids.dtype == self.mx.int32
                and positions.ndim == 3 and positions.shape[:2] == (3, 1)
                and positions.shape[2] >= stop and positions.dtype == self.mx.int32
                and self.mx.default_device() == self.mx.gpu
                and self._replay._supported(self.lm.model, cache)
                and all(entry.empty() for entry in cache)):
            text = self.lm.model.embed_tokens(ids[:, :stop])
            if text.shape == (1, stop, 4096) and text.dtype == self.mx.bfloat16:
                merge, embeddings = True, text
        if (not need_hidden and image is not None and getattr(image, "planned", None) is not None
                and start == 0 and stop in (895, 896) and self.prefill_chunk == 1024 and layout == "bf16"
                and embeddings is not None and embeddings.shape == (1, stop, 4096)
                and self._replay.submit_history(self.lm.model, embeddings, positions, cache, image)):
            self.mx.eval([], [entry.state for entry in cache])
            return None
        step = stop if merge else self.prefill_chunk
        for left in range(start, stop, step):
            right = min(left + step, stop)
            chunk = ids[:, left:right]
            inputs = None if embeddings is None else embeddings[:, left:right]
            coords = self.mx.contiguous(positions[..., left:right])
            if getattr(self, "_replay", None) and right - left >= 128 and len(cache) == 32:
                hidden = self._replay.prefill(self.lm.model, chunk, inputs, coords, cache,
                                              merged_layout=layout if merge else None,
                                              image=image if left == 0 and right == stop else None)
            else:
                hidden = self.lm.model(chunk, inputs_embeds=inputs, position_ids=coords, cache=cache)
            # MLX builds a lazy graph. The cache contains all dependencies for
            # the next chunk or a forced marker. Don't execute the final
            # attention output and MLP just to throw their result away.
            if need_hidden and right == stop:
                hidden = hidden[:, -1:, :]
            else:
                hidden = None
            # The next chunk uses the same stream. Keep the last fence for timing.
            queued = right < stop and getattr(self, "_replay", None)
            evaluate = self.mx.async_eval if queued else self.mx.eval
            evaluate([] if hidden is None else hidden, [entry.state for entry in cache])
        return hidden

    def _positions(self, ids, observations):
        layout = _image_positions(ids[0], observations, self.lm.config)
        if layout is not None:
            positions, following = layout
            return self.mx.array(positions), following
        grid = self.mx.array([obs.grid for obs in observations], dtype=self.mx.int32)
        positions, delta = self.lm.get_rope_index(ids, grid)
        return positions, ids.shape[1] + delta.item()

    def _resume(self, token_ids, serials, first_image, ids, observations):
        previous, self._turn_prefix = self._turn_prefix, None
        if previous is not None and previous.matches(token_ids, serials):
            # The cached prefix ends in assistant text, after complete image
            # grids. Qwen's next text or image block starts at the previous
            # maximum rotary coordinate plus one, independent of grid shape.
            start = len(previous.ids)
            positions, next_position = self._positions(ids[:, start:], observations[len(previous.observations):])
            return (previous.cache, start, start, positions + previous.next_position,
                    next_position + previous.next_position)
        episodes = self._episode_prefix
        if episodes is not None and episodes.matches(token_ids, serials):
            # A thought clears the action window but keeps earlier episodes. Resume
            # after the retained episodes instead of rebuilding them.
            start = len(episodes.ids)
            pending = []
            cache = [_branch_entry(entry, pending) for entry in episodes.cache]
            self.mx.eval(pending)
            positions, next_position = self._positions(ids[:, start:], observations[len(episodes.observations):])
            return (cache, start, start, positions + episodes.next_position,
                    next_position + episodes.next_position)
        # Recurrent GDN state cannot be truncated. After a slide, restore the
        # common text prefix and rebuild retained pairs from their vision features.
        system_ids = token_ids[:first_image]
        positions, next_position = self._positions(ids, observations)
        cached_tokens = first_image
        if self._system_prefix is None or self._system_prefix.ids != system_ids:
            previous = None
            cached_tokens = 0
            self._cache_system(system_ids, ids, positions)
        pending = []
        # On a slide the previous branch is dead. Its KV buffers still
        # start with the same system tokens. Rewind only the write cursor,
        # never the recurrent layers, which must restore their full state.
        from mlx_vlm.models.cache import KVCache

        cache = []
        reuse = previous is not None and previous.ids[:first_image] == system_ids
        for i, entry in enumerate(self._system_prefix.cache):
            if reuse and type(entry) is KVCache and type(previous.cache[i]) is KVCache:
                kv = previous.cache[i]
                kv.trim(kv.offset - first_image)
                cache.append(kv)
            else:
                cache.append(_branch_entry(entry, pending))
        # Reserve once on a long append-only run. Keep short windows and
        # slides small; allocating a long arena on every slide is expensive.
        if (self.history.history_frames >= 32 and len(observations) == 1
                and getattr(self, "_replay", None)
                and self.mx.device_info()["max_recommended_working_set_size"] >=
                max(32 << 30, self.mx.get_active_memory() + (16 << 30))):
            # Allow room for the image, chat delimiters and a typical
            # action. Longer replies can still grow the buffers normally.
            capacity = first_image + self.history.history_frames * (observations[0].features.shape[0] + 96)
            for entry in cache:
                if hasattr(entry, "prefix_cache_reserve") and hasattr(entry, "keys"):
                    pending.extend(entry.prefix_cache_reserve(min(self.max_len, 131072, capacity)))
        if pending:
            self.mx.eval(pending)
        return cache, first_image, cached_tokens, positions[..., first_image:], next_position

    def _compact_logits(self, hidden):
        rows = self._head_rows
        if "scales" in rows:
            head = self.lm.lm_head
            logits = self.mx.quantized_matmul(hidden, rows["weight"], rows["scales"],
                                              rows.get("biases"), transpose=True,
                                              group_size=head.group_size, bits=head.bits, mode=head.mode)
        else:
            logits = hidden @ rows["weight"].T
        return logits + rows["bias"] if "bias" in rows else logits

    def _sample(self, logits, legal, phase):
        temperature = self.sampling[phase + "_temperature"]
        key = None
        if temperature and self._sampling_key is not None:
            self._sampling_key, key = self.mx.random.split(self._sampling_key)
        column = _sample_token(self.mx, logits, legal, temperature, self.sampling[phase + "_top_p"], key).item()
        if column < 0:
            raise ValueError(f"MLX {phase} sampling has no finite legal token")
        return column

    def _decode(self, hidden, cache, next_position, budget, action_only, force_thought, static=None):
        mx, grammar = self.mx, self.grammar
        tokens = []
        state = grammar.initial_state
        has_thought_text = False
        for index in range(budget):
            if index == 0 and (action_only or force_thought or budget < self._action_budget + 3):
                token = st.THOUGHT_START_ID if force_thought and not action_only else st.ACTION_START_ID
            elif state == grammar.thought_state:
                if has_thought_text and budget - index <= self._action_budget + 1:
                    token = st.THOUGHT_END_ID
                else:
                    logits = self.lm.lm_head(hidden)
                    mask = self._thought_mask if has_thought_text else self._ordinary
                    if not has_thought_text and budget - index == self._action_budget + 2:
                        mask = self._nonblank
                    token = self._sample(logits, mask, "reasoning")
                    if not has_thought_text:
                        content = self.tokenizer.decode(tokens[1:] + [token], skip_special_tokens=False)
                        # A replacement glyph can be a pending byte of a UTF-8
                        # character, including whitespace when the token completes.
                        has_thought_text = bool(content.replace("\ufffd", "").strip())
            elif self.draft_tokens and st.ACTION_START_ID in tokens:
                # The action body cannot contain a thought, so it can be verified in blocks.
                return self._decode_action(hidden, cache, next_position, budget, tokens, state, static,
                                           action_only=action_only)
            else:
                logits = self._compact_logits(hidden)
                # Apply the remaining output budget before the nucleus cutoff.
                legal = self._costs[state] <= budget - index - 1
                column = self._sample(logits, legal, "action")
                token = int(grammar.token_ids[column])
            state = grammar.next_state(state, token)
            if state < 0:
                raise ValueError("MLX produced an invalid action grammar transition")
            tokens.append(token)
            if token == st.ACTION_END_ID:
                return tokens
            if index == 0 and static is not None and static.marker is not None:
                continue
            if index == 0 and action_only and static is None:
                block = self._predict_first_block(budget)
                if block is not None and self._replay._supported(self.lm.model, cache):
                    return self._decode_action(None, cache, next_position, budget, tokens, state,
                                               predict=block)
            position = mx.full((3, 1, 1), next_position + index, dtype=mx.int32)
            ids = mx.array([[token]])
            if (action_only and getattr(self, "_compact_decode", False)
                    and self._replay._supported(self.lm.model, cache)):
                hidden, _ = self._replay.compact_forward(self.lm.model, ids, position, cache)
            else:
                hidden = self.lm.model(ids, position_ids=position, cache=cache)
            # A forced marker may not consume the preceding logits. Evaluate
            # the recurrent and attention cache on each step in either mode.
            mx.eval(hidden, [entry.state for entry in cache])
        raise ValueError("MLX output budget ended before a complete action")

    def _episode_boundary(self, token_ids, starts):
        """Token index where the turn after the last retained episode begins, or 0."""
        episodes = len(self.history._episodes)
        if not episodes or episodes >= len(starts):
            return 0
        known = self._episode_prefix
        index = starts[episodes]
        while index > 0 and token_ids[index - 1] != st.IM_END_ID:
            index -= 1
        # Resume in text right after the end marker of the last episode's reply.
        boundary = index
        if boundary <= starts[episodes - 1] or (known is not None and known.ids == token_ids[:boundary]):
            return 0
        return boundary

    def _draft(self, tokens, state, remaining):
        """Copy the continuation of the latest earlier match of the reply's suffix.

        Actions repeat their key chunks and often their predecessor, so the
        current reply and the last few replies serve as the draft source.
        """
        limit = min(self.draft_tokens, remaining - 1)
        if limit <= 0:
            return []
        grammar = self.grammar
        sources = [tokens[:-1], *reversed(self._recent_replies)]
        for width in (3, 2, 1):
            if len(tokens) < width:
                continue
            key = tokens[-width:]
            for source in sources:
                for start in range(len(source) - width, -1, -1):
                    if source[start:start + width] != key:
                        continue
                    draft, walk = [], state
                    for token in source[start + width:start + width + limit]:
                        column = self._column.get(token)
                        nxt = grammar.next_state(walk, token)
                        if column is None or nxt < 0 or self._costs_host[walk][column] > remaining - len(draft) - 1:
                            break
                        draft.append(token)
                        walk = nxt
                        if token == st.ACTION_END_ID:
                            break
                    if draft:
                        return draft
        return []

    def _predict_followup(self, tokens, state, remaining, block):
        """Predict a retained prefix and next draft if the last key slot repeats."""
        sep = self._action_sep
        starts = [i for i, token in enumerate(tokens) if token == sep]
        if not 2 <= len(starts) <= 6:
            return None
        previous, current = starts[-2:]
        slot, partial = tokens[previous + 1:current], tokens[current + 1:]
        if slot[:len(partial)] != partial:
            return None
        expected = slot[len(partial):] + ([sep] + slot) * (6 - len(starts))
        if len(expected) >= remaining:  # Reserve the end marker.
            return None

        accepted = 0
        for token, wanted in zip(block[1:], expected):
            if token != wanted:
                break
            state = self.grammar.next_state(state, token)
            accepted += 1
        if accepted == len(expected):
            return None
        pending = expected[accepted]
        keep = accepted + 1
        left = remaining - keep
        column = self._column.get(pending)
        after = self.grammar.next_state(state, pending)
        if column is None or after < 0 or self._costs_host[state][column] > left:
            return None
        draft = self._draft(tokens + expected[:keep], after, left)
        # Only 2+2, 2+3 and 3+2 share the short projection layout.
        if not draft or len(block) + 1 + len(draft) > 5:
            return None
        return keep, (pending, *draft)

    def _predict_first_block(self, budget):
        """Predict a likely first block. Sampling and the actual draft remain authoritative."""
        if (getattr(self, "_slide_layout", None) not in ("bf16", "affine8")
                or not getattr(self, "_joint_weights_supported", False)
                or not getattr(self, "_replay", None)
                or self.history.history_frames != 2 or self.prefill_chunk != 1024
                or self.sampling["action_temperature"] > 1 or self.sampling["action_top_p"] > 0.99
                or not self._recent_replies):
            return None
        last = self._recent_replies[-1]
        if (not 10 <= len(last) < budget
                or last[0] != st.ACTION_START_ID or last[-1] != st.ACTION_END_ID):
            return None
        # If the sampled first token repeats, _draft first matches [start, token]
        # in this validated reply. The entire reply fits with a spare bonus token.
        # Keep exactly the draft limit, never clip to a shorter kernel width.
        length = min(len(last) - 1, self.draft_tokens + 1)
        # A miss is expensive on a long affine block. Only predict when
        # the previous two sampled first tokens agreed.
        if (self._slide_layout == "affine8" and length >= 16
                and (len(self._recent_replies) < 2 or last[1:2] != self._recent_replies[-2][1:2])):
            return None
        if 9 <= length <= 17:
            return last[1:1 + length]
        return None

    def _score_block(self, block, first, cache, replay):
        from mlx_vlm.speculative.cache_state import start_speculative_cache

        mx = self.mx
        positions = mx.broadcast_to(mx.arange(first, first + len(block), dtype=mx.int32)[None, None, :],
                                    (3, 1, len(block)))
        positions = mx.contiguous(positions)
        ids = mx.array([block], dtype=mx.int32)
        if (getattr(self, "_compact_decode", False) and (len(block) <= 14 or len(block) in (16, 17))
                and (replay or len(block) == 1) and self._replay._supported(self.lm.model, cache)):
            hidden, transaction = self._replay.compact_forward(self.lm.model, ids, positions, cache)
        elif replay:
            affine = (getattr(self, "_joint_weights_supported", False)
                      and self._slide_layout == "affine8" and len(block) == 17)
            hidden, transaction = replay.verify(self.lm.model, ids, positions, cache, affine=affine)
        else:
            transaction = start_speculative_cache(cache, len(block)) if len(block) > 1 else None
            hidden = self.lm.model(ids, position_ids=positions, cache=cache)
        return self._finish_block(hidden, cache, transaction)

    def _finish_block(self, hidden, cache, transaction):
        mx = self.mx
        logits = self._compact_logits(hidden)[0].astype(mx.float32)
        mx.eval(logits, [entry.state for entry in cache])
        return np.array(logits), transaction

    def _decode_action(self, hidden, cache, next_position, budget, tokens, state, static=None, *,
                       predict=None, action_only=True):
        """Sample the action body, verifying copied draft blocks in one forward pass each."""
        from mlx_vlm.speculative.cache_state import rollback_speculative_cache

        mx, grammar = self.mx, self.grammar
        temperature, top_p = self.sampling["action_temperature"], self.sampling["action_top_p"]
        costs = self._costs_host

        def distribution(rows, walk_states, base_index):
            def at(i):
                legal = costs[walk_states[i]] <= budget - (base_index + i) - 1
                return _action_distribution(rows[i], legal, temperature, top_p)
            return at

        predicted = None
        if predict is not None:
            from sash.apple_joint import verify_after_marker

            hidden, predicted = verify_after_marker(
                self.lm.model, tokens[0], predict, next_position, cache,
                compact=getattr(self, "_compact_decode", False))

        rows = static.marker if static is not None else None
        if rows is None:
            rows = np.array(self._compact_logits(hidden).reshape(1, -1).astype(mx.float32))
            if static is not None:
                static.cache = _branch_cache(mx, cache)
                static.marker = rows
        _, column = _verify_draft(rows, [], distribution(rows, [state], len(tokens)), self._rng)
        followup = (action_only and static is None and tokens == [st.ACTION_START_ID]
                    and getattr(self, "_compact_decode", False) and self._slide_layout == "bf16"
                    and getattr(self, "_action_sep", None) is not None
                    and temperature <= 1 and top_p <= 0.99)
        child = None
        drafted = accepted_total = blocks = 0
        while True:
            if column < 0:
                raise ValueError("MLX action sampling has no finite legal token")
            pending = int(grammar.token_ids[column])
            state = grammar.next_state(state, pending)
            if state < 0:
                raise ValueError("MLX produced an invalid action grammar transition")
            tokens.append(pending)
            if pending == st.ACTION_END_ID:
                self.last_draft_stats = {"draft_tokens": drafted, "accepted_draft_tokens": accepted_total,
                                         "verify_passes": blocks}
                return tokens
            draft = self._draft(tokens, state, budget - len(tokens))
            block = [pending, *draft]
            first = next_position + len(tokens) - 1
            replay = getattr(self, "_replay", None) if draft else None
            proposal = static.proposal if static is not None and not blocks and replay else None
            hit = proposal is not None and proposal.block == block
            if hit:
                rows, transaction = proposal.rows, None
            elif predicted is not None and replay and predicted.block == block:
                # The marker was sampled normally. Transfer only an exact first-block match.
                cache[:] = predicted.cache
                rows, transaction = self._finish_block(predicted.hidden, cache, predicted.record)
                predicted = None
            elif child is not None and child.matches(first, block):
                # Both the actual rollback length and the entire fresh draft agree.
                cache[:] = child.cache
                rows, transaction = self._finish_block(child.hidden, cache, child.record)
                child = None
            else:
                # Release a missed private branch before scoring its replacement.
                predicted = child = None
                paired = None
                if followup and replay and len(block) in (2, 3):
                    prediction = self._predict_followup(tokens, state, budget - len(tokens), block)
                    if prediction is not None:
                        from sash.apple_followup import pair

                        paired = pair(self, block, first, cache, prediction)
                if paired is None:
                    rows, transaction = self._score_block(block, first, cache, replay)
                else:
                    hidden, transaction, child = paired
                    del paired
                    rows, transaction = self._finish_block(hidden, cache, transaction)
            walk_states = [state]
            for token in draft:
                walk_states.append(grammar.next_state(walk_states[-1], token))
            ends = bool(draft) and draft[-1] == st.ACTION_END_ID
            accepted, column = _verify_draft(
                rows, [self._column[token] for token in draft],
                distribution(rows, walk_states, len(tokens)), self._rng, bonus=not ends)
            finished = ends and accepted == len(draft)
            if hit:
                # Only an identical, fully accepted first proposal owns the same
                # terminal state. On rejection reconstruct state without resampling.
                if finished:
                    cache[:] = proposal.terminal
                else:
                    _, transaction = self._score_block(block, first, cache, replay)
            if transaction is not None:
                # The end marker is never part of the cached prefix; the next prompt supplies it.
                if replay:
                    replay.rollback(cache, transaction, 1 + accepted - finished)
                    if finished:
                        mx.eval([entry.state for entry in cache])
                else:
                    rollback_speculative_cache(cache, transaction, accepted - finished, len(block))
                    mx.eval([entry.state for entry in cache])
            if static is not None and not blocks:
                # Transfer this terminal branch on the next exact hit. A miss
                # discards the snapshot before _resume can rewind its K/V.
                static.proposal = _FirstProposal(block, rows, cache) if finished and replay else None
            tokens.extend(draft[:accepted])
            state = walk_states[accepted]
            drafted += len(draft)
            accepted_total += accepted
            blocks += 1
            if finished:
                self.last_draft_stats = {"draft_tokens": drafted, "accepted_draft_tokens": accepted_total,
                                         "verify_passes": blocks}
                return tokens

    def prepare_next_frame(self, system, *, stable=False):
        """Stage known rows of the next two-image slide on a private cache.

        The next image need not be available. Only use the previous image
        and the following assistant text. Check the hypothesis on arrival.
        Neither a fresh session nor the first append needs a rebuild.
        """
        self._prepared = None
        mx = self.mx
        if (not getattr(self, "_slide_layout", None) or self.prefill_chunk != 1024
                or self.history.history_frames != 2 or self.history._episodes
                or self._turn_prefix is None or len(self._turn_prefix.observations) != 2
                or self._system_prefix is None or self.history._system != system):
            return
        started = perf_counter()
        entries = self.history.entries(system)
        if len(entries) != 1:
            return
        retained = entries[0][0]
        if retained.grid != (1, 44, 80) or retained.features.shape != (880, 4096):
            return
        # Use a placeholder to render the complete template, not as input.
        # The language model never sees an estimated or duplicated frame.
        token_ids, starts, observations = self._prompt(
            system, entries, retained, staging=self._slide_layout == "bf16" and not stable)
        # A repeated image can produce a different action. Skip staging
        # only if the full prompt is still eligible for snapshot reuse.
        snapshot = self._static
        if (snapshot is not None and snapshot.features is retained.features
                and snapshot.ids == token_ids and snapshot.chunk == self.prefill_chunk
                and snapshot.replay is self._replay):
            return
        first = starts[0]
        if stable:
            # On a repeated image, end the local split after the 880 image
            # tokens and six template tokens. A different action can then
            # reuse this prefix. Check all token IDs again before reuse.
            end = first + 886
        else:
            # Leave at most 896 rows for arrival. A few extra rows would
            # cost another 64-row tile in most wide projections.
            end = max(first + 896, len(token_ids) - 896)
        if (end >= starts[1] or not 1776 <= len(token_ids) - first <= 1900
                or token_ids[:first] != self._system_prefix.ids):
            return
        layout = _image_positions(token_ids, observations, self.lm.config)
        if layout is None:
            return
        pending = []
        # Reserve the whole prompt and the server's output budget on this
        # private branch. Only the logical prefix is visible to attention.
        capacity = min(self.max_len, len(token_ids) + MAX_OUTPUT_TOKENS)
        cache = [_branch_entry(entry, pending, capacity=capacity) for entry in self._system_prefix.cache]
        if not self._replay._supported(self.lm.model, cache):
            return
        ids = mx.array([token_ids[first:end]], dtype=mx.int32)
        tail = self.lm.model.embed_tokens(ids[:, 880:])
        embeddings = mx.concatenate([retained.features[None], tail], axis=1)
        positions = mx.array(layout[0][..., first:end])
        image = (self._replay.ImageRows(retained) if self._slide_layout in ("bf16", "affine8")
                 and retained.projected is not None and hasattr(self._replay, "ImageRows") else None)
        arrival = None
        if (not stable and self._slide_layout == "bf16" and len(token_ids) - end in (895, 896)
                and end < starts[1] and starts[1] + 880 < len(token_ids)):
            # Reuse only known text and the exact coordinates. The incoming image
            # is supplied by the caller after all suffix IDs have been checked.
            embed = self.lm.model.embed_tokens
            text = (embed(mx.array([token_ids[end:starts[1]]], dtype=mx.int32)),
                    embed(mx.array([token_ids[starts[1] + 880:]], dtype=mx.int32)))
            arrival = _Arrival(token_ids[end:], starts[1] - end, mx.array(layout[0][..., end:]), layout[1], text)
            mx.async_eval(*arrival.text)
        self._prefill(ids, embeddings, positions, cache, 0, end - first, need_hidden=False, image=image)
        if arrival is not None:
            mx.eval(*arrival.text)
        following = int(layout[0][0, 0, end - 1]) + 1
        prefix = _Prefix(token_ids[:end], (retained.serial,), cache, following)
        self._prepared = _Prepared(prefix, retained.grid, len(token_ids),
                                   (perf_counter() - started) * 1000, self._replay, arrival)

    def _remember_initial(self, image, ids, start, serials, cache, next_position, replay):
        # The first image has the same system context as the left image
        # of a future slide. Save it before the decoder mutates its cache.
        if (self.history.history_frames != 2 or self.history._episodes
                or not getattr(self, "_slide_layout", None) or replay is None
                or self.prefill_chunk != 1024 or image.grid != (1, 44, 80)
                or not 881 <= len(ids) - start <= 896):
            return
        saved = _snapshot_copy(self.mx, cache)
        if saved is not None:
            prefix = _Prefix(ids, serials, saved, next_position)
            self._initial_image = _InitialImage(image.features, prefix, replay)

    def _restore_initial(self, ids, starts, images, serials, action_only, static, handled, replay):
        # A warm append must see the actual autoregressive state. Only
        # substitute the initial prefill on a later rebuild of the window.
        initial = getattr(self, "_initial_image", None)
        self._initial_image = None
        if (initial is None or replay is not initial.replay or not action_only
                or self.history.history_frames != 2 or self.prefill_chunk != 1024
                or self.history._episodes or len(images) != 2
                or images[0].features is not initial.features
                or images[0].grid != images[1].grid or images[0].grid != (1, 44, 80)):
            return False
        saved = initial.prefix
        if ids[:len(saved.ids)] != saved.ids or not 881 <= len(saved.ids) - starts[0] <= 896:
            return False
        if static:
            self._initial_image = initial
        previous = self._turn_prefix
        if (handled or self._prepared is not None or previous is None
                or len(previous.observations) != 2 or previous.matches(ids, serials)
                or not 1776 <= len(ids) - starts[0] <= 1900
                or not 880 <= len(ids) - len(saved.ids) <= 1024):
            return False
        # After motion the snapshot has no future use. Transfer ownership.
        cache = _snapshot_copy(self.mx, saved.cache) if static else saved.cache
        if cache is None:
            return False
        prefix = _Prefix(saved.ids, (serials[0],), cache, saved.next_position)
        self._prepared = _Prepared(prefix, images[0].grid, len(ids), 0.0, replay)
        return True

    def _can_resume(self, prepared, token_ids, serials, observations, action_only):
        return (prepared is not None and action_only and len(observations) == 2
                and self.prefill_chunk == 1024 and len(token_ids) == prepared.length
                and prepared.replay is getattr(self, "_replay", None)
                and observations[0].grid == observations[1].grid == prepared.grid
                and prepared.prefix.matches(token_ids, serials))

    def _can_reuse_text(self, prepared, arrival, token_ids, starts, observations):
        return (arrival is not None and len(starts) == 2 and not self.history._episodes
                and starts[1] == len(prepared.prefix.ids) + arrival.offset
                and observations[1].features.shape == (880, 4096)
                and token_ids[len(prepared.prefix.ids):] == arrival.ids)

    def _plan_arrival(self, token_ids, serials, starts, observations, action_only):
        """Build a lazy first projection while the vision encoder runs."""
        prepared = self._prepared
        if (prepared is None or prepared.arrival is None or self._static is not None
                or self.history.history_frames != 2 or self._slide_layout != "bf16"
                or not self._can_resume(prepared, token_ids, serials, observations, action_only)
                or not self._can_reuse_text(prepared, prepared.arrival, token_ids, starts, observations)
                or observations[0].features is observations[1].features
                or observations[0].features.shape != (880, 4096) or prepared.grid != (1, 44, 80)
                or not hasattr(self._replay, "plan_image") or self._panel_schedule is None
                or self._panel_schedule.wide or not self._replay._supported(self.lm.model, prepared.prefix.cache)):
            return None
        arrival = prepared.arrival
        before, after = arrival.text
        embeddings = self.mx.concatenate([before, observations[1].features[None], after], axis=1)
        image = self._replay.plan_image(self.lm.model, embeddings, observations[1], arrival.offset)
        if image is not None and hasattr(self._replay, "plan_history"):
            self._replay.plan_history(self.lm.model, embeddings, arrival.positions, prepared.prefix.cache, image)
        return None if image is None else (embeddings, image)

    def _prepare_turn(self, token_ids, serials, starts, ids, observations, action_only, *, retain=False, plan=None):
        mx = self.mx
        retained = None
        prepared, self._prepared = self._prepared, None
        if self._can_resume(prepared, token_ids, serials, observations, action_only):
            prefix = self._turn_prefix = prepared.prefix
            if retain:
                saved = _snapshot_copy(mx, prefix.cache)
                if saved is not None:
                    retained = _Prefix(prefix.ids, prefix.observations, saved, prefix.next_position)
        else:
            prepared = None
        arrival = None if prepared is None else prepared.arrival
        if self._can_reuse_text(prepared, arrival, token_ids, starts, observations):
            self._turn_prefix = None
            cache = prepared.prefix.cache
            cached_tokens = start = len(prepared.prefix.ids)
            positions, next_position = arrival.positions, arrival.following
            if plan is not None:
                embeddings, image = plan
                self._prefill(ids[:, start:], embeddings, positions, cache, 0, len(arrival.ids),
                              need_hidden=False, image=image)
                return cache, cached_tokens, next_position, None, start, prepared, retained
            before, after = arrival.text
            pieces = [before, observations[1].features[None], after]
        else:
            cache, start, cached_tokens, positions, next_position = self._resume(
                token_ids, serials, starts[0], ids, observations)
            # Slice before embedding so a cache hit consumes only the new suffix.
            pieces = []
            cursor = start
            for offset, obs in zip(starts, observations, strict=True):
                if offset < start:
                    continue
                if offset > cursor:
                    pieces.append(self.lm.model.embed_tokens(ids[:, cursor:offset]))
                pieces.append(obs.features[None, :, :])
                cursor = offset + obs.features.shape[0]
            pieces.append(self.lm.model.embed_tokens(ids[:, cursor:]))
        embeddings = mx.concatenate(pieces, axis=1)
        stop = len(token_ids) - start
        # Preserve the adaptive decoder's hidden-state contract even on a
        # scheduled thought. Only Instant always forces the action marker.
        need_hidden = not action_only
        boundary = self._episode_boundary(token_ids, starts) - start
        if 0 < boundary < stop:
            # Keep the state after the retained episodes for the turn after the next thought.
            from mlx_vlm.apc_adapters import clone_cache_entry

            self._prefill(ids[:, start:], embeddings, positions, cache, 0, boundary, need_hidden=False)
            pending = []
            snapshot = [clone_cache_entry(entry, min_capacity_tokens=0, eval_targets=pending) for entry in cache]
            mx.eval(pending)
            episodes = len(self.history._episodes)
            self._episode_prefix = _Prefix(token_ids[:start + boundary], serials[:episodes], snapshot,
                                           int(positions[0, 0, boundary - 1].item()) + 1)
            hidden = self._prefill(ids[:, start:], embeddings, positions, cache, boundary, stop,
                                   need_hidden=need_hidden)
        else:
            image = None
            if (action_only and getattr(self, "_slide_layout", None) in ("bf16", "affine8")
                    and hasattr(self._replay, "ImageRows")
                    and self.prefill_chunk == 1024 and self.history.history_frames == 2
                    and len(observations) == 2 and not self.history._episodes
                    and all(o.grid == (1, 44, 80) and o.features.shape == (880, 4096) for o in observations)
                    and 0 <= starts[1] - start <= stop - 880):
                left = observations[0] if start == starts[0] else None
                image = self._replay.ImageRows(left, observations[1], starts[1] - start)
            hidden = self._prefill(ids[:, start:], embeddings, positions, cache, 0, stop,
                                   need_hidden=need_hidden, image=image)
        return cache, cached_tokens, next_position, hidden, start, prepared, retained

    def generate(self, system, frame, max_tokens, *, action_only=True, force_thought=False,
                 observation_index=None):
        if type(max_tokens) is not int or not 1 <= max_tokens < self.max_len:
            raise InputBudgetError("max_tokens must be positive and smaller than max_len")
        entries = self.history.entries(system)
        force_thought = force_thought or self.history.should_force_thought(self.force_thinking_steps)
        minimum = self._action_budget + (3 if force_thought and not action_only else 0)
        if max_tokens < minimum:
            raise InputBudgetError(f"MLX requires at least {minimum} output tokens for this turn")
        if action_only:
            try:
                validate_clean_history({"role": "assistant", "content": reply} for _, reply in entries)
            except ActionOnlyViolation as exc:
                raise HistoryModeConflict(str(exc)) from exc
        vision_started = perf_counter()
        current = self._observe(frame, max_tokens)
        while True:
            token_ids, starts, observations = self._prompt(system, entries, current)
            if len(token_ids) + max_tokens <= self.max_len:
                break
            if not self.history.drop_oldest():
                raise InputBudgetError("System, current image and output budget exceed the MLX context limit")
            entries = self.history.entries(system)

        mx = self.mx
        ids = mx.array([token_ids], dtype=mx.int32)
        serials = tuple(obs.serial for obs in observations)
        plan = self._plan_arrival(token_ids, serials, starts, observations, action_only)
        mx.eval(current.features)
        prefill_started = perf_counter()
        if plan is not None:
            # The first language dispatch stays after the vision fence.
            mx.async_eval(*plan[1].front)
        # An identical two-image prompt can skip both prefill chunks.
        # Both staged and ordinary slides rebuild from the system. A warm append
        # has different chunk boundaries and can round differently.
        static = (action_only and self.history.history_frames == 2 and len(observations) == 2
                  and not self.history._episodes and observations[0].features is current.features)
        snapshot, self._static = self._static, None
        replay = getattr(self, "_replay", None)
        same_prompt = (snapshot is not None and action_only and self.history.history_frames == 2
                       and len(observations) == 2 and not self.history._episodes
                       and snapshot.features is observations[0].features and snapshot.ids == token_ids
                       and snapshot.chunk == self.prefill_chunk and snapshot.replay is replay)
        reused = static and same_prompt
        # On the first moving frame after a pause only the left image
        # matches. Resume before the right image, including its rotary start.
        resumed = (same_prompt and not static and snapshot.retained is not None
                   and self._prepared is None and current.grid == observations[0].grid == (1, 44, 80))
        if resumed:
            branch = snapshot.retained
            self._turn_prefix = _Prefix(branch.ids, (serials[0],), branch.cache, branch.next_position)
        # Record only on a cloned hit. The original slide can have different
        # K/V capacity, whereas each cloned hit uses the same padded layout.
        memo = None
        if (reused and replay and getattr(self, "draft_tokens", 0)
                and replay._supported(self.lm.model, snapshot.cache)):
            memo = snapshot
        elif reused and snapshot.marker is not None:
            reused = False
        restored = self._restore_initial(token_ids, starts, observations, serials, action_only,
                                         static, reused or resumed, replay)
        if reused:
            self._prepared = prepared = None
            self._turn_prefix = None
            next_position = snapshot.next_position
            cache = _branch_cache(mx, snapshot.cache)
            cached_tokens, hidden = len(token_ids), None
        else:
            snapshot = None
            local = static and self._prepared is None
            if local:
                # A synchronous split counts as part of this request's prefill.
                # Unsupported layouts and failed staging use the ordinary slide.
                try:
                    self.prepare_next_frame(system, stable=True)
                except (MemoryError, RuntimeError, ValueError):
                    self._prepared = None
                    logging.getLogger(__name__).warning("Skipped optional static prefill split.")
            cache, cached_tokens, next_position, hidden, start, prepared, retained = self._prepare_turn(
                token_ids, serials, starts, ids, observations, action_only, retain=static and not restored, plan=plan)
            if static and restored:
                retained = self._initial_image.prefix
            if static and (start == starts[0] or prepared is not None):
                saved = _snapshot_copy(mx, cache)
                if saved is not None:
                    snapshot = _StaticPrompt(current.features, token_ids, self.prefill_chunk, next_position,
                                             saved, replay, retained=retained)
            if local and retained is not None and self._initial_image is None:
                self._initial_image = _InitialImage(current.features, retained, replay)
            if local or restored:
                prepared = None
            if len(observations) == 1 and action_only and start == starts[0]:
                self._remember_initial(current, token_ids, start, serials, cache, next_position, replay)
        decode_started = perf_counter()
        tokens = self._decode(hidden, cache, next_position, max_tokens, action_only, force_thought, memo)
        reply = self.tokenizer.decode(tokens, skip_special_tokens=False)
        decoded = perf_counter()
        validate_action_reply(reply)
        thought = check_thought_format(reply)
        if thought and not thought["accepted"]:
            raise ValueError("MLX generated a malformed thought")
        validated_decoder_policy(action_only, tokens, reply)
        self.last_reasoning_context = self.history.snapshot(system)
        self.history.append(system, current, reply, observation_index)
        self._recent_replies.append(tokens)
        self._static = snapshot
        # The last sampled token has not been fed back through the language model.
        self._turn_prefix = _Prefix(token_ids + tokens[:-1], serials, cache, next_position + len(tokens) - 1)
        self.last_metrics = {
            "vision_ms": round((prefill_started - vision_started) * 1000, 3),
            "prefill_ms": round((decode_started - prefill_started) * 1000, 3),
            "decode_ms": round((decoded - decode_started) * 1000, 3),
            "reused_prefill": reused,
            "reused_retained": resumed,
            "reused_initial": restored,
            "prepared_tokens": start - starts[0] if prepared else 0,
            "prepare_ms": round(prepared.elapsed_ms, 3) if prepared else 0.0,
            "input_tokens": len(token_ids),
            "cached_prefix_tokens": cached_tokens,
            "output_tokens": len(tokens),
        }
        # MLX reports its process-wide high-water mark. Keep it across resets.
        try:
            self.last_metrics["peak_memory_bytes"] = int(mx.get_peak_memory())
            self.last_metrics["active_memory_bytes"] = int(mx.get_active_memory())
            self.last_metrics["cache_memory_bytes"] = int(mx.get_cache_memory())
        except (AttributeError, RuntimeError):
            pass
        return reply
