"""Single-session, native MLX inference for the Lumine2 Qwen3.5 checkpoint."""

from collections import deque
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
                 draft_tokens=16, prefill_chunk=256, episode_trim=1):
        sampling = sampling_settings(action_temperature=action_temperature, action_top_p=action_top_p,
                                     reasoning_temperature=reasoning_temperature, reasoning_top_p=reasoning_top_p,
                                     seed=seed)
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
        self._recent_replies.clear()
        self.last_draft_stats = None
        self._rng = np.random.default_rng(seed)
        self._system_prefix = None
        self._episode_prefix = None
        self._turn_prefix = None

    def _observe(self, frame, max_tokens):
        mx = self.mx
        pixels = self.processor.image_processor(images=[frame], return_tensors="np")
        grid = mx.array(pixels["image_grid_thw"]).astype(mx.int32)
        thw = tuple(grid.tolist()[0])
        merge = self.model.config.vision_config.spatial_merge_size
        feature_count = thw[0] * thw[1] * thw[2] // merge ** 2
        if feature_count + max_tokens > self.max_len:
            raise InputBudgetError("Current image and output budget exceed the MLX context limit")
        tower = self.model.vision_tower
        values = mx.array(pixels["pixel_values"]).astype(tower.patch_embed.proj.weight.dtype)
        features, _ = tower(values, grid)
        if features.shape[0] != feature_count:
            raise ValueError("Checkpoint image processor and vision tower grids disagree")
        mx.eval(features)
        self._serial += 1
        return _Observation(self._serial, features, thw)

    def _prompt(self, system, entries, current):
        observations = [obs for obs, _ in entries] + [current]
        image_turn = {"role": "user", "content": [{"type": "image"}]}
        messages = [{"role": "system", "content": system}]
        for _, reply in entries:
            messages.extend([image_turn, {"role": "assistant", "content": reply}])
        messages.append(image_turn)
        rendered = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        rendered += "<|im_start|>assistant\n"
        template_ids = self.tokenizer.encode(rendered, add_special_tokens=False)
        ids, starts = [], []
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

    def _prefill(self, ids, embeddings, positions, cache, start, stop):
        """Bound transient language activations on a cold or sliding prefix."""
        for left in range(start, stop, self.prefill_chunk):
            right = min(left + self.prefill_chunk, stop)
            hidden = self.lm.model(ids[:, left:right],
                                   inputs_embeds=None if embeddings is None else embeddings[:, left:right],
                                   position_ids=positions[..., left:right], cache=cache)
            hidden = hidden[:, -1:, :]
            self.mx.eval(hidden, [entry.state for entry in cache])
        return hidden

    def _positions(self, ids, observations):
        grid = self.mx.array([obs.grid for obs in observations], dtype=self.mx.int32)
        positions, delta = self.lm.get_rope_index(ids, grid)
        return positions, ids.shape[1] + delta.item()

    def _resume(self, token_ids, serials, first_image, ids, observations):
        from mlx_vlm.apc_adapters import clone_cache_entry

        previous, self._turn_prefix = self._turn_prefix, None
        if previous is not None and previous.matches(token_ids, serials):
            # The cached prefix ends in assistant text, after complete image
            # grids. Qwen's next text or image block starts at the previous
            # maximum rotary coordinate plus one, independent of grid shape.
            start = len(previous.ids)
            positions, next_position = self._positions(ids[:, start:], observations[len(previous.observations):])
            return (previous.cache, start, start, positions + previous.next_position,
                    next_position + previous.next_position)
        del previous
        episodes = self._episode_prefix
        if episodes is not None and episodes.matches(token_ids, serials):
            # A thought clears the action window but keeps earlier episodes. Resume
            # after the retained episodes instead of rebuilding them.
            start = len(episodes.ids)
            pending = []
            cache = [clone_cache_entry(entry, min_capacity_tokens=0, eval_targets=pending)
                     for entry in episodes.cache]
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
            cached_tokens = 0
            cache = self.lm.make_cache()
            self._prefill(ids, None, positions, cache, 0, first_image)
            self._system_prefix = _Prefix(system_ids, (), cache, first_image)
        pending = []
        cache = [clone_cache_entry(entry, min_capacity_tokens=0, eval_targets=pending)
                 for entry in self._system_prefix.cache]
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

    def _decode(self, hidden, cache, next_position, budget, action_only, force_thought):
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
                return self._decode_action(hidden, cache, next_position, budget, tokens, state)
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
            position = mx.full((3, 1, 1), next_position + index, dtype=mx.int32)
            hidden = self.lm.model(mx.array([[token]]), position_ids=position, cache=cache)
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

    def _decode_action(self, hidden, cache, next_position, budget, tokens, state):
        """Sample the action body, verifying copied draft blocks in one forward pass each."""
        from mlx_vlm.speculative.cache_state import rollback_speculative_cache, start_speculative_cache

        mx, grammar = self.mx, self.grammar
        temperature, top_p = self.sampling["action_temperature"], self.sampling["action_top_p"]
        costs = self._costs_host

        def distribution(rows, walk_states, base_index):
            def at(i):
                legal = costs[walk_states[i]] <= budget - (base_index + i) - 1
                return _action_distribution(rows[i], legal, temperature, top_p)
            return at

        rows = np.array(self._compact_logits(hidden).reshape(1, -1).astype(mx.float32))
        _, column = _verify_draft(rows, [], distribution(rows, [state], len(tokens)), self._rng)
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
            positions = mx.broadcast_to(mx.arange(first, first + len(block), dtype=mx.int32)[None, None, :],
                                        (3, 1, len(block)))
            transaction = start_speculative_cache(cache, len(block)) if draft else None
            hidden = self.lm.model(mx.array([block], dtype=mx.int32), position_ids=positions, cache=cache)
            logits = self._compact_logits(hidden)[0].astype(mx.float32)
            mx.eval(logits, [entry.state for entry in cache])
            rows = np.array(logits)
            walk_states = [state]
            for token in draft:
                walk_states.append(grammar.next_state(walk_states[-1], token))
            ends = bool(draft) and draft[-1] == st.ACTION_END_ID
            accepted, column = _verify_draft(
                rows, [self._column[token] for token in draft],
                distribution(rows, walk_states, len(tokens)), self._rng, bonus=not ends)
            finished = ends and accepted == len(draft)
            if transaction is not None:
                # The end marker is never part of the cached prefix; the next prompt supplies it.
                rollback_speculative_cache(cache, transaction, accepted - finished, len(block))
                mx.eval([entry.state for entry in cache])
            tokens.extend(draft[:accepted])
            state = walk_states[accepted]
            drafted += len(draft)
            accepted_total += accepted
            blocks += 1
            if finished:
                self.last_draft_stats = {"draft_tokens": drafted, "accepted_draft_tokens": accepted_total,
                                         "verify_passes": blocks}
                return tokens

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
        prefill_started = perf_counter()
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
        boundary = self._episode_boundary(token_ids, starts) - start
        if 0 < boundary < stop:
            # Keep the state after the retained episodes for the turn after the next thought.
            from mlx_vlm.apc_adapters import clone_cache_entry

            self._prefill(ids[:, start:], embeddings, positions, cache, 0, boundary)
            pending = []
            snapshot = [clone_cache_entry(entry, min_capacity_tokens=0, eval_targets=pending) for entry in cache]
            mx.eval(pending)
            episodes = len(self.history._episodes)
            self._episode_prefix = _Prefix(token_ids[:start + boundary], serials[:episodes], snapshot,
                                           int(positions[0, 0, boundary - 1].item()) + 1)
            hidden = self._prefill(ids[:, start:], embeddings, positions, cache, boundary, stop)
        else:
            hidden = self._prefill(ids[:, start:], embeddings, positions, cache, 0, stop)
        decode_started = perf_counter()
        tokens = self._decode(hidden, cache, next_position, max_tokens, action_only, force_thought)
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
        # The last sampled token has not been fed back through the language model.
        self._turn_prefix = _Prefix(token_ids + tokens[:-1], serials, cache, next_position + len(tokens) - 1)
        self.last_metrics = {
            "vision_ms": round((prefill_started - vision_started) * 1000, 3),
            "prefill_ms": round((decode_started - prefill_started) * 1000, 3),
            "decode_ms": round((decoded - decode_started) * 1000, 3),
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
