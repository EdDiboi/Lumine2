"""Single-session, native MLX inference for the Lumine2 Qwen3.5 checkpoint."""

from dataclasses import dataclass
from pathlib import Path

from sash import special_tokens as st
from sash.apple_history import AppleHistory
from sash.protocol.action_grammar import build_from_tokenizer
from sash.protocol.action_only import ActionOnlyViolation, validate_clean_history, validated_decoder_policy
from sash.protocol.action_validation import validate_action_reply
from sash.protocol.reasoning_history import check_thought_format


class InputBudgetError(ValueError):
    """The current observation and requested output must fit in the model context."""


class HistoryModeConflict(ActionOnlyViolation):
    """An Instant request follows an Adaptive Thinking episode in this session."""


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

    def matches(self, ids, observations):
        return (len(self.ids) < len(ids)
                and ids[:len(self.ids)] == self.ids
                and observations[:len(self.observations)] == self.observations)


class AppleBackend:
    """One caller at a time. All model and image processing stays on this host."""

    def __init__(self, model_path, history_frames=2, *, reasoning_history_rounds=0,
                 force_thinking_steps=0, max_len=8192, history_trim=1):
        from mlx_vlm import load

        path = Path(model_path).expanduser()
        if not path.is_dir():
            raise ValueError(f"Expected a local Lumine2 checkpoint directory at {path}")
        model, processor = load(str(path.resolve()), strict=True, local_files_only=True, trust_remote_code=False)
        self._setup(model, processor, history_frames, reasoning_history_rounds,
                    force_thinking_steps, max_len, history_trim)

    def _setup(self, model, processor, history_frames, reasoning_history_rounds,
               force_thinking_steps, max_len, history_trim=1):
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
        self.grammar = build_from_tokenizer(self.tokenizer, vocab_size=model.config.text_config.vocab_size)
        self.history = AppleHistory(history_frames, reasoning_history_rounds, history_trim=history_trim)
        self.force_thinking_steps = force_thinking_steps
        self.max_len = max_len
        self._serial = 0

        # The action vocabulary is sparse. Project the last hidden state only
        # onto rows that have a legal action transition, including the markers.
        # Preserve packed quantization scales and biases alongside their rows.
        self._columns = mx.array(self.grammar.token_ids)
        self._legal = mx.array(self.grammar.transitions >= 0)
        self._ordinary = mx.array(self.grammar.ordinary_token_mask)
        self._thought_mask = mx.array(self.grammar.allowed_token_mask(self.grammar.thought_state))
        head = self.lm.lm_head
        self._head_rows = {key: weight[self._columns] for key, weight in head.items()
                           if key in {"weight", "scales", "biases", "bias"}}
        mx.eval(self._head_rows, self._legal, self._thought_mask)
        min_action = f"{st.ACTION_START}0 0 0{st.ACTION_SEP * 6}{st.ACTION_END}"
        self._action_budget = len(self.tokenizer.encode(min_action, add_special_tokens=False))
        self.reset()

    def reset(self):
        self.history.reset()
        self.last_reasoning_context = None
        self._system_prefix = None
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
        for left in range(start, stop, 256):
            right = min(left + 256, stop)
            hidden = self.lm.model(ids[:, left:right],
                                   inputs_embeds=None if embeddings is None else embeddings[:, left:right],
                                   position_ids=positions[..., left:right], cache=cache)
            hidden = hidden[:, -1:, :]
            self.mx.eval(hidden, [entry.state for entry in cache])
        return hidden

    def _resume(self, token_ids, serials, first_image, ids, positions):
        from mlx_vlm.apc_adapters import clone_cache_entry

        previous, self._turn_prefix = self._turn_prefix, None
        if previous is not None and previous.matches(token_ids, serials):
            return previous.cache, len(previous.ids)
        del previous
        # Recurrent GDN state cannot be truncated. After a slide, restore the
        # common text prefix and rebuild retained pairs from their vision features.
        system_ids = token_ids[:first_image]
        if self._system_prefix is None or self._system_prefix.ids != system_ids:
            cache = self.lm.make_cache()
            self._prefill(ids, None, positions, cache, 0, first_image)
            self._system_prefix = _Prefix(system_ids, (), cache)
        pending = []
        cache = [clone_cache_entry(entry, min_capacity_tokens=0, eval_targets=pending)
                 for entry in self._system_prefix.cache]
        self.mx.eval(pending)
        return cache, first_image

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
                    token = mx.argmax(mx.where(mask, logits, -float("inf"))).item()
                    if not has_thought_text:
                        has_thought_text = bool(self.tokenizer.decode(tokens[1:] + [token],
                                                                     skip_special_tokens=False).strip())
            else:
                logits = self._compact_logits(hidden)
                column = mx.argmax(mx.where(self._legal[state], logits, -float("inf"))).item()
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
        current = self._observe(frame, max_tokens)
        while True:
            token_ids, starts, observations = self._prompt(system, entries, current)
            if len(token_ids) + max_tokens <= self.max_len:
                break
            if not self.history.drop_oldest():
                raise InputBudgetError("System, current image and output budget exceed the MLX context limit")
            entries = self.history.entries(system)

        # Compute the same multimodal rotary positions as full Qwen3.5 prefill.
        # A new image changes the spatial locations even at the same token count.
        mx = self.mx
        ids = mx.array([token_ids], dtype=mx.int32)
        grid = mx.array([obs.grid for obs in observations], dtype=mx.int32)
        positions, delta = self.lm.get_rope_index(ids, grid)
        serials = tuple(obs.serial for obs in observations)
        cache, start = self._resume(token_ids, serials, starts[0], ids, positions)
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
        hidden = self._prefill(ids[:, start:], embeddings, positions[..., start:], cache, 0, len(token_ids) - start)
        tokens = self._decode(hidden, cache, len(token_ids) + delta.item(), max_tokens, action_only, force_thought)
        reply = self.tokenizer.decode(tokens, skip_special_tokens=False)
        validate_action_reply(reply)
        thought = check_thought_format(reply)
        if thought and not thought["accepted"]:
            raise ValueError("MLX generated a malformed thought")
        validated_decoder_policy(action_only, tokens, reply)
        self.last_reasoning_context = self.history.snapshot(system)
        self.history.append(system, current, reply, observation_index)
        # The last sampled token has not been fed back through the language model.
        self._turn_prefix = _Prefix(token_ids + tokens[:-1], serials, cache)
        return reply
