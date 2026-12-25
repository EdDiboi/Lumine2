"""Test the MLX image tower, GDN, attention, grammar and cache without downloading weights."""

import importlib.util
import io
import json
import re
import sys
import threading
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from sash import special_tokens as st
from sash.apple_backend import AppleBackend, InputBudgetError, _Prefix, _sample_token, sampling_settings
from sash.protocol.action_only import ActionOnlyViolation


class PrefixTests(unittest.TestCase):
    def test_equal_tokens_with_different_frames(self):
        prefix = _Prefix([1, st.IMAGE_PAD_ID, 2], (1,), [], next_position=3)
        self.assertTrue(prefix.matches([1, st.IMAGE_PAD_ID, 2, 3], (1, 2)))
        self.assertFalse(prefix.matches([1, st.IMAGE_PAD_ID, 2, 3], (2, 3)))
        self.assertFalse(prefix.matches([1, st.IMAGE_PAD_ID, 4, 3], (1, 2)))


class SamplingSettingsTests(unittest.TestCase):
    def test_defaults_greedy_and_seed(self):
        self.assertEqual(sampling_settings(), {"action_temperature": 1.0, "action_top_p": 0.99,
                         "reasoning_temperature": 1.0, "reasoning_top_p": 0.95, "seed": None})
        config = sampling_settings(action_temperature=0, seed=2**32 - 1)
        self.assertEqual(config["action_temperature"], 0)
        self.assertEqual(config["reasoning_temperature"], 1)
        self.assertEqual(config["seed"], 2**32 - 1)

    def test_invalid_sampling_parameters(self):
        for name, values in {"action_temperature": [-1, float("nan"), True],
                             "reasoning_temperature": [float("inf"), "1"],
                             "action_top_p": [0, 1.01, float("nan")],
                             "reasoning_top_p": [-.5, float("inf")],
                             "seed": [-1, 2**32, 12.5, False]}.items():
            for value in values:
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                    sampling_settings(**{name: value})


@unittest.skipUnless(importlib.util.find_spec("mlx"), "requires the MLX backend")
class NativeSamplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mlx.core as mx
        mx.set_default_device(mx.gpu if mx.is_available(mx.gpu) else mx.cpu)
        cls.mx = mx

    def draws(self, logits, legal, temperature, top_p):
        mx = self.mx
        keys = mx.random.split(mx.random.key(104), 4096)
        return mx.vmap(lambda key: _sample_token(mx, logits, legal, temperature, top_p, key))(keys).tolist()

    def test_mask_before_normalization_temperature_before_nucleus(self):
        mx = self.mx
        # The otherwise dominant fourth entry is illegal. At T=1 the first two
        # legal tokens reach p=.84. At T=2 all three are in the nucleus.
        logits = mx.log(mx.array([0.55, 0.30, 0.15, 500])).astype(mx.bfloat16)
        legal = mx.array([True, True, True, False])
        for temperature, expected in [(1, [0.55 / 0.85, 0.30 / 0.85]),
                                      (2, [0.442, 0.327, 0.231])]:
            samples = self.draws(logits, legal, temperature, 0.84)
            self.assertEqual(set(samples), set(range(len(expected))))
            for token, probability in enumerate(expected):
                self.assertAlmostEqual(samples.count(token) / len(samples), probability, delta=0.035)

    def test_cutoff_ties_greedy_and_empty_mask(self):
        mx = self.mx
        logits, legal = mx.zeros((4,)), mx.ones((4,), dtype=mx.bool_)
        self.assertEqual(set(self.draws(logits, legal, 1, 0.5)), {0, 1})
        self.assertEqual(set(self.draws(logits, legal, 1, 1)), {0, 1, 2, 3})
        self.assertEqual(_sample_token(mx, logits, legal, 0, 1, None).item(), 0)
        for temperature, top_p in [(0, 1), (1, 1), (1, 0.99)]:
            self.assertEqual(_sample_token(mx, logits, ~legal, temperature, top_p, None).item(), -1)


class _TinyTokenizer:
    """Small ByteLevel vocabulary with the checkpoint's actual reserved IDs."""

    def __init__(self):
        specials = {s: n for s, n in st._EXPECTED.items() if s != "\n"}
        specials.update({st.ACTION_SEP: 248079, "<|im_start|>": 248045})
        ordinary = {"0Ġ0Ġ0": 1, "x": 2, "ĠX": 3, "Ċ": st.NEWLINE_ID}
        self.ids = {"0 0 0": 1, "x": 2, " X": 3, "\n": st.NEWLINE_ID, **specials}
        self.strings = {v: k for k, v in self.ids.items()}
        self.pattern = re.compile("|".join(re.escape(k) for k in sorted(self.ids, key=len, reverse=True)) + "|.")
        self.all_special_ids = list(specials.values())
        spec = {"model": {"type": "BPE", "vocab": ordinary}, "decoder": {"type": "ByteLevel"},
                "added_tokens": [{"id": n, "content": s, "special": True} for s, n in specials.items()]}
        self.backend_tokenizer = SimpleNamespace(to_str=lambda: json.dumps(spec))

    def encode(self, text, **kwargs):
        return [self.ids.get(s, 2) for s in self.pattern.findall(text)]

    def decode(self, ids, **kwargs):
        return "".join(self.strings[token] for token in ids)

    def convert_tokens_to_ids(self, text):
        return self.ids[text]


class _TinyProcessor:
    tokenizer = _TinyTokenizer()

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize and not add_generation_prompt
        text = ""
        for msg in messages:
            content = msg["content"]
            if isinstance(content, list):
                content = st.VISION_START + st.IMAGE_PAD + st.VISION_END
            text += f"<|im_start|>{msg['role']}\n{content}{st.IM_END}\n"
        return text


def _tiny_components(*, max_position_embeddings=2048):
    import mlx.core as mx
    from mlx_vlm.models.qwen3_5 import Model, ModelConfig
    from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import Qwen3VLImageProcessor

    config = ModelConfig.from_dict({
        "model_type": "qwen3_5", "image_token_id": st.IMAGE_PAD_ID,
        "vision_start_token_id": st.VISION_START_ID, "vision_end_token_id": st.VISION_END_ID,
        "vision_config": {"depth": 1, "hidden_size": 32, "out_hidden_size": 32,
                          "intermediate_size": 48, "num_heads": 4, "num_position_embeddings": 16,
                          "patch_size": 16, "spatial_merge_size": 2},
        "text_config": {"model_type": "qwen3_5_text", "num_hidden_layers": 2, "hidden_size": 32,
                        "intermediate_size": 48, "head_dim": 16, "num_attention_heads": 2,
                        "num_key_value_heads": 1, "linear_num_value_heads": 1, "linear_num_key_heads": 1,
                        "linear_key_head_dim": 32, "linear_value_head_dim": 32, "linear_conv_kernel_dim": 4,
                        "full_attention_interval": 2, "rms_norm_eps": 1e-6, "vocab_size": 248320,
                        "max_position_embeddings": max_position_embeddings, "rope_parameters": {"type": "default",
                            "rope_theta": 10000, "partial_rotary_factor": 1.0, "mrope_section": [3, 3, 2]}}
    })
    device = mx.gpu if mx.is_available(mx.gpu) else mx.cpu
    mx.set_default_device(device)
    print(f"Tiny Qwen image and language model using {device}", flush=True)
    mx.random.seed(14)
    model = Model(config)
    # The mouse header is one token in this fixture. Give separators and
    # closing markers precedence over optional keys for predictable replies.
    bias = mx.zeros((config.text_config.vocab_size,))
    for marker in (st.ACTION_SEP, st.ACTION_END, st.THOUGHT_END, st.ACTION_START):
        bias[_TinyProcessor.tokenizer.convert_tokens_to_ids(marker)] = 1000
    bias[2] = 500  # One nonempty ordinary token for a forced thought.
    model.language_model.lm_head.bias = bias
    processor = _TinyProcessor()
    processor.image_processor = Qwen3VLImageProcessor(min_pixels=1024, max_pixels=8192)
    return model, processor


@unittest.skipUnless(importlib.util.find_spec("mlx"), "requires the MLX backend")
class CheckpointLoadingTests(unittest.TestCase):
    def test_real_dense_and_quantized_local_checkpoints(self):
        import mlx.core as mx
        import mlx.nn as nn
        from mlx.utils import tree_flatten

        model, processor = _tiny_components()
        del model.language_model.lm_head.bias
        model.set_dtype(mx.bfloat16)
        config = asdict(model.config)
        with TemporaryDirectory() as directory, patch("mlx_vlm.utils.load_processor", return_value=processor):
            path = Path(directory)

            def save():
                (path / "config.json").write_text(json.dumps(config))
                mx.save_safetensors(str(path / "model.safetensors"), dict(tree_flatten(model.parameters())))

            save()
            with self.assertLogs("uvicorn.error", level="INFO") as loading:
                dense = AppleBackend(path, max_len=2048)
            self.assertTrue(any("Evaluated checkpoint layers 2/2" in line for line in loading.output))
            self.assertEqual(dense.runtime_info["checkpoint_loading"], "layerwise")
            self.assertEqual(dense.runtime_info["output_weight_dtype"], "bfloat16")
            with self.assertNoLogs("uvicorn.error", level="INFO"):
                eager = AppleBackend(path, max_len=2048, checkpoint_loading="eager")
            self.assertEqual(eager.runtime_info["checkpoint_loading"], "eager")
            ids = mx.array([[1, 2]], dtype=mx.int32)
            dense_hidden = dense.lm.model(ids, cache=dense.lm.make_cache())
            eager_hidden = eager.lm.model(ids, cache=eager.lm.make_cache())
            self.assertTrue(mx.array_equal(eager_hidden, dense_hidden).item())
            self.assertTrue(mx.array_equal(eager._head_rows["weight"], dense._head_rows["weight"]).item())
            del eager, dense

            nn.quantize(model, group_size=32, bits=4,
                        class_predicate=lambda name, _: name == "language_model.lm_head")
            config["quantization"] = {"group_size": 32, "bits": 4}
            save()
            with self.assertNoLogs("uvicorn.error", level="INFO"):
                quantized = AppleBackend(path, max_len=2048)
            self.assertEqual(quantized.runtime_info["checkpoint_loading"], "eager")
            self.assertEqual(quantized.runtime_info["output_weight_bits"], 4)


@unittest.skipUnless(importlib.util.find_spec("mlx"), "requires the MLX backend")
class TinyQwenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mlx.core as mx
        from PIL import Image

        cls.model, cls.processor = _tiny_components()
        cls.images = [Image.new("RGB", (64, 32), color) for color in ("red", "blue", "green")]
        cls.mx = mx

    def setUp(self):
        self.backend = AppleBackend.__new__(AppleBackend)
        self.backend._setup(self.model, self.processor, 2, 1, 0, 2048,
                            sampling=sampling_settings(action_temperature=0, reasoning_temperature=0))

    def test_seeded_action_sampling_replays_complete_varied_actions(self):
        from sash.protocol.action_validation import parse_output

        backend, mx = self.backend, self.mx
        backend.sampling = sampling_settings(seed=74)
        backend.reset()
        # Give the tiny model's optional X key the same bias as a separator.
        bias = backend._head_rows["bias"]
        key_column = int(backend.grammar.token_to_column[3])
        backend._head_rows["bias"] = mx.where(mx.arange(bias.size) == key_column, 1000, bias)
        replies = [backend.generate("x", image, 16) for image in self.images]
        self.assertGreater(len(set(replies)), 1)
        for reply in replies:
            self.assertEqual(len(parse_output(reply)[1]), 6)
        backend.reset()
        self.assertEqual(replies, [backend.generate("x", image, 16) for image in self.images])

    def test_images_cache_and_cold_reference(self):
        from sash.protocol.action_validation import parse_output

        mx, backend = self.mx, self.backend
        images = [self.images[0], self.images[1].resize((32, 64)),
                  self.images[2].resize((64, 64)), self.images[0].resize((96, 64))]
        # The first reply includes a thought and has more decoded tokens than
        # the subsequent actions. It remains in context across the final slide.
        frame_indices = [[0], [0, 1], [0, 1, 2], [0, 2, 3]]
        with (patch.object(backend, "_decode", wraps=backend._decode) as decode,
              patch.object(backend, "_prefill", wraps=backend._prefill) as prefill,
              patch.object(backend, "_positions", wraps=backend._positions) as positions):
            for step, indices in enumerate(frame_indices):
                frames = [images[i] for i in indices]
                with patch.object(backend, "_observe", wraps=backend._observe) as observe:
                    reply = backend.generate("x", images[step], 32, action_only=False,
                                             force_thought=(step == 0), observation_index=step)
                    self.assertEqual(observe.call_count, 1)
                thought, slices = parse_output(reply)
                self.assertEqual(len(slices), 6)
                self.assertEqual(bool(thought), step == 0)
                # Two warm turns compute positions for the new image only.
                self.assertEqual(len(positions.call_args.args[1]), [1, 1, 1, 2][step])
                # Full mlx-vlm prefill recomputes every image and layer cache.
                ids = mx.array([backend._turn_prefix.ids[:backend.last_metrics["input_tokens"]]], dtype=mx.int32)
                pixels = self.processor.image_processor(images=frames)
                full = self.model.get_input_embeddings(
                    ids, mx.array(pixels["pixel_values"]), image_grid_thw=mx.array(pixels["image_grid_thw"]))
                suffix = prefill.call_args.args[2]
                self.assertTrue(mx.array_equal(suffix, full.position_ids[..., -suffix.shape[-1]:]).item())
                self.assertEqual(decode.call_args.args[2], ids.shape[1] + full.rope_deltas.item())
                reference = self.model.language_model.model(
                    ids, inputs_embeds=full.inputs_embeds, position_ids=full.position_ids,
                    cache=self.model.language_model.make_cache())
                self.assertTrue(mx.allclose(reference[:, -1:, :], decode.call_args.args[0], atol=1e-3, rtol=1e-3).item(),
                                f"cached prefill differs from full prefill on turn {step}")
        self.assertFalse(mx.allclose(decode.call_args_list[0].args[0], decode.call_args_list[1].args[0]).item())
        backend.reset()
        self.assertIsNone(backend._turn_prefix)
        self.assertIsNone(backend._system_prefix)
        self.assertEqual(backend.history.entries("x"), [])

    def test_prime_system_matches_cold_and_preserves_prompt_checks(self):
        backend = self.backend
        for system in (None, st.IMAGE_PAD, st.VISION_START, "x" * backend.max_len):
            backend.prime_system(system)
            self.assertIsNone(backend._system_prefix)
        backend.prefill_chunk = 8
        backend.sampling = sampling_settings(seed=42)
        backend.reset()
        reference = [backend.generate("x", image, 32) for image in self.images]
        cold = backend._system_prefix
        backend.reset()
        backend.prime_system("x")
        primed = backend._system_prefix
        self.assertEqual(primed.ids, cold.ids)
        self.assertIsNone(backend._turn_prefix)
        self.assertFalse(backend._recent_replies)
        self.assertEqual(backend.last_metrics, {})
        for left, right in zip(cold.cache, primed.cache, strict=True):
            for x, y in zip(left.state, right.state, strict=True):
                self.assertTrue(self.mx.array_equal(x, y).item())
        for i, image in enumerate(self.images):
            self.assertEqual(backend.generate("x", image, 32), reference[i])
            if not i:
                self.assertEqual(backend.last_metrics["cached_prefix_tokens"], len(primed.ids))
        backend.reset()
        backend.prime_system("x")
        backend.generate("xx", self.images[0], 32)
        self.assertEqual(backend.last_metrics["cached_prefix_tokens"], 0)

    def test_metrics_distinguish_cold_warm_and_sliding_prefill(self):
        backend = self.backend
        metrics = []
        for image in self.images:
            reply = backend.generate("x", image, 32)
            row = backend.last_metrics
            self.assertEqual(json.loads(json.dumps(row, allow_nan=False)), row)
            self.assertEqual(row["output_tokens"], len(self.processor.tokenizer.encode(reply)))
            self.assertGreater(row["input_tokens"], row["cached_prefix_tokens"])
            for stage in ("vision_ms", "prefill_ms", "decode_ms"):
                self.assertGreaterEqual(row[stage], 0)
            if "peak_memory_bytes" in row:
                self.assertGreater(row["peak_memory_bytes"], 0)
            metrics.append(row)
        cold, warm, slide = metrics
        self.assertEqual(cold["cached_prefix_tokens"], 0)
        self.assertEqual(warm["cached_prefix_tokens"], cold["input_tokens"] + cold["output_tokens"] - 1)
        self.assertEqual(slide["cached_prefix_tokens"], len(backend._system_prefix.ids))
        backend.reset()
        self.assertEqual(backend.last_metrics, {})

    def test_exact_fit_while_model_prefers_more_keys_or_whitespace(self):
        backend = self.backend
        mx = self.mx
        # Continually adding another held key is a legal grammar loop.
        # Its very high score should affect only the spare positions.
        head_bias = backend._head_rows["bias"]
        key_column = int(backend.grammar.token_to_column[3])
        backend._head_rows["bias"] = mx.where(mx.arange(head_bias.size) == key_column, 2000, head_bias)
        action_min = backend._action_budget
        self.assertEqual(action_min, 9)  # start, header, six separators, end
        reply = backend.generate("x", self.images[0], action_min)
        self.assertEqual(reply.count(st.ACTION_SEP), 6)
        self.assertNotIn(" X", reply)
        reply = backend.generate("x", self.images[1], action_min + 1)
        self.assertEqual(reply.count(" X"), 1)
        with self.assertRaises(InputBudgetError):
            backend.generate("x", self.images[2], action_min - 1)

        # With one body position available, a blank thought cannot be completed.
        full_head = self.model.language_model.lm_head
        old_bias = full_head.bias
        try:
            full_head.bias = mx.where(mx.arange(old_bias.size) == st.NEWLINE_ID, 3000, old_bias)
            reply = backend.generate("x", self.images[0], action_min + 3,
                                     action_only=False, force_thought=True)
        finally:
            full_head.bias = old_bias
        self.assertIn(st.THOUGHT_START + "x" + st.THOUGHT_END, reply)
        self.assertTrue(reply.endswith(st.ACTION_END))

    def test_adaptive_thought_and_budget(self):
        backend = self.backend
        with patch.object(backend, "_sample", wraps=backend._sample) as sample:
            reply = backend.generate("x", self.images[0], 32, action_only=False, force_thought=True)
        self.assertEqual({(call.args[2], call.args[0].size) for call in sample.call_args_list},
                         {("reasoning", backend.grammar.vocab_size), ("action", len(backend.grammar.token_ids))})
        self.assertTrue(reply.startswith(st.THOUGHT_START))
        self.assertIn(st.THOUGHT_END + st.ACTION_START, reply)
        self.assertEqual(backend.last_reasoning_context["history"], [])
        backend.generate("x", self.images[1], 32, action_only=False)
        self.assertEqual(backend.last_reasoning_context["history"][0][1]["content"], reply)
        with self.assertRaises(ActionOnlyViolation):
            backend.generate("x", self.images[1], 32, action_only=True)
        with self.assertRaises(InputBudgetError):
            backend.generate("x", self.images[1], 2)
        with self.assertRaises(InputBudgetError):
            backend.generate("x" * 2100, self.images[1], 16)


@unittest.skipUnless(importlib.util.find_spec("mlx"), "requires the MLX backend")
class TinyQwenStoryTests(unittest.TestCase):
    def test_full_window_forces_thought_and_replaces_oldest_episode(self):
        from PIL import Image
        from sash.protocol.action_validation import parse_output

        model, processor = _tiny_components(max_position_embeddings=131072)
        backend = AppleBackend.__new__(AppleBackend)
        backend._setup(model, processor, history_frames=120, reasoning_history_rounds=15,
                       force_thinking_steps=120, max_len=131072, sampling=sampling_settings(seed=42))
        images = [Image.new("RGB", (64, 32), color) for color in ("red", "blue")]

        def turn(index, *, force=False):
            reply = backend.generate("game", images[index % 2], 512, action_only=False,
                                     force_thought=force, observation_index=index)
            thought, slices = parse_output(reply)
            self.assertEqual(len(slices), 6)
            self.assertEqual(reply.count(st.ACTION_SEP), 6)
            return thought, reply

        # Fill the episode window with real generated replies. The fixture
        # normally chooses actions between scheduled thoughts.
        episodes = {}
        for index in range(15):
            thought, reply = turn(index, force=True)
            self.assertTrue(thought)
            episodes[index] = reply
        for index in range(15, 134):
            thought, _ = turn(index)
            self.assertFalse(thought, f"Unexpected thought at frame {index}")

        # The 120th turn since the last thought uses all 135 images: fifteen
        # episodes, 119 completed action turns and the current observation.
        thought, reply = turn(134)
        self.assertTrue(thought)
        full = backend.last_reasoning_context
        self.assertEqual(full["action_frames_before_current"], 119)
        self.assertEqual([pair[0]["observation_index"] for pair in full["history"]], list(episodes))
        self.assertEqual(backend._turn_prefix.observations, tuple(range(1, 136)))

        del episodes[0]
        episodes[134] = reply
        thought, _ = turn(135)
        self.assertFalse(thought)
        compacted = backend.last_reasoning_context
        self.assertEqual(compacted["action_frames_before_current"], 0)
        self.assertEqual([(user["observation_index"], assistant["content"])
                          for user, assistant in compacted["history"]], list(episodes.items()))
        # Observation serials start at one. Check the vision features actually
        # selected for inference as well as their log references.
        self.assertEqual(backend._turn_prefix.observations, tuple(i + 1 for i in [*episodes, 135]))


@unittest.skipUnless(importlib.util.find_spec("mlx"), "requires the MLX backend")
class TinyQwenHTTPTests(unittest.TestCase):
    def test_jpeg_actions_metrics_and_reset_on_model_worker(self):
        from http.cookiejar import CookieJar
        from urllib.request import build_opener, HTTPCookieProcessor, ProxyHandler, Request
        from PIL import Image
        from sash.apple_server import create_app

        root = Path(__file__).resolve().parents[2]
        with patch.object(sys, "path", [str(root / "tests" / "lan"), str(root / "client"), *sys.path]):
            from support import serve
            from lumine2_client.model.action_protocol import parse_output

        # Build a fresh native model in the serving worker. MLX streams are
        # thread-local, so the unit tests' main-thread model cannot be shared.
        test_thread = threading.get_ident()
        model_threads = []

        def load_backend():
            model_threads.append(threading.get_ident())
            model, processor = _tiny_components()
            backend = AppleBackend.__new__(AppleBackend)
            backend._setup(model, processor, 2, 0, 0, 2048)
            return backend

        generate = AppleBackend.generate

        def observe_thread(backend, *args, **kwargs):
            model_threads.append(threading.get_ident())
            return generate(backend, *args, **kwargs)

        with patch.object(AppleBackend, "generate", observe_thread), serve(
                create_app(backend_factory=load_backend), startup_timeout=60) as url:
            client = build_opener(ProxyHandler({}), HTTPCookieProcessor(CookieJar()))

            def post(path, body, headers):
                with client.open(Request(url + path, data=body, headers=headers), timeout=30) as response:
                    return json.load(response), response.headers

            def reset():
                body, _ = post("/reset", b'{"system":"x"}', {"Content-Type": "application/json"})
                return body["session_id"]

            def submit(index, color):
                jpeg = io.BytesIO()
                Image.new("RGB", (64, 32), color).save(jpeg, format="JPEG")
                result, headers = post("/v1/frames", jpeg.getvalue(), {"Content-Type": "image/jpeg",
                                      "X-Frame-Index": str(index), "X-Max-Tokens": "9"})
                reply = result["choices"][0]["message"]["content"]
                self.assertEqual(len(parse_output(reply)[1]), 6)
                self.assertEqual(reply.count(st.ACTION_SEP), 6)
                metrics = json.loads(headers["X-Evaluation-Timing"])
                self.assertEqual(metrics["output_tokens"], 9)
                for field in ("vision_ms", "prefill_ms", "decode_ms", "generate_ms"):
                    self.assertGreaterEqual(metrics[field], 0)
                return metrics

            lease = reset()
            first = submit(0, "red")
            second = submit(1, "blue")
            self.assertEqual(first["cached_prefix_tokens"], 0)
            self.assertEqual(second["cached_prefix_tokens"], first["input_tokens"] + first["output_tokens"] - 1)
            self.assertNotEqual(reset(), lease)
            self.assertEqual(submit(0, "red")["cached_prefix_tokens"], 0)
        self.assertEqual(len(model_threads), 4)
        self.assertNotIn(test_thread, model_threads)
        self.assertEqual(len(set(model_threads)), 1)
