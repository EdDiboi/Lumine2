"""Compare streamed and resident inference on a tiny HF-layout BF16 checkpoint.

Run the self-contained suite from the repository root with the MLX environment:
    python -m unittest discover -s experiment -p 'test_*.py' -v

To repeat the comparison with the original tokenizer and processor, point this
command at the local Lumine2 metadata directory (no weight shards required):
    HF_HUB_OFFLINE=1 python experiment/test_stream_bf16.py --from-metadata /path/to/Lumine2
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_vlm.models.qwen3_5 import Model, ModelConfig
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from stream_bf16 import StreamedBackend
from sash.apple_backend import AppleBackend


def write_tiny_checkpoint(metadata, destination):
    for name in ("chat_template.jinja", "preprocessor_config.json", "processor_config.json",
                 "tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(metadata / name, destination / name)
    config = json.loads((metadata / "config.json").read_text())
    config["hidden_size"] = 64
    config["text_config"].update(
        num_hidden_layers=2, layer_types=["linear_attention", "full_attention"],
        hidden_size=64, intermediate_size=128, head_dim=32, num_attention_heads=2,
        num_key_value_heads=1, linear_num_value_heads=1, linear_num_key_heads=1,
        linear_key_head_dim=32, linear_value_head_dim=32, full_attention_interval=2,
        partial_rotary_factor=1.0, rope_parameters={
            "rope_type": "default", "rope_theta": 10000, "partial_rotary_factor": 1.0,
            "mrope_section": [5, 5, 6],
        },
    )
    config["vision_config"].update(depth=1, hidden_size=64, out_hidden_size=64,
                                   intermediate_size=128, num_heads=4, num_position_embeddings=16)
    (destination / "config.json").write_text(json.dumps(config))
    mx.set_default_device(mx.cpu)
    mx.random.seed(42)
    model = Model(ModelConfig.from_dict(config))
    write_hf_weights(model, destination)


def write_hf_weights(model, destination):
    weights = {}
    for name, tensor in tree_flatten(model.parameters()):
        name = (name.replace("language_model.model.", "model.language_model.")
                    .replace("language_model.lm_head.", "lm_head.")
                    .replace("vision_tower.", "model.visual."))
        # HF stores convolution input channels before the spatial dimensions.
        if name.endswith("patch_embed.proj.weight"):
            tensor = tensor.transpose(0, 4, 1, 2, 3)
        elif name.endswith("conv1d.weight"):
            tensor = tensor.swapaxes(1, 2)
        weights[name] = tensor if name.endswith("A_log") else tensor.astype(mx.bfloat16)
    mx.save_safetensors(str(destination / "model.safetensors"), weights)


def compare(path, *, draft_tokens=0):
    mx.set_default_device(mx.cpu)
    # A speculative pass includes scores for rejected draft tokens.
    # Compare identical block boundaries as well as the decoded action.
    resident = AppleBackend(path, action_temperature=0, seed=42, draft_tokens=draft_tokens)
    streamed = StreamedBackend(path)
    streamed.draft_tokens = draft_tokens
    frame = Image.new("RGB", (64, 32), (90, 140, 210))
    runs = []
    for backend in (resident, streamed):
        backend.processor.image_processor.min_pixels = 1024
        backend.processor.image_processor.max_pixels = 2048
        logits = []
        original = backend._compact_logits

        def capture(hidden):
            result = original(hidden)
            mx.eval(result)
            logits.append(result)
            return result

        backend._compact_logits = capture
        runs.append((backend.generate("请继续游玩原神。", frame, backend._action_budget), logits))
    assert runs[0][0] == runs[1][0]
    for stock, disk in zip(runs[0][1], runs[1][1], strict=True):
        assert stock.shape == disk.shape, (stock.shape, disk.shape)
        assert mx.array_equal(stock, disk).item(), mx.max(mx.abs(stock - disk)).item()
    assert streamed.full_head_difference == 0, streamed.full_head_difference
    print(f"{len(runs[0][1])} exact logit block matches, identical dense head and action: {runs[0][0]}")


class StreamedParityTests(unittest.TestCase):
    def test_resident_and_streamed_logits_match(self):
        from tests.test_apple_backend import _tiny_components

        model, processor = _tiny_components(max_position_embeddings=8192)
        # The test helper adds a bias for reasoning tests. The original LM head
        # and its streamed projection are both bias-free.
        del model.language_model.lm_head.bias
        with TemporaryDirectory(prefix="lumine-stream-parity-") as temp:
            path = Path(temp)
            (path / "config.json").write_text(json.dumps(asdict(model.config)))
            write_hf_weights(model, path)
            with patch("mlx_vlm.utils.load_processor", return_value=processor), \
                    patch("stream_bf16.load_processor", return_value=processor):
                for draft_tokens in (0, 16):
                    with self.subTest(draft_tokens=draft_tokens):
                        compare(path, draft_tokens=draft_tokens)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("checkpoint", nargs="?", type=Path, help="Existing small HF-layout BF16 checkpoint")
    inputs.add_argument("--from-metadata", type=Path,
                        help="Create a temporary seeded checkpoint from local Lumine2 metadata")
    args = parser.parse_args()
    if args.from_metadata is None:
        compare(args.checkpoint)
    else:
        with TemporaryDirectory(prefix="lumine-stream-parity-") as temp:
            path = Path(temp)
            write_tiny_checkpoint(args.from_metadata, path)
            compare(path)
