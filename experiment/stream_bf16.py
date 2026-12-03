"""Diagnostic BF16 Instant inference with one disk-backed Qwen decoder layer at a time."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import struct
from time import perf_counter
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from mlx_vlm.models.qwen3_5 import Model, ModelConfig
from mlx_vlm.models.qwen3_5.language import Qwen3_5DecoderLayer
from mlx_vlm.utils import load_processor
from PIL import Image

from fetch_checkpoint import FILES, ORIGINAL_REVISION, ORIGINAL_SHARDS, verified
from sash.apple_backend import AppleBackend, sampling_settings


@dataclass(frozen=True)
class Tensor:
    path: Path
    offset: int
    shape: tuple
    dtype: str
    size: int


class Source:
    """Read tensor byte ranges from local, already verified original HF shards."""

    def __init__(self, path):
        self.tensors = {}
        self.bytes_read = 0
        self.layer_calls = 0
        self.largest_group_bytes = 0
        self.touched = set()
        self.started = perf_counter()
        for shard in sorted(path.glob("*.safetensors")):
            with shard.open("rb") as file:
                header_size, = struct.unpack("<Q", file.read(8))
                header = json.loads(file.read(header_size))
            for name, entry in header.items():
                if name == "__metadata__":
                    continue
                start, end = entry["data_offsets"]
                tensor = Tensor(shard, 8 + header_size + start, tuple(entry["shape"]), entry["dtype"], end - start)
                if name in self.tensors or tensor.offset + tensor.size > shard.stat().st_size:
                    raise ValueError(f"Invalid shard index for {name}")
                self.tensors[name] = tensor

    def read(self, tensor, offset, count, shape):
        with tensor.path.open("rb") as file:
            file.seek(tensor.offset + offset)
            raw = file.read(count)
        if len(raw) != count or offset + count > tensor.size:
            raise ValueError(f"Incomplete tensor range in {tensor.path}")
        self.bytes_read += count
        self.touched.add(tensor)
        dtype = {"BF16": "<u2", "F32": "<f4"}[tensor.dtype]
        value = mx.array(np.frombuffer(raw, dtype=dtype).reshape(shape))
        return value.view(mx.bfloat16) if tensor.dtype == "BF16" else value

    def group(self, prefix, limit_bytes):
        selected = {k: t for k, t in self.tensors.items() if k.startswith(prefix)}
        group_bytes = sum(t.size for t in selected.values())
        if not selected or group_bytes > limit_bytes:
            raise ValueError(f"Empty or oversized tensor group: {prefix}")
        self.largest_group_bytes = max(self.largest_group_bytes, group_bytes)
        return {k: self.read(t, 0, t.size, t.shape) for k, t in selected.items()}


class Rows:
    """The exact BF16 rows of an embedding or untied output matrix."""

    dtype = mx.bfloat16

    def __init__(self, source, name):
        self.source = source
        self.tensor = source.tensors[name]
        if self.tensor.dtype != "BF16" or len(self.tensor.shape) != 2:
            raise ValueError(f"Expected a BF16 matrix for {name}")
        self.count, self.width = self.tensor.shape

    def contiguous(self, first, count):
        if not (0 <= first < self.count and 0 < count <= min(8192, self.count - first)):
            raise ValueError("Invalid row range")
        stride = self.width * 2
        return self.source.read(self.tensor, first * stride, count * stride, (count, self.width))

    def __getitem__(self, ids):
        # Preserve duplicate IDs and order while combining runs into disk reads.
        unique, inverse = np.unique(np.asarray(ids).reshape(-1), return_inverse=True)
        splits = np.flatnonzero(np.diff(unique) != 1) + 1
        rows = [self.contiguous(int(run[0]), len(run)) for run in np.split(unique, splits)]
        table = mx.concatenate(rows) if len(rows) > 1 else rows[0]
        return table[mx.array(inverse)].reshape(*ids.shape, self.width)


class OutputHead:
    def __init__(self, rows):
        self.weight = rows

    def items(self):
        return (("weight", self.weight),)

    def __call__(self, hidden):
        # Evaluate each matmul before loading more weights. Concatenating the
        # logits costs only one BF16 scalar per vocabulary entry.
        chunks = []
        for first in range(0, self.weight.count, 2048):
            rows = self.weight.contiguous(first, min(2048, self.weight.count - first))
            logits = hidden @ rows.T
            mx.eval(logits)
            chunks.append(logits)
        return mx.concatenate(chunks, axis=-1)


class StreamedLayer:
    def __init__(self, index, shell, config, source):
        self.index, self.config, self.source = index, config, source
        self.is_linear = shell.is_linear
        if not self.is_linear:
            self.self_attn = SimpleNamespace(rotary_emb=shell.self_attn.rotary_emb)

    def __call__(self, hidden, **kwargs):
        layer = Qwen3_5DecoderLayer(self.config.text_config, self.index)
        source_prefix = f"model.language_model.layers.{self.index}."
        weights = self.source.group(source_prefix, 768 * 1024**2)
        weights = Model.sanitize(self, weights)
        prefix = f"language_model.model.layers.{self.index}."
        layer.load_weights([(k.removeprefix(prefix), v) for k, v in weights.items()], strict=True)
        del weights
        result = layer(hidden, **kwargs)
        mx.eval(result, kwargs["cache"].state)
        self.source.layer_calls += 1
        if self.index + 1 == self.config.text_config.num_hidden_layers:
            print("Language pass", json.dumps({"layer_calls": self.source.layer_calls,
                  "source_gb_read": round(self.source.bytes_read / 1e9, 2),
                  "peak_mlx_bytes": mx.get_peak_memory(),
                  "elapsed_s": round(perf_counter() - self.source.started, 2)}), flush=True)
        return result


class StreamedBackend(AppleBackend):
    """Use the normal vision, Qwen forward, KV/GDN caches, compact head and grammar."""

    def __init__(self, path):
        self.source = Source(path)
        config = ModelConfig.from_dict(json.loads((path / "config.json").read_text()))
        if config.text_config.tie_word_embeddings or config.quantization:
            raise ValueError("Expected the original untied dense Qwen model")
        # MLX's constructor builds lazy parameter graphs. Replace every random
        # parameter before evaluating it. Only rotary constants of the shell survive.
        model = Model(config)
        language = model.language_model
        text = language.model
        text.layers = [StreamedLayer(i, layer, config, self.source) for i, layer in enumerate(text.layers)]
        embedding = Rows(self.source, "model.language_model.embed_tokens.weight")
        text.embed_tokens = embedding.__getitem__
        language.lm_head = OutputHead(Rows(self.source, "lm_head.weight"))
        norm = model.sanitize(self.source.group("model.language_model.norm.", 1024**2))
        text.norm.load_weights([("weight", norm["language_model.model.norm.weight"])], strict=True)
        processor = load_processor(path, local_files_only=True, trust_remote_code=False)
        self.full_head_difference = None
        self._setup(model, processor, 2, 0, 0, 8192, sampling=sampling_settings(action_temperature=0, seed=42))

    def _observe(self, frame, max_tokens):
        # Evaluate and then release the entire vision tower before the language
        # layers start. Source.group rejects unexpected checkpoint-sized reads.
        tower = self.model.vision_tower
        weights = self.model.sanitize(self.source.group("model.visual.", 1536 * 1024**2))
        weights = tower.sanitize(weights)
        tower.load_weights([(k.removeprefix("vision_tower."), v) for k, v in weights.items()], strict=True)
        del weights
        observed = super()._observe(frame, max_tokens)
        del self.model.vision_tower
        return observed

    def _compact_logits(self, hidden):
        compact = super()._compact_logits(hidden)
        if self.full_head_difference is None:
            # Explicitly evaluate every vocabulary row once and compare with
            # the ordinary Instant decoder's gather-before-projection path.
            dense = self.lm.lm_head(hidden)[..., self._columns]
            self.full_head_difference = mx.max(mx.abs(dense.astype(mx.float32) - compact.astype(mx.float32))).item()
            if not mx.allclose(dense, compact, atol=0.125, rtol=0.015625).item():
                raise ValueError(f"Unexpected dense/sparse output projection difference: {self.full_head_difference}")
        return compact


def trial(path, screenshot):
    from lumine2_client.model.action_protocol import NUM_CHUNK, parse_output

    if not mx.is_available(mx.gpu) or "gpu" not in str(mx.default_device()):
        raise RuntimeError("The original-checkpoint diagnostic requires Metal")
    for name, (size, digest) in (FILES | ORIGINAL_SHARDS).items():
        if not verified(path / name, size, digest):
            raise ValueError(f"Original pinned checkpoint verification failed: {name}")
    mx.set_cache_limit(0)
    backend = StreamedBackend(path)
    input_image = Image.open(screenshot).convert("RGB").resize((64, 32), Image.Resampling.LANCZOS)
    backend.processor.image_processor.min_pixels = 1024
    backend.processor.image_processor.max_pixels = 2048
    print("Verified original BF16 checkpoint; starting one cold streamed Instant turn",
          json.dumps(backend.runtime_info), flush=True)
    started = perf_counter()
    reply = backend.generate("请继续游玩原神。", input_image, 32)
    thought, slices = parse_output(reply)
    layer_count = backend.model.config.text_config.num_hidden_layers
    if (thought or len(slices) != NUM_CHUNK or reply.count("<|action_sep|>") != NUM_CHUNK
            or backend.source.layer_calls % layer_count or backend.full_head_difference is None):
        raise ValueError("Incomplete diagnostic turn")
    unused = [name for name, tensor in backend.source.tensors.items()
              if "mtp." not in name and tensor not in backend.source.touched]
    if unused:
        raise ValueError(f"Base checkpoint tensors omitted: {unused}")
    print(json.dumps({"revision": ORIGINAL_REVISION, "device": str(mx.default_device()),
                      "image_size": input_image.size, "seconds": round(perf_counter()-started, 3),
                      "source_bytes_read": backend.source.bytes_read, "largest_group_bytes": backend.source.largest_group_bytes,
                      "base_tensors_used": len(backend.source.touched), "layers_per_pass": layer_count,
                      "language_layer_calls": backend.source.layer_calls, "metrics": backend.last_metrics,
                      "full_head_max_abs_difference": backend.full_head_difference,
                      "reply": reply, "parsed_actions": slices}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("screenshot", type=Path)
    args = parser.parse_args()
    trial(args.checkpoint, args.screenshot)
