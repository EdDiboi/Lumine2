"""Run all trained original BF16 vision layers through the deployment's 720p observation path."""

import argparse
import json
from pathlib import Path
import struct
import time
from types import SimpleNamespace

import cv2
import mlx.core as mx
import numpy as np
from PIL import Image
from io import BytesIO
from mlx_vlm.models.qwen3_5.config import ModelConfig
from mlx_vlm.models.qwen3_5.qwen3_5 import Model
from mlx_vlm.models.qwen3_5.vision import VisionModel
from mlx_vlm.utils import load_processor

from lumine2_client.model.inference import process_frame
from sash.apple_backend import AppleBackend


def read_vision_weights(path):
    """Read only indexed visual tensors from the digest-verified source shards."""
    index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    selected = {key: name for key, name in index.items() if key.startswith("model.visual.")}
    weights = {}
    count_bytes = 0
    for name in sorted(set(selected.values())):
        with (path / name).open("rb") as source:
            length, = struct.unpack("<Q", source.read(8))
            header = json.loads(source.read(length))
            for key, shard in selected.items():
                if shard != name:
                    continue
                info = header[key]
                assert info["dtype"] == "BF16", key
                start, end = info["data_offsets"]
                source.seek(8 + length + start)
                raw = np.frombuffer(source.read(end - start), dtype="<u2").reshape(info["shape"])
                weights[key] = mx.array(raw).view(mx.bfloat16)
                count_bytes += raw.nbytes
    assert len(weights) == len(selected) > 100
    print(f"Loaded {len(weights)} BF16 vision tensors, {count_bytes} bytes", flush=True)
    return weights


def load_vision_backend(path):
    config = ModelConfig.from_dict(json.loads((path / "config.json").read_text()))
    tower = VisionModel(config.vision_config)
    model = SimpleNamespace(config=config, vision_tower=tower)
    weights = Model.sanitize(model, read_vision_weights(path))
    tower.load_weights([(key.removeprefix("vision_tower."), value) for key, value in weights.items()], strict=True)
    del weights
    mx.eval(tower.parameters())
    return SimpleNamespace(mx=mx, model=model, processor=load_processor(path, local_files_only=True,
                           trust_remote_code=False), max_len=131072, _serial=0)


def jpeg_pixels(image):
    encoded = process_frame(cv2.imread(str(image)), 95, frame_height=720)
    return Image.open(BytesIO(encoded)).convert("RGB")


def run(path, images):
    assert mx.is_available(mx.gpu) and "gpu" in str(mx.default_device())
    backend = load_vision_backend(path)
    rows = []
    for image in images:
        pixels = jpeg_pixels(image)
        started = time.monotonic()
        observation = AppleBackend._observe(backend, pixels, 512)
        features = observation.features
        row = np.asarray(features.astype(mx.float32))
        assert features.dtype == mx.bfloat16 and row.shape == (880, backend.model.config.text_config.hidden_size)
        assert np.isfinite(row).all() and row.std() > 0
        rows.append(row)
        print(json.dumps(dict(image=image.name, layers=len(backend.model.vision_tower.blocks), grid=observation.grid,
                              shape=row.shape, dtype=str(features.dtype), std=float(row.std()),
                              seconds=time.monotonic() - started, peak_bytes=mx.get_peak_memory())), flush=True)
    assert len(rows) == 2 and not np.array_equal(*rows)
    print("Two different 720p JPEGs produced different finite BF16 training-checkpoint features.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path", type=Path)
    parser.add_argument("images", nargs=2, type=Path)
    args = parser.parse_args()
    run(args.model_path, args.images)
