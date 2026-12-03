"""Compare complete 720p visual features with Transformers using the verified BF16 source weights."""

import argparse
import gc
import json
from pathlib import Path
import time

import mlx.core as mx
import numpy as np
from safetensors import safe_open
import torch
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

from story_vision import jpeg_pixels, load_vision_backend
from sash.apple_backend import AppleBackend


def torch_vision_reference(path, patches, grid):
    config = Qwen3_5VisionConfig(**json.loads((path / "config.json").read_text())["vision_config"])
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = Qwen3_5VisionModel(config)
    # The rotary buffer is deterministic and is not serialized in the checkpoint.
    model.rotary_pos_emb = type(model.rotary_pos_emb)(config.hidden_size // config.num_heads // 2)
    index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    state = {}
    for shard in sorted({v for k, v in index.items() if k.startswith("model.visual.")}):
        with safe_open(str(path / shard), framework="pt", device="cpu") as file:
            for key in file.keys():
                if key.startswith("model.visual."):
                    state[key.removeprefix("model.visual.")] = file.get_tensor(key).float()
    model.load_state_dict(state, strict=True, assign=True)
    del state
    with torch.inference_mode():
        result = model.eval()(hidden_states=torch.from_numpy(patches.copy()), grid_thw=torch.from_numpy(grid.copy()))
        return result.pooler_output.numpy()


def compare(path, image, device, threads):
    torch.set_num_threads(threads)
    mx.set_default_device(mx.gpu if device == "gpu" else mx.cpu)
    backend = load_vision_backend(path)
    pixels = jpeg_pixels(image)
    # Use identical, BF16-rounded patch inputs. This isolates the 27-layer vision tower.
    processed = backend.processor.image_processor(images=[pixels], return_tensors="np")
    patches = torch.from_numpy(processed["pixel_values"].copy()).bfloat16().float().numpy()
    grid = processed["image_grid_thw"].astype(np.int32)
    start = time.monotonic()
    reference = torch_vision_reference(path, patches, grid)
    print(f"Transformers float32 reference finished in {time.monotonic() - start:.3f}s, std {reference.std()}", flush=True)
    gc.collect()
    start = time.monotonic()
    observation = AppleBackend._observe(backend, pixels, 512)
    assert observation.features.dtype == mx.bfloat16
    observed = np.asarray(observation.features.astype(mx.float32))
    assert reference.shape == observed.shape == (880, 4096)
    rel_error = float(np.linalg.norm(reference - observed) / np.linalg.norm(reference))
    cosine = float(np.vdot(reference, observed) / (np.linalg.norm(reference) * np.linalg.norm(observed)))
    print(json.dumps(dict(image=image.name, shape=list(observed.shape), mlx_device=str(mx.default_device()),
                          mlx_seconds=time.monotonic() - start, relative_l2=rel_error, cosine=cosine,
                          max_abs=float(np.max(np.abs(reference - observed))))), flush=True)
    assert np.isfinite(rel_error) and cosine > 0.98 and rel_error < 0.20


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    compare(args.model_path, args.image, args.device, args.threads)
