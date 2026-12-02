"""Compare the released Lumine2-EN vision patch projection with a NumPy reference."""

from hashlib import sha256
from urllib.request import Request, urlopen

import mlx.core as mx
from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import Qwen3VLImageProcessor
from mlx_vlm.models.qwen3_vl.vision import PatchEmbed
import numpy as np
from PIL import Image

from support import SCREENSHOTS

# The official immutable shard's safetensors index locates the adjacent
# model.visual.patch_embed.proj.bias and weight tensors at these byte offsets.
REVISION = "6bad6ea536dd9464fdc27b0953f494fe3b519bbb"
FIRST, LAST = 4_902_824_832, 4_906_366_079
DIGEST = "897e0cabdcb4a3107c2d518dd47705a9757ebf731d123b49ec2b259740e9a548"


def load_projection():
    url = (f"https://huggingface.co/LumineResearch/Lumine2-EN/resolve/{REVISION}/"
           f"model-00001-of-00004.safetensors?range={FIRST}-{LAST}")
    with urlopen(Request(url, headers={"Range": f"bytes={FIRST}-{LAST}"}), timeout=30) as response:
        if response.status != 206:
            raise RuntimeError("The checkpoint server did not honor the bounded byte range")
        raw = response.read(LAST - FIRST + 2)
    if sha256(raw).hexdigest() != DIGEST:
        raise RuntimeError("The downloaded patch projection failed its SHA-256 check")
    # Expand the released little-endian BF16 to its exact float32 value.
    bf16 = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
    values = (bf16 << 16).view(np.float32)
    return values[:1152], values[1152:].reshape(1152, 3, 2, 16, 16)


def main():
    bias, weights = load_projection()
    device = mx.gpu if mx.is_available(mx.gpu) else mx.cpu
    mx.set_default_device(device)
    layer = PatchEmbed(patch_size=16, temporal_patch_size=2, in_channels=3, hidden_size=1152)
    layer.proj.bias = mx.array(bias, dtype=mx.bfloat16)
    layer.proj.weight = mx.array(weights.transpose(0, 2, 3, 4, 1), dtype=mx.bfloat16)
    processor = Qwen3VLImageProcessor(min_pixels=1024, max_pixels=4096)
    for name in ("room.png", "corridor.png"):
        with Image.open(SCREENSHOTS / name) as image:
            pixels = processor(images=[image.convert("RGB")])["pixel_values"]
        inputs = mx.array(pixels, dtype=mx.bfloat16)
        reference = np.asarray(inputs.astype(mx.float32)) @ weights.reshape(1152, -1).T + bias
        projected = np.asarray(layer(inputs).astype(mx.float32))
        relative_error = np.linalg.norm(projected - reference) / np.linalg.norm(reference)
        if projected.shape != reference.shape or not relative_error < 0.008:
            raise AssertionError(f"Projection differs on {name}: relative L2 error {relative_error}")
        print(f"{name} on {device}: {projected.shape}, relative L2 error {relative_error:.6f}")


if __name__ == "__main__":
    main()
