"""Pillow-compatible vertical resampling and patch lookup for RGB 1280×720."""
import numpy as np
from PIL import Image


def _cubic(t):
    x = abs(t)
    if x < 1:
        return ((1.5 * x - 2.5) * x) * x + 1.0
    if x < 2:
        return -0.5 * (((x - 5.0) * x + 8.0) * x - 4.0)
    return 0.0


def coefficients():
    """Pillow's RGB pass rounds signed bicubic weights to 22 fractional bits."""
    scale = 720 / 704
    radius = 2 * scale
    weights = np.zeros((704, 7), np.int32)
    for row in range(704):
        center = (row + 0.5) * scale
        low = max(0, int(center - radius + 0.5))
        high = min(720, int(center + radius + 0.5))
        weights[row, 0] = low
        values = [_cubic((y - center + 0.5) * (1.0 / scale)) for y in range(low, high)]
        # Add in input-row order. Python's built-in sum may use compensation.
        denominator = 0.0
        for value in values:
            denominator += value
        for j, value in enumerate(values):
            w = value / denominator
            weights[row, j + 1] = int(w * (1 << 22) + (-0.5 if w < 0 else 0.5))
    # A radius below 2.05 leaves at most five source samples on this grid.
    assert not weights[:, 6].any()
    assert np.all(np.abs(weights[:, 1:]).sum(axis=1) * 255 + (1 << 21) < (1 << 31))
    return weights


def make_vertical_patcher(patcher):
    """Use this specialization only with the tested Pillow RGB implementation."""
    if Image.__version__ != "13.0.0":
        return None
    if tuple(patcher.processor._resolved_size(720, 1280, factor=32)) != (704, 1280):
        return None
    import mlx.core as mx

    coeff = mx.array(coefficients())
    table = patcher.table
    kernel = mx.fast.metal_kernel(
        name="vit_vertical_patch_lut", input_names=["rgb", "lut", "taps"],
        output_names=["patches"], source="""
        uint i = thread_position_in_grid.x;
        uint patch = i / 768;
        uint channel = (i / 256) % 3;
        uint block = patch >> 2;
        uint y = (block / 40) * 32 + ((patch >> 1) & 1) * 16 + ((i >> 4) & 15);
        uint x = (block % 40) * 32 + (patch & 1) * 16 + (i & 15);
        uint j = (i >> 8) * 512 + (i & 255);
        auto coef = taps + 7*y;
        uint first = uint(coef[0]);
        int sum = (1<<21);
        #pragma clang loop unroll(full)
        for (uint r=0; r<5; ++r)
            sum += int(rgb[3840*min(first+r,719u) + 3*x + channel]) * coef[1+r];
        int value = clamp(sum >> 22, 0, 255);
        auto result = lut[256*channel+value];
        patches[j] = result;
        patches[j+256] = result;
        """)

    def apply(rgb_bytes):
        # The backend already serializes RGB pixels before checking repeated frames.
        if len(rgb_bytes) != 1280 * 720 * 3:
            raise ValueError("Expected a 1280 by 720 RGB frame")
        pixels = mx.array(np.frombuffer(rgb_bytes, dtype=np.uint8))
        patches, = kernel(inputs=[pixels, table, coeff], grid=(1280 * 704 * 3, 1, 1),
                          threadgroup=(256, 1, 1), output_shapes=[(3520, 1536)],
                          output_dtypes=[patcher.dtype])
        return patches, (1, 44, 80)

    return apply
