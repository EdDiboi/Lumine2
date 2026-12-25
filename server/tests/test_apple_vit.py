"""Bitwise checks for the 720p vision attention path without model weights."""
import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("mlx"), "requires MLX")
class VisionAttentionTests(unittest.TestCase):
    def test_packed_vision_attention_bitwise(self):
        import mlx.core as mx
        if (mx.__version__ != "0.32.5" or not mx.metal.is_available()
                or not mx.metal.is_nax_available()
                or mx.device_info().get("architecture") != "applegpu_g17s"):
            self.skipTest("requires the supported M5 Metal attention layout")
        mx.set_default_device(mx.gpu)
        from sash.apple_vision import make_kernel
        from sash.apple_vit import packed_attention

        n = 3520
        rotate = make_kernel()
        angles = mx.random.uniform(-80, 80, shape=(n, 36), key=mx.random.key(37))
        cs, sn = mx.cos(angles), mx.sin(angles)
        x = mx.random.normal((n, 3456), dtype=mx.bfloat16, key=mx.random.key(41))
        with mx.config.scoped_update(MLX_SDPA_PAD_HEAD_DIM=1):
            for scale in (0, 1, 12):
                with self.subTest(scale=scale):
                    packed = x * scale
                    q, k, v = rotate(
                        inputs=[packed, cs, sn], template=[("T", packed.dtype), ("N", n)],
                        grid=(n * 640, 1, 1), threadgroup=(256, 1, 1),
                        output_shapes=[(1, 16, n, 80)] * 3, output_dtypes=[packed.dtype] * 3)
                    y = mx.fast.scaled_dot_product_attention(q, k, v, scale=72**-0.5)
                    expected = y[..., :72].transpose(0, 2, 1, 3).reshape(n, 1152)
                    result = packed_attention(packed, cs, sn)
                    self.assertEqual(result.dtype, mx.bfloat16)
                    self.assertTrue(mx.array_equal(result.view(mx.uint16), expected.view(mx.uint16)).item())
