"""Exercise both the unchanged-maximum path and a change in just one query row."""
import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("mlx"), "requires MLX")
class VisionRescaleTests(unittest.TestCase):
    def test_running_maximum(self):
        import mlx.core as mx
        if (mx.__version__ != "0.32.5" or not mx.metal.is_available()
                or not mx.metal.is_nax_available()
                or mx.device_info().get("architecture") != "applegpu_g17s"):
            self.skipTest("requires the supported M5 Metal attention layout")
        mx.set_default_device(mx.gpu)
        from sash.apple_vision import make_kernel
        from sash.apple_vit import packed_attention

        n = 3520
        cs = mx.ones((n, 36), dtype=mx.float32)
        sn = mx.zeros_like(cs)
        row = mx.arange(n)[:, None]
        # Only every sixteenth query is positive. After the first 32 keys,
        # only this query can increase its maximum as key levels step up.
        q = mx.broadcast_to(mx.where(row % 16 == 0, 1, -1), (n, 1152))
        k = mx.broadcast_to((row // 256) / 16.0, (n, 1152))
        v = mx.random.normal((n, 1152), dtype=mx.bfloat16, key=mx.random.key(59))
        x = mx.concatenate([q.astype(v.dtype), k.astype(v.dtype), v], axis=1)
        with mx.config.scoped_update(MLX_SDPA_PAD_HEAD_DIM=1):
            query, key, values = make_kernel()(
                inputs=[x, cs, sn], template=[("T", x.dtype), ("N", n)],
                grid=(n * 640, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(1, 16, n, 80)] * 3, output_dtypes=[x.dtype] * 3)
            y = mx.fast.scaled_dot_product_attention(query, key, values, scale=72**-0.5)
            expected = y[..., :72].transpose(0, 2, 1, 3).reshape(n, 1152)
            actual = packed_attention(x, cs, sn)
        self.assertEqual(actual.dtype, mx.bfloat16)
        self.assertTrue(mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item())


if __name__ == "__main__":
    unittest.main()
