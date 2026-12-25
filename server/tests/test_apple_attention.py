"""Bitwise Qwen3.5 prefill checks using synthetic projections only."""
import importlib.util
import unittest
from types import SimpleNamespace


@unittest.skipUnless(importlib.util.find_spec("mlx"), "requires MLX")
class AttentionTests(unittest.TestCase):
    def test_rotary_and_gate_bitwise(self):
        import mlx.core as mx
        import mlx.nn as nn

        if not mx.metal.is_available() or mx.device_info().get("architecture") != "applegpu_g17s":
            self.skipTest("requires the M5 reduction layout")
        from mlx_vlm.models.qwen3_5.language import Qwen3_5Attention, Qwen3_5RotaryEmbedding
        from sash.apple_attention import prepare_qk, supports_qk
        from sash.apple_sdpa import gated_output

        mx.random.seed(514)
        attn = SimpleNamespace(
            num_attention_heads=16, num_key_value_heads=4, head_dim=256,
            q_norm=nn.RMSNorm(256, eps=1e-6), k_norm=nn.RMSNorm(256, eps=1e-6),
            rotary_emb=Qwen3_5RotaryEmbedding(64, base=10_000_000, mrope_section=[11, 11, 10]))
        for norm in (attn.q_norm, attn.k_norm):
            norm.weight = mx.random.normal((256,), dtype=mx.bfloat16)
        self.assertTrue(supports_qk(attn))

        for n, offset in ((128, 0), (771, 1297), (1024, 8192), (1798, 1297), (129, 130943)):
            with self.subTest(length=n, offset=offset):
                t = mx.arange(n)
                # Text shares all coordinates. Image rows use separate time, height and width.
                axes = (t, t, t) if offset == 0 else (t // 880, (t // 40) % 22, t % 40)
                pos = mx.contiguous(mx.stack(axes)[:, None, :] + offset)
                packed = mx.random.normal((1, n, 9216), dtype=mx.bfloat16)
                if n == 129:
                    # Retain non-unit strides on coordinates and projection channels.
                    pos = mx.repeat(pos, 2, axis=-1)[..., ::2]
                    packed = mx.repeat(packed, 2, axis=-1)[..., ::2]
                qg, k = mx.split(packed, [8192], axis=-1)
                rq, rk, _, gate, _ = Qwen3_5Attention._prepare_projected_qkv(
                    attn, qg, k, k, None, pos, None, "causal")
                q, key = prepare_qk(attn, qg, k, pos)
                ctx = mx.random.normal((1, n, 16, 256), dtype=mx.bfloat16)
                out = ctx.transpose(0, 2, 1, 3)
                if n % 2:
                    out = mx.contiguous(out)
                expected = ctx.reshape(1, n, -1) * mx.sigmoid(gate)
                for name, got, ref in (("query", q, rq), ("key", key, rk),
                                       ("gate", gated_output(out, qg), expected)):
                    self.assertEqual(got.dtype, ref.dtype)
                    self.assertTrue(mx.array_equal(got.view(mx.uint16), ref.view(mx.uint16)).item(), name)
