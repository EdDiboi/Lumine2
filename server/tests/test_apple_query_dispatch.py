"""Verify joint query dispatch for all image lengths without a Metal device."""
import os
from pathlib import Path
import runpy
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch


def _load_dispatch(setting="1"):
    # Stand in for the kernel factory so each call records its actual launch.
    def make(**spec):
        def launch(**options):
            return [SimpleNamespace(shape=shape, dtype=dtype)
                    for shape, dtype in zip(options["output_shapes"], options["output_dtypes"], strict=True)]
        return Mock(name=spec["name"], side_effect=launch)

    mx = ModuleType("mlx.core")
    mx.bfloat16, mx.int32 = object(), object()
    mx.fast = SimpleNamespace(metal_kernel=make)
    dense = SimpleNamespace(_header="", _layout="", _linear_source="", _multiply="")
    package = ModuleType("sash")
    package.apple_sdpa = SimpleNamespace()
    modules = {"mlx": ModuleType("mlx"), "mlx.core": mx, "sash": package, "sash.apple_dense": dense}
    target = Path(__file__).resolve().parents[1] / "sash" / "apple_attention.py"
    with patch.dict(sys.modules, modules), patch.dict(os.environ, LUMINE_QUERY_PANELS=setting):
        return SimpleNamespace(**runpy.run_path(str(target)))


def _inputs(ops, n):
    def parameter():
        return SimpleNamespace(weight=object())

    rot = SimpleNamespace(inv_freq=object(), position_selector=object())
    attn = SimpleNamespace(q_proj=parameter(), k_proj=parameter(), v_proj=parameter(),
                           q_norm=parameter(), k_norm=parameter(), rotary_emb=rot)
    shape = (14, 256, 4, 32, 8) if n <= 896 else (19, 256, 3, 32, 8)
    packed = SimpleNamespace(shape=shape, dtype=ops.mx.bfloat16)
    x = SimpleNamespace(shape=(1, n, 4096), dtype=ops.mx.bfloat16)
    positions = SimpleNamespace(shape=(3, 1, n), dtype=ops.mx.int32)
    return attn, packed, x, positions


class QueryDispatchTests(unittest.TestCase):
    def test_image_panels(self):
        ops = _load_dispatch()
        for n in range(895, 913):
            with self.subTest(rows=n):
                for kernel in (ops._joint_mixed, ops._joint, ops._kernel):
                    kernel.reset_mock()
                attn, packed, x, positions = _inputs(ops, n)
                qg, q, k, v = ops.joint_qkv(attn, packed, x, positions)
                out = (qg, q, k, v)
                self.assertEqual([a.shape for a in out],
                                 [(1, n, 8192), (1, 16, n, 256), (1, 4, n, 256), (1, 4, n, 256)])
                self.assertTrue(all(a.dtype is ops.mx.bfloat16 for a in out))
                rot = [positions, attn.rotary_emb.inv_freq, attn.rotary_emb.position_selector]
                args = [packed, x, attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight, attn.k_norm.weight]
                if n <= 896:
                    ops._joint.assert_not_called()
                    ops._kernel.assert_not_called()
                    ops._joint_mixed.assert_called_once()
                    call = ops._joint_mixed.call_args.kwargs
                    self.assertEqual(call["inputs"], args + [attn.q_norm.weight] + rot)
                    self.assertEqual(call["output_shapes"], [qg.shape, k.shape, v.shape, q.shape])
                    self.assertEqual(call["template"], [("PARTIAL", False)])
                    self.assertEqual(call["threadgroup"], (128, 1, 1))
                    self.assertEqual(call["grid"], (28 * (16 + 4 + 4) * 128, 1, 1))
                else:
                    ops._joint_mixed.assert_not_called()
                    ops._joint.assert_called_once()
                    call = ops._joint.call_args.kwargs
                    self.assertEqual(call["inputs"], args + rot)
                    self.assertEqual(call["output_shapes"], [qg.shape, k.shape, v.shape])
                    self.assertEqual(call["template"], [("PARTIAL", True)])
                    self.assertEqual(call["threadgroup"], (256, 1, 1))
                    self.assertEqual(call["grid"], (19 * (32 + 4 + 4) * 256, 1, 1))
                    ops._kernel.assert_called_once_with(
                        inputs=[qg, attn.q_norm.weight] + rot, template=[("HEADS", 16), ("PITCH", 512)],
                        grid=(n * 16 * 32, 1, 1), threadgroup=(256, 1, 1),
                        output_shapes=[q.shape], output_dtypes=[ops.mx.bfloat16])

    def test_original_query_schedule(self):
        for setting in ("", "0", "other"):
            ops = _load_dispatch(setting)
            for n in (895, 896, 897, 912):
                with self.subTest(setting=setting, rows=n):
                    ops._joint.reset_mock()
                    ops._kernel.reset_mock()
                    qg, q, k, v = ops.joint_qkv(*_inputs(ops, n))
                    ops._joint_mixed.assert_not_called()
                    ops._joint.assert_called_once()
                    ops._kernel.assert_called_once()
                    tiles, threads = (19, 256) if n > 896 else (28, 128)
                    call = ops._joint.call_args.kwargs
                    self.assertEqual(call["grid"], (tiles * 8 * 5 * threads, 1, 1))
                    self.assertEqual(call["threadgroup"], (threads, 1, 1))
                    self.assertEqual(call["template"], [("PARTIAL", n > 896)])
                    self.assertEqual(call["output_shapes"], [qg.shape, k.shape, v.shape])
                    self.assertIs(ops._kernel.call_args.kwargs["inputs"][0], qg)
                    self.assertEqual(q.shape, (1, 16, n, 256))

    def test_invalid_panels(self):
        ops = _load_dispatch()
        for n in (894, 895, 896, 897, 912, 913):
            args = _inputs(ops, n)
            with self.subTest(rows=n):
                if n in (894, 913):
                    with self.assertRaises(ValueError):
                        ops.joint_qkv(*args)
                else:
                    opposite = _inputs(ops, 897 if n <= 896 else 896)[1]
                    for obj, attr, value in ((args[1], "shape", opposite.shape), (args[1], "dtype", object()),
                                             (args[3], "shape", (3, n, 1)), (args[3], "dtype", object())):
                        with patch.object(obj, attr, value), self.assertRaises(ValueError):
                            ops.joint_qkv(*args)
        for kernel in (ops._joint_mixed, ops._joint, ops._kernel):
            kernel.assert_not_called()
