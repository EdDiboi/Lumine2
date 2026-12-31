"""Check all outputs and dispatch boundaries of the mixed GDN and Z kernel."""
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("mlx") and importlib.util.find_spec("mlx_vlm"),
                     "requires MLX and mlx-vlm")
class PairedZTests(unittest.TestCase):
    def test_paired_z_outputs_and_dispatch(self):
        import mlx.core as mx
        import mlx.nn as nn

        if (mx.default_device() != mx.gpu or not mx.metal.is_available()
                or mx.device_info().get("architecture") != "applegpu_g17s"
                or not mx.metal.is_nax_available()):
            self.skipTest("requires the M5 matrix layout")
        from mlx_vlm.models.qwen3_5.gated_delta import gated_delta_update
        from sash import apple_gdn

        key = mx.random.key(324)

        def rand(*shape, dtype=mx.bfloat16):
            nonlocal key
            key, sample = mx.random.split(key)
            return mx.random.normal(shape, key=sample).astype(dtype)

        proj = nn.QuantizedLinear(64, 1, bias=False, group_size=64, bits=8)
        proj.weight = mx.random.randint(0, 256, (4096, 4096), dtype=mx.uint8,
                                        key=mx.random.key(328)).view(mx.uint32)
        proj.scales = mx.abs(rand(4096, 64)) * 0.0001
        proj.biases = proj.scales * -127.0
        dense = nn.Linear(1, 1, bias=False)
        dense.weight = rand(4096, 4096) * 0.01
        gdn = SimpleNamespace(head_v_dim=128, in_proj_z=proj, A_log=rand(32), dt_bias=rand(32))
        state = rand(1, 32, 128, 128, dtype=mx.float32)
        for rows in (767, 768, 774, 896, 1024, 1025, 1775, 1776, 1791, 1792, 1798, 1900, 1901):
            with self.subTest(rows=rows):
                initial = None if rows in (768, 1798) else state
                x = rand(1, rows, 4096)
                q, k = (mx.fast.rms_norm(rand(1, rows, 16, 128), None, 1e-6 / 128) * scale
                        for scale in (1 / 128, 128 ** -0.5))
                args = (q, k, rand(1, rows, 32, 128), rand(1, rows, 32), rand(1, rows, 32))
                y, final = gated_delta_update(*args, gdn.A_log, gdn.dt_bias, state=initial,
                                              use_kernel=True)
                for projection in (proj, dense):
                    gdn.in_proj_z = projection
                    expected = y, final, projection(x).reshape(1, rows, 32, 128)
                    with patch.object(apple_gdn, "_paired_z_kernel",
                                      wraps=apple_gdn._paired_z_kernel) as make_kernel:
                        result = apple_gdn.paired_z(gdn, x, *args, initial)
                    self.assertEqual(make_kernel.call_count, int(768 <= rows <= 1024 or 1776 <= rows <= 1900))
                    for got, ref in zip(result, expected, strict=True):
                        self.assertEqual(got.dtype, ref.dtype)
                        self.assertEqual(got.shape, ref.shape)
                        bits = mx.uint32 if ref.dtype == mx.float32 else mx.uint16
                        self.assertTrue(mx.array_equal(got.view(bits), ref.view(bits)).item())
        self.assertFalse(hasattr(dense, "_prefill_z_tiles"))

        # Packed tiles are derived inference state. Replacing any quantized
        # tensor must rebuild them without registering extra parameters.
        previous = apple_gdn._packed_z(proj)
        for key in ("weight", "scales", "biases"):
            self.assertIs(apple_gdn._packed_z(proj), previous)
            setattr(proj, key, mx.array(getattr(proj, key)))
            current = apple_gdn._packed_z(proj)
            mx.eval(current)
            self.assertIsNot(current, previous)
            self.assertNotIn("_prefill_z_tiles", proj.parameters())
            previous = current

    def test_optional_prefill_tiles(self):
        import os

        import mlx.core as mx
        import mlx.nn as nn
        from sash import apple_compact, apple_gdn

        if mx.default_device() != mx.gpu or not apple_compact._supported():
            self.skipTest("requires the supported M5 Max GPU and MLX build")
        qkv = mx.zeros((8192, 4096), dtype=mx.bfloat16)
        z = mx.zeros((4096, 4096), dtype=mx.bfloat16)
        projs = [nn.Linear(1, 1, bias=False) for _ in range(48)]
        layers = []
        for left, right in zip(projs[::2], projs[1::2], strict=True):
            left.weight, right.weight = qkv, z
            block = SimpleNamespace(in_proj_qkv=left, in_proj_z=right)
            layers.append(SimpleNamespace(is_linear=True, linear_attn=block))
        model = SimpleNamespace(execution_layers=layers)
        initialize = apple_gdn.initialize_prefill
        with (patch.dict(os.environ, LUMINE_PACKED_PREFILL="0"),
              patch.object(apple_compact, "_fits") as fits,
              patch.object(apple_gdn, "_tile_projection") as tile):
            self.assertFalse(initialize(model))
            os.environ["LUMINE_PACKED_PREFILL"] = "1"
            projs[0].weight = z
            self.assertFalse(initialize(model))
            projs[0].weight = qkv
            fits.assert_not_called()
            fits.return_value = False
            self.assertFalse(initialize(model))
            fits.assert_called_once_with(1472 << 20)
            tile.assert_not_called()
            fits.return_value = True
            tile.side_effect = [z] * 8 + [MemoryError()]
            self.assertFalse(initialize(model))
            self.assertFalse(any("_mixed_prefill_tiles" in vars(p) for p in projs))
            tile.side_effect = None
            tile.return_value = z
            self.assertTrue(initialize(model))
            self.assertEqual(tile.call_count, 9 + 46)
            self.assertFalse(any("_mixed_prefill_tiles" in vars(p) for p in projs[:2]))
            for p in projs[2:]:
                self.assertIs(vars(p)["_mixed_prefill_tiles"][0], p.weight)
                self.assertEqual(set(p.parameters()), {"weight"})
                self.assertEqual(set(p.state), {"weight"})

    def test_split_update_bitwise(self):
        self._check_split_update(False)

    def test_affine_split_update_bitwise(self):
        self._check_split_update(True)

    def _check_split_update(self, affine):
        import mlx.core as mx
        import mlx.nn as nn

        if (mx.default_device() != mx.gpu or not mx.metal.is_available()
                or mx.device_info().get("architecture") != "applegpu_g17s"
                or not mx.metal.is_nax_available()):
            self.skipTest("requires the M5 matrix layout")
        from mlx_vlm.models.qwen3_5.gated_delta import gated_delta_update
        from mlx_vlm.models.qwen3_5.language import Qwen3_5DecoderLayer
        from sash import apple_dense, apple_gdn, apple_replay
        from sash.apple_dense import dense_input
        from sash.apple_gdn import split_update

        mx.random.seed(325)
        config = SimpleNamespace(
            hidden_size=4096, intermediate_size=32, full_attention_interval=4,
            linear_num_value_heads=32, linear_num_key_heads=16, linear_key_head_dim=128,
            linear_value_head_dim=128, linear_conv_kernel_dim=4, rms_norm_eps=1e-6)
        layer = Qwen3_5DecoderLayer(config, 0)
        layer.set_dtype(mx.bfloat16)
        layer.eval()
        gdn = layer.linear_attn
        gdn.norm.weight = mx.random.normal((128,), dtype=mx.bfloat16)
        if affine:
            for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"):
                linear = getattr(gdn, name)
                setattr(gdn, name, nn.QuantizedLinear.from_linear(linear, group_size=64, bits=8))
            layer.eval()
        mx.eval(layer.parameters())
        lut = apple_gdn.silu_table()
        history = mx.random.normal((1, 3, 8192), dtype=mx.bfloat16)
        state = mx.random.normal((1, 32, 128, 128))

        def check(name, got, ref):
            self.assertEqual(got.shape, ref.shape, name)
            self.assertEqual(got.dtype, ref.dtype, name)
            bits = mx.uint32 if ref.dtype == mx.float32 else mx.uint16
            self.assertTrue(mx.array_equal(got.view(bits), ref.view(bits)).item(), name)

        lengths = (895, 896, 897, 902, 1791, 1798) if affine else (
            895, 896, 897, 902, 912, 1791, 1792, 1793, 1798, 1808)
        for rows in (*lengths, 1297, 1328, 1431, 1479):
            h = mx.random.normal((1, rows, 4096), dtype=mx.bfloat16)
            with patch.object(apple_dense, "_input_panel", wraps=apple_dense._input_panel) as pack:
                x, panel = dense_input(layer, h)
            self.assertEqual(pack.call_count, int(not affine and rows in lengths))
            self.assertEqual(panel is None, affine)
            # Supply the original hidden rows on the panel-only path. Any accidental
            # read of these values would change both the recurrence and the Z output.
            inputs = h if not affine and rows in lengths else x
            residual = h if affine else None

            # Preserve the reference's 1024-row chunking, including the two thin gates.
            def project(proj, inputs=x):
                return mx.concatenate([proj(inputs[:, i:i + 1024]) for i in range(0, rows, 1024)], axis=1)

            src = project(gdn.in_proj_qkv)
            z = project(gdn.in_proj_z).reshape(1, rows, 32, 128)
            b, a = project(gdn.in_proj_b), project(gdn.in_proj_a)
            if not affine and rows in lengths:
                from sash.apple_dense import PanelSchedule, dense_gdn_qkv

                # Check the thin projections before they feed the FP32 state.
                # The packed source must work without a row-major input.
                decay, beta = apple_gdn._compute_g_beta(gdn.A_log, a, b, gdn.dt_bias)
                for wide in (False, True):
                    schedule = PanelSchedule()
                    schedule.wide = wide
                    with schedule.measure(rows):
                        first, actual_beta, actual_decay = dense_gdn_qkv(
                            gdn, inputs, panel, half=True, activate=True)
                    expected = mx.concatenate((src[:, :, :1024], src[:, :, 2048:3072],
                                               src[:, :, 4096:6144]), axis=-1)
                    check("first head group", first, expected)
                    check("beta", actual_beta, beta)
                    check("decay", actual_decay, decay)
            if not affine and rows in (1791, 1808):
                with self.assertRaisesRegex(ValueError, "panel shape"):
                    split_update(gdn, inputs, panel[:-1], state, history, lut, None, None)
                with patch.object(apple_dense, "_input_pack", wraps=apple_dense._input_pack) as pack:
                    kept, _ = dense_input(layer, h, keep_rows=True)
                pack.assert_called_once()
                check("retained rows", kept, layer.input_layernorm(h))
            for prev, initial in ((None, None), (history, state)):
                with self.subTest(rows=rows, cached=initial is not None):
                    prefix = mx.zeros_like(history) if prev is None else prev
                    conv = nn.silu(gdn.conv1d(mx.concatenate((prefix, src), axis=1)))
                    q, k, v = (t.reshape(1, rows, -1, 128) for t in mx.split(conv, [2048, 4096], -1))
                    q, k = gdn._normalize_qk(q, k)
                    y, final = gated_delta_update(q, k, v, a, b, gdn.A_log, gdn.dt_bias,
                                                  state=initial, use_kernel=True)

                    def inspect(*args):
                        result = split_update(*args)
                        (y0, y1), _, gate, _ = result
                        check("recurrence", mx.concatenate((y0, y1), axis=2), y)
                        check("Z", gate, z)
                        return result

                    cache = [prev, initial]
                    with (patch.object(apple_gdn, "_conv_heads", wraps=apple_gdn._conv_heads) as heads,
                          patch.object(apple_gdn, "split_update", side_effect=inspect) as update):
                        projected = apple_replay._linear_attention(
                            layer, inputs, cache, None, 0, lut, rows > 1024, panel=panel, residual=residual)
                    update.assert_called_once()
                    # Inspect every projected row before convolution discards the raw channels.
                    left, right = (call.args[1] for call in heads.call_args_list)
                    q0, q1, k0, k1, v0, v1 = mx.split(src, [1024, 2048, 3072, 4096, 6144], -1)
                    check("QKV left", left, mx.concatenate((q0, k0, v0), axis=-1))
                    check("QKV right", right, mx.concatenate((q1, k1, v1), axis=-1))
                    check("history", cache[0], src[:, -3:])
                    check("state", cache[1], final)
                    if not affine and rows in (1792, 1793) and initial is not None:
                        # Non-BF16 gate parameters require separate gate activation,
                        # while the QKV and Z projections still use the panel alone.
                        with (patch.object(gdn, "A_log", gdn.A_log.astype(mx.float32)),
                              patch.object(gdn, "dt_bias", gdn.dt_bias.astype(mx.float32))):
                            y32, final32 = gated_delta_update(
                                q, k, v, a, b, gdn.A_log, gdn.dt_bias, state=initial, use_kernel=True)
                            parts, state32, z32, history32 = split_update(
                                gdn, inputs, panel, initial, prev, lut)
                            check("FP32 gate recurrence", mx.concatenate(parts, axis=2), y32)
                            check("FP32 gate state", state32, final32)
                            check("FP32 gate Z", z32, z)
                            check("FP32 gate history", history32, src[:, -3:])
                    ref = project(gdn.out_proj, gdn.norm(y, z).reshape(x.shape))
                    check("output", projected, h + ref if affine else ref)

                    if not affine and (rows in lengths or rows == 1297):
                        qkv, gate = gdn.in_proj_qkv, gdn.in_proj_z
                        tiles = [apple_gdn._tile_projection(p.weight) for p in (qkv, gate)]
                        kernel = apple_gdn._paired_z_kernel()
                        cached = apple_gdn._cached_z_kernel()
                        for fresh in ((True, True), (False, True), (True, False)):
                            originals = [p.weight if ok else mx.array(p.weight)
                                         for p, ok in zip((qkv, gate), fresh, strict=True)]
                            with (patch.dict(vars(qkv), _mixed_prefill_tiles=(originals[0], tiles[0])),
                                  patch.dict(vars(gate), _mixed_prefill_tiles=(originals[1], tiles[1])),
                                  patch.object(apple_gdn, "_RAW_LEFT_V", False),
                                  patch.object(apple_gdn, "_split_z", None if all(fresh) else "1"),
                                  patch.object(apple_gdn, "_paired_z_kernel") as factory,
                                  patch.object(apple_gdn, "_cached_z_kernel") as cache_factory,
                                  patch.object(apple_gdn, "_conv_heads", wraps=apple_gdn._conv_heads) as convs):
                                factory.return_value.side_effect = kernel
                                cache_factory.return_value.side_effect = cached
                                parts, state_out, raw_z, history_out = split_update(
                                    gdn, inputs, panel, initial, prev, lut)
                                calls = list(factory.return_value.call_args_list)
                                if rows in lengths and fresh[1] and rows <= 912:
                                    cache_factory.assert_called_once_with()
                                    cache_factory.return_value.assert_called_once()
                                    calls.append(cache_factory.return_value.call_args)
                                    kwargs = calls[-1].kwargs
                                    self.assertIs(kwargs["inputs"][-2], convs.call_args_list[0].args[1])
                                    self.assertIs(kwargs["inputs"][-1], convs.call_args_list[1].args[1])
                                    self.assertEqual(kwargs["output_shapes"][1], (1, 32, 128, 128))
                                    self.assertEqual(kwargs["output_shapes"][-1], (1, 3, 8192))
                                else:
                                    cache_factory.assert_not_called()
                                self.assertEqual(len(calls), 2)
                                for i, proj in enumerate((qkv, gate)):
                                    used = fresh[i] and rows in lengths
                                    kwargs = calls[i].kwargs
                                    self.assertIs(kwargs["inputs"][1], tiles[i] if used else proj.weight)
                                    expected_tiles = (rows + 31) // 32 if used else 0
                                    self.assertEqual(dict(kwargs["template"])["ROW_TILES"], expected_tiles)
                                    if rows in lengths:
                                        self.assertEqual("_mixed_prefill_tiles" in vars(proj), fresh[i])
                            check("tiled QKV", convs.call_args_list[1].args[1], right)
                            check("tiled recurrence", mx.concatenate(parts, axis=2), y)
                            check("tiled history", history_out, src[:, -3:])
                            check("tiled state", state_out, final)
                            check("tiled Z", raw_z, z)
                            if all(fresh) and rows in (895, 896, 897):
                                with (patch.dict(vars(qkv), _mixed_prefill_tiles=(qkv.weight, tiles[0])),
                                      patch.dict(vars(gate), _mixed_prefill_tiles=(gate.weight, tiles[1])),
                                      patch.object(apple_gdn, "_split_z", None),
                                      patch.object(apple_gdn, "_RAW_LEFT_V", True),
                                      patch.object(apple_gdn, "_raw_left_z_kernel",
                                                   wraps=apple_gdn._raw_left_z_kernel) as inline):
                                    parts, next_state, raw_z, next_history = split_update(
                                        gdn, inputs, panel, initial, prev, lut)
                                self.assertEqual(inline.call_count, int(rows != 897))
                                check("inline recurrence", mx.concatenate(parts, axis=2), y)
                                check("inline state", next_state, final)
                                check("inline history", next_history, src[:, -3:])
                                check("inline Z", raw_z, z)

                                modes = ("1", "shared", "k32", "k32_front", "k32_both",
                                         "k32_right", "k32_quartet", "k32_quartet16")
                                for mode, raw in ((m, r) for r in (False, True) for m in modes):
                                    use_k32 = mode in ("k32_front", "k32_both")
                                    tail_mode = {"k32_front": "1", "k32_both": "k32"}.get(mode, mode)
                                    with (patch.dict(vars(qkv), _mixed_prefill_tiles=(qkv.weight, tiles[0])),
                                          patch.dict(vars(gate), _mixed_prefill_tiles=(gate.weight, tiles[1])),
                                          patch.object(apple_gdn, "_split_z", mode),
                                          patch.object(apple_gdn, "_RAW_LEFT_V", raw),
                                          patch.object(apple_gdn, "_coupled_projection",
                                                       wraps=apple_gdn._coupled_projection) as front,
                                          patch.object(apple_gdn, "_coupled_projection_k32",
                                                       wraps=apple_gdn._coupled_projection_k32) as front32,
                                          patch.object(apple_gdn, "_finish_recurrence",
                                                       wraps=apple_gdn._finish_recurrence) as tail):
                                        parts, next_state, gates, next_history = split_update(
                                            gdn, inputs, panel, initial, prev, lut)
                                    self.assertEqual(front.call_count, int(rows != 897 and not use_k32))
                                    self.assertEqual(front32.call_count, int(rows != 897 and use_k32))
                                    self.assertEqual(tail.call_count, int(rows != 897))
                                    if rows != 897:
                                        if use_k32:
                                            front32.assert_called_once_with(raw_v=raw)
                                        else:
                                            front.assert_called_once_with(mode == "shared", raw_v=raw)
                                        tail.assert_called_once_with(tail_mode)
                                    check("projection state", next_state, final)
                                    check("projection history", next_history, src[:, -3:])
                                    check("projection recurrence", mx.concatenate(parts, axis=2), y)
                                    if rows == 897:
                                        check("partial panel Z", gates, z)
                                    else:
                                        self.assertIsInstance(gates, tuple)
                                        check("first Z", gates[0], z[:, :, :16])
                                        check("second Z", gates[1], z[:, :, 16:])

                                        def finish():
                                            cache = [next_history, None]
                                            result = apple_replay._finish_linear_attention(
                                                gdn, rows, cache, lut, parts[0], next_state, gates,
                                                None, True, True, right=parts[1])
                                            self.assertIs(cache[1], next_state)
                                            return result

                                        with patch.object(apple_dense, "_halves_pack",
                                                          wraps=apple_dense._halves_pack) as pack:
                                            check("split Z output", finish(), ref)
                                            pack.assert_called_once()
                                        with patch.object(apple_dense, "dense_gated_project", return_value=None):
                                            check("split Z fallback", finish(), ref)

        if affine:
            # The packed right half depends on all three quantized arrays.
            previous = apple_gdn._packed_z(gdn.in_proj_qkv)
            gdn.in_proj_qkv.scales = mx.array(gdn.in_proj_qkv.scales)
            self.assertIsNot(previous, apple_gdn._packed_z(gdn.in_proj_qkv))
            self.assertNotIn("_prefill_z_tiles", gdn.in_proj_qkv.parameters())
            for n in (894, 903):
                x = mx.zeros((1, n, 4096), dtype=mx.bfloat16)
                with patch.object(apple_gdn, "split_update", wraps=split_update) as update:
                    apple_replay._linear_attention(layer, x, [history, state], None, 0, lut,
                                                    False, residual=x)
                    update.assert_not_called()
            return

        # A broadcastable parameter bypasses the split. Preserve the ordinary
        # long-window projection schedule when that optimization is inactive.
        gdn.A_log = gdn.A_log.reshape(1, 32)
        x = mx.zeros((1, 1792, 4096), dtype=mx.bfloat16)
        self.assertIsNone(dense_input(layer, x)[1])
        x = mx.zeros((1, 1793, 4096), dtype=mx.bfloat16)
        with patch.object(apple_dense, "_input_pack", wraps=apple_dense._input_pack) as pack:
            dense_input(layer, x)
        pack.assert_called_once()


class SplitProjectionLayoutTests(unittest.TestCase):
    def test_disjoint_groups(self):
        for count in (512, 352):
            cache, steps, outputs = [], [], []
            for group in range(count):
                if count == 352 and 128 <= group < 192:
                    cache.append(group - 128)
                    continue
                if count == 352 and group >= 192:
                    group -= 64
                gid = (group - 128) % (512 if count == 512 else 288)
                if gid < 64:
                    steps.append(gid)
                    continue
                for simd in range(4):
                    tile = (gid - 64) * 4 + simd
                    outputs.append((tile % 28, tile // 28))
            self.assertEqual(cache, [] if count == 512 else list(range(64)))
            self.assertEqual(sorted(steps), list(range(64)))
            cols = 64 if count == 512 else 32
            self.assertCountEqual(outputs, [(i, j) for i in range(28) for j in range(cols)])

    def test_shared_weight_tiles(self):
        # Four consecutive SIMD groups read the same column. Each group
        # contributes different fragments to the current buffer.
        for columns, width in ((6, 64), (4, 32)):
            for first in range(0, 28 * width, 4):
                self.assertEqual(first // 28, (first + 3) // 28)
            writes = []
            for group in range(4):
                writes.extend((depth, group) for depth in range(2))
                if columns == 6:
                    writes.append((group // 2, 4 + group % 2))
            self.assertCountEqual(writes, [(d, c) for d in range(2) for c in range(columns)])
            slots = [(step // 2) & 1 for step in range(0, 256, 2)]
            self.assertTrue(all(a != b for a, b in zip(slots, slots[1:])))
            self.assertEqual(2 * 2 * columns * 32 * 16, 12288 if columns == 6 else 8192)

    def test_k32_fragment_order(self):
        # A is row-major in 16x16 fragments. The transposed weight operand
        # advances the column first. Both products reuse the same A fragments.
        seen = {(m, n): [] for m in range(2) for n in range(4)}
        for step in range(128):
            act = [(2 * step + d) * 4 + m for m in range(2) for d in range(2)]
            for pair in range(2):
                coeff = [(2 * step + d) * 4 + pair * 2 + n for d in range(2) for n in range(2)]
                for m in range(2):
                    for n in range(2):
                        seen[m, pair * 2 + n].extend((act[m * 2 + d], coeff[d * 2 + n]) for d in range(2))
        for (m, n), fragments in seen.items():
            self.assertEqual(fragments, [(p * 4 + m, p * 4 + n) for p in range(256)])

    def test_k32_front_fragment_order(self):
        # The front consumes four QKV fragments and two Z fragments per depth.
        for col in range(64):
            base = (col // 2) * 1024 + (col % 2) * 2
            for m in range(2):
                for n in range(2):
                    actual = [((2 * step + d) * 4 + m, base + (2 * step + d) * 4 + n)
                              for step in range(128) for d in range(2)]
                    expected = [(p * 4 + m, (col // 2) * 1024 + p * 4 + (col % 2) * 2 + n)
                                for p in range(256)]
                    self.assertEqual(actual, expected)

    def test_second_weight_panel(self):
        # Adjacent 32-channel projections share one 64-channel weight tile.
        first = [(col // 2 * 1024 + col % 2 * 2) + k * 4 + i
                 for col in range(64) for k in range(256) for i in range(2)]
        second = [(col + 32) * 1024 + k * 4 + i
                  for col in range(32) for k in range(256) for i in range(4)]
        self.assertEqual(sorted(first), list(range(32768)))
        self.assertEqual(second, list(range(32768, 65536)))
