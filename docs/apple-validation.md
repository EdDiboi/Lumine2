# Apple Silicon architecture and validation

The Mac runs the image encoder and language model from the local Lumine2 checkpoint. Windows owns the game window, capture, emergency stop and input timing. The Mac sends model output to the Windows client, which parses and validates it before passing it to the input scheduler. Follow the [two-host deployment guide](genshin-lan.md) to install and connect the machines.

## Run on one Mac

After installing the environment in `deploy/macos`, run one of the following commands from the checkout. The local launcher binds to `127.0.0.1` on port 8000 and enables preparation between requests. Add `--port 8001` to choose another port. Stop the service with Ctrl+C. Starting the model does not start a game, capture the display or send input.

```bash
# Use an existing MLX 8-bit affine checkpoint in ~/models/Lumine2-8bit
bash deploy/macos/start-local.sh

# Use the original BF16 checkpoint
LUMINE_MODEL_PATH="$HOME/models/Lumine2" bash deploy/macos/start-local.sh
```

The two checkpoints have different weights. Compare each one to its own baseline. The launcher never converts or downloads a model. To use the ordinary request schedule, run `deploy/macos/start.sh` with `LUMINE_MODEL_PATH` set to the same checkpoint.

The [BF16 replay results](#bf16-replay-with-paired-verification) separate work done before a request, prefill on arrival and full response time.

### Optional BF16 decode cache

On an M5 Max, use the following command to trade 9.66 GiB of additional unified memory to speed up action verification. The cache supports standalone verification of 1–14 and 16–17 tokens, as well as joint verification of the forced marker with 9–17 proposed tokens.

```bash
LUMINE_COMPACT_DECODE=1 LUMINE_MODEL_PATH="$HOME/models/Lumine2" bash deploy/macos/start-local.sh
```

The cache packs groups of eight BF16 weights and reads the original group whenever a value does not fit. It preserves the original precision and accumulation order. The service checks the device, projection layouts, MLX allocation limit and available memory at startup. If the cache cannot be built, the regular path remains available. Set `LUMINE_COMPACT_DECODE=0` or omit the variable to disable it. This option leaves the 8-bit checkpoint and language prefill unchanged.

A 140-frame test decoded each observation with and without the cache from identical model and sampling states. The cache was faster on 88 frames. The median paired saving was 3.69 ms. Latency varied under GPU load, and mean decode time was nearly unchanged at 175.33 ms without the cache and 175.76 ms with it. All 1,824,950 scores, sampled tokens, final cache tensors and sampling states matched. A separate 12-row test also verified recovery from a forced prediction miss.

A second test at `3c2fdce` ran four decodes from the same state on every frame. It alternated the order between off/on/on/off and on/off/off/on. Averaging the two passes per setting, the cache was faster on 115 of 140 frames. Mean decode time went from 123.72 to 108.45 ms. The median paired saving was 2.65 ms. A few large savings on multi-pass turns account for much of the difference in means. All 1,824,950 scores, sampled tokens, final cache tensors and sampling states matched across the four passes.

At `74fd3d8`, the cache also handles standalone verification of 10–14 tokens. It reads packed weights in two passes, retaining the original reduction order. The 140-frame replay contained 26 such blocks across 24 frames. Each block ran twice per setting from the same initial state, reversing the order on alternate blocks. The update was faster on 19 blocks and saved a median of 1.94 ms per eligible block. The scores and all 64 active cache tensors matched on each comparison. This change affects decoding only.

The change at `a62b13d` shares projections between two short verification blocks when a recent key sequence is likely to repeat. The two blocks have independent attention and recurrent states. Only the ordinary sampler can accept tokens. A continuation is reused only if both the position after rollback and the complete next block match. Otherwise the decoder scores the new block normally.

The decoder comparison against `74fd3d8` used the same starting state for both decoders on 140 frames. The 16 paired computations affected 12 frames. Those frames ran twice per decoder in mirrored order, with a single comparison on each remaining frame. The new decoder saved a median of 30.61 ms on the affected frames and was faster on all 12. Across all 140 frames the median paired saving was 0.07 ms and the mean was 3.84 ms. Sampled tokens, all 1,824,950 scores, random states, draft counts, cache offsets and the full cache allocations matched, including unused K/V rows. The timing excludes comparison overhead.

### Optional BF16 prefill cache

On the M5 Max, set `LUMINE_PACKED_PREFILL=1` to arrange the weights for the two mixed projections in GPU read order. The option works independently of the decode cache. To enable both, run

```bash
LUMINE_PACKED_PREFILL=1 LUMINE_COMPACT_DECODE=1 LUMINE_MODEL_PATH="$HOME/models/Lumine2" bash deploy/macos/start-local.sh
```

The prefill cache uses **1,472 MiB** of extra unified memory. It holds the second half of each QKV projection and the full Z matrix for 23 gated delta layers. The first gated delta layer uses the original weights so its second dispatch can start soon after the first. The added layout serves BF16 panels of 895–912 and 1,791–1,808 rows. A startup check verifies the device, projection shapes and memory budget. If allocation fails, the model keeps its original projections. The service reports the result in `runtime.packed_prefill`.

Use a frozen checkpoint. The cache preserves every BF16 coefficient and the original accumulation order. Replacing a weight object causes fallback on its next eligible call. Restart the service after editing weights in place. To disable the cache, omit the variable or set it to `0`. It does not apply to affine checkpoints.

### Compare BF16 prefill schedules

On the M5 Max, these settings select alternate Metal kernels for eligible 895- and 896-row image panels. Set them before starting the server. An unset or unrecognized value keeps the original schedule for that operation. The options can be tested independently.

| Variable | Values | Effect |
|---|---|---|
| `LUMINE_PREFILL_MLP` | `transpose`, `transpose_rolling`, `feed2`, `feed4`, `rows2`, `rows4`, `rows_wide`, `rows_high`, `rows_wide_keys`, `rows_high_keys`, `slab64`, `slab64_shared`, `exchange64`, `exchange96`, `exchange128` | Select a gate and down pair with matching fragment order. Leave the separate gate and down variables unset. |
| `LUMINE_PREFILL_GATE` | `rectangular`, `depth32`, `depth32_rolling`, `rolling_square`, `rolling_reverse`, `packed_square`, `packed_reverse`, `strided`, `paired`, `square`, `dual32`, `depth64_shared` | Select gate tiles or weight sharing for 895 and 896 rows. Wide schedules use the original gate. |
| `LUMINE_SPLIT_Z` | `1`, `shared`, `k32`, `k32_front`, `k32_both`, `k32_right`, `k32_quartet`, `k32_quartet16` | Divide the recurrent Z projection into two halves. Read weights directly (`1`), share them across four SIMD groups (`shared`) or use 32-term steps in one or both kernels. Requires the BF16 prefill cache and matching packed weights. |
| `LUMINE_GDN_JOINT` | `1`, `pair`, `shared`, `span16`, `packed16`, `xor16`, `head`, `zip`, `decay`, `ctrl16`, `ctrl32` | Run both halves of recurrence in one dispatch with Z. Requires active 895- or 896-row packed panels with 64-thread QKV, fresh tiles and no split-Z or inline V overrides. |
| `LUMINE_GDN_RIGHT_V` | `1`, `quartet`, `quartet16` | Compute the last 16 value heads during the full Z projection. Requires both packed tiles at 895 or 896 rows and an unset or empty `LUMINE_SPLIT_Z`. |
| `LUMINE_GDN_FULL_K32` | `1` | Keep the full QKV and Z projections separate and use 32-term products for both. Requires both packed tiles at 895 or 896 rows and an unset or empty `LUMINE_SPLIT_Z`. |
| `LUMINE_GDN_RAW_V` | `1` | Convolve the first 16 value heads inside the recurrent update on eligible packed frames. The second half keeps its history and state writes. |
| `LUMINE_QUERY_PANELS` | `1` or `compact` | Normalize and rotate queries in the joint projection. The compact mode stores only the gate alongside the rotated query. |

Use `rectangular` for 48-row tiles or `strided` for 32-row tiles with strided weights. The `depth32` path processes 64 rows with 32 terms per step.

The `depth32_rolling` option uses the same 32-term order as `depth32`. It reads the upper half of the next activation tile before finishing the lower half of the current tile. The final lower half runs separately to keep reads within the 4,096 terms. Compare both settings with the same 64-thread schedule and frames. Check the selected kernel, scores and cache contents at both lengths before interpreting latency.

For the 895- and 896-row schedules, compare `paired` and `square` with `depth32` using the same inputs. Each SIMD group still computes 64 rows by 16 gate and up channels. `paired` groups two neighboring channel blocks on one panel with 64 threads. `square` groups two channel blocks on two adjacent panels with 128 threads. Only the gate uses this larger threadgroup. Check the packed BF16 outputs and full replay before choosing a layout.

Set `LUMINE_PREFILL_GATE=rolling_square` to combine the rolling loads with the two-by-two layout. Compare it with `depth32_rolling` to isolate the layout change and with `square` to isolate the load order. Use the same 895- and 896-row inputs. The wide schedule retains the original gate. Check both lookup tables, including padding, and verify that the down projection keeps its usual threadgroup size.

Compare `dual32` with `square` to test how the groups divide the work. In `dual32`, each SIMD group reuses a 32-row input tile for separate 32-channel gate and up products. Each product has its own FP32 accumulator and rounds to BF16 before the lookup and multiply. No additional weight cache is needed. On the narrow 895- and 896-row passes, confirm `dual32/128` with `--trace-prefill`. The wide schedule keeps the pipeline gate. Verify both the padded final row and complete replay results before timing with tracing off.

Use the four rolling square settings to isolate weight layout and traversal order. Each uses 128 threads on the narrow 895- and 896-row passes. Reversing the assignment changes which two-by-two group handles each tile. The terms inside each output sum stay in the same order.

| Gate setting | Weights | Group assignment |
|---|---|---|
| `rolling_square` | Original | Forward |
| `rolling_reverse` | Original | Reverse |
| `packed_square` | Tiled | Forward |
| `packed_reverse` | Tiled | Reverse |

The tiled settings request a separate **6 GiB** cache at startup on the M5 Max. Each of the 32 frozen layers retains a 96 MiB copy of each gate and up matrix in lane order. Decode and other input shapes keep using the original BF16 matrices. The cache uses the same memory headroom check as the decode cache and is independent of `LUMINE_PACKED_PREFILL`. If startup lacks space, the model uses the original pipeline. Replacing either weight or entering training mode invalidates that pair. Reload after editing weight contents in place.

Use a fresh service process for each setting. Verify `runtime.packed_gate` and check the chosen gate with `--trace-prefill` before timing. Include startup cost separately. Compare complete requests at both lengths as well as individual kernels.

To compare shared weights, run the same frames with `depth64_shared` and `depth32`. Both compute 64 rows and 16 output channels per SIMD group. With `depth64_shared`, adjacent groups in a 64-thread block load the gate and up weights together. Two alternating 4 KiB banks hold 64 terms per step. This saves duplicate device reads and adds a barrier at each step. Check the output bits and measure the full prefill before choosing a setting.

To compare the full projections, set `LUMINE_PACKED_PREFILL=1`, leave `LUMINE_SPLIT_Z` unset and run the reference with `LUMINE_GDN_FULL_K32` unset. Repeat in a fresh process with `LUMINE_GDN_FULL_K32=1`. Each projection still produces 4,096 channels. The first stage computes the remaining QKV channels and the second produces all of Z. Keep `LUMINE_GDN_RAW_V` the same in both runs.

Use `--trace-prefill` for a separate check. With the full option enabled, `full_k32` counts `left` or `inline` for the first projection and `right` for the second. An empty count means the request fell back. Retained images, other lengths and stale tiles keep their original paths. Compare saved verifier scores and actions before timing with tracing off. Report active prefill and time including the queue separately.

To test all 32 heads at once, set `LUMINE_PACKED_PREFILL=1`, leave `LUMINE_SPLIT_Z`, `LUMINE_GDN_RAW_V` and `LUMINE_GDN_RIGHT_V` unset and compare an unset `LUMINE_GDN_JOINT` with each mode in the table. The three calls produce all 8,192 QKV channels and gates, convolve Q and K, then update the state while projecting Z and saving history. The recurrence reads V in groups of four tokens. Pairing puts two value heads that use the same Q and K in one threadgroup. The shared mode stages eight tokens in 4 KiB of threadgroup memory. The `joint` trace counts dispatches separately for each mode. The wide QKV path and retained-image handling fall back. When `LUMINE_GDN_FULL_K32=1` is also set, only the Z product uses K32 on a joint call. It increments `full_k32.right` once. Compare outputs, state, history, actions and verifier scores before timing without tracing.

The `span16`, `packed16` and `xor16` schedules each use 8 KiB of threadgroup memory. They execute 111 barriers per recurrent group at either active length, compared with 223 for `shared`. The last window clamps the padding load to the last valid token. `span16` reads Q and K separately. `packed16` loads one Q/K pair per lane and gathers both words with two shuffles. `xor16` changes the write order to exchange the two words between lanes that differ only in bit two. Both packed modes move the original BF16 bits. Measure all three because the larger allocation can reduce occupancy.

Use `packed16` as the control when testing per-head operands. The `head` mode groups each query and key head's tokens together. The `zip` mode also pairs four key channels with four query channels in each 16-byte vector. The `decay` mode adds a contiguous FP32 pair for the decay and the already rounded BF16 beta for each value head. Each mode keeps the same 16-token window, normalization and recurrent update. The preparation kernel writes these layouts directly. Include its cost when comparing full frames.

Use `decay` as the reference for `ctrl16` and `ctrl32`. They share the same preparation kernel and group adjacent gate and beta pairs in registers for 16 or 32 tokens. All lanes read the current pair with two SIMD shuffles. A bounds check excludes the missing final pair at 895 tokens. The Q/K window remains 16 tokens in both cases. Compare all state, history, Z and recurrent outputs before timing.

To test the second convolution independently, keep the same packed settings, leave `LUMINE_SPLIT_Z` unset and compare an unset `LUMINE_GDN_RIGHT_V` with `1`, `quartet` and `quartet16`. Hold `LUMINE_GDN_RAW_V` and `LUMINE_GDN_FULL_K32` fixed. The Q/K kernel reads the second projection. The recurrence uses those same raw rows together with the preceding three rows to compute V. This removes the intermediate V buffer for the second half. Compare both recurrent outputs, the complete FP32 state, Z and the three saved rows. The `right_v` trace counts `right`, `quartet` or `quartet16` for each call that used this option. A call using both options also counts once under `full_k32.right`.

To compare direct Z schedules on 895- and 896-row frames, set `LUMINE_PACKED_PREFILL=1` and start a fresh process for each of `LUMINE_SPLIT_Z=1` and `LUMINE_SPLIT_Z=k32`. Both use the same first kernel. In the second kernel, `k32` reuses a 32-row activation tile for two adjacent 32-channel products. Compare both BF16 Z halves, the FP32 recurrent state and the saved history bit for bit before measuring full prefill latency.

To test a 32-term step in the first kernel, compare `1` with `k32_front` or `k32` with `k32_both`. Each pair keeps the second kernel fixed. The first kernel reuses each 32-row activation tile across two QKV products and one Z product. The same option works with inline V. Check both values of `LUMINE_GDN_RAW_V` separately.

| `LUMINE_SPLIT_Z` | First kernel depth | Second kernel depth |
|---|---:|---:|
| `1` | 16 | 16 |
| `k32` | 16 | 32 |
| `k32_front` | 32 | 16 |
| `k32_both` | 32 | 32 |
| `k32_right` | 16 | 32 with inline right V |
| `k32_quartet` | 16 | 32 with right V and FP32 shuffles |
| `k32_quartet16` | 16 | 32 with right V and 16-bit shuffles |

To test the final 16 value heads, compare `k32` and `k32_right` with the same `LUMINE_GDN_RAW_V` setting. The latter uses the raw right projection for the four-tap convolution during recurrence. The separate convolution kernel produces only Q and K. At 896 rows this avoids a temporary array of 1,835,008 BF16 values. The history still contains the raw channels from both projections. If the split is eligible but the inline conditions fail, the tail uses ordinary `k32` with materialized V.

To test reuse across four adjacent lanes, compare `k32_right`, `k32_quartet` and `k32_quartet16` with the same inline left setting. All three modes use the same split and fallback conditions. Each group of four lanes handles one channel. Each lane reads one current value and carries it into the next step. Three history values seed the first step. The two quartet modes exchange these values as FP32 or as the original 16-bit words. Both accumulate four products in FP32 and round to BF16 before the SiLU lookup.

At 895 rows, the last two lanes must both compute row 894. Check their tap indices as well as the stored outputs. The last lane has no consumer on that frame, so a mismatch in its taps can escape an output-only check. The source requests 1,841,152 raw samples per right convolution including history, compared with 7,340,032 independent tap reads in `k32_right`. Cache behavior and shuffle costs affect the measured time.

For inline left V alone, set `LUMINE_GDN_RAW_V=1` and `LUMINE_PACKED_PREFILL=1` before startup. Leave `LUMINE_SPLIT_Z` unset. Each four-tap convolution result is rounded to BF16 before the SiLU lookup. At 895 rows the last group duplicates the final row for its unused lane.

To combine inline V with split Z on 895- and 896-row frames, also select a split mode from the table above. Both projections need current packed weights. The first recurrent kernel computes V while projecting the other heads and the first half of Z. The second keeps its original state and history writes, including in `k32_right` mode. If only split Z is eligible, the first kernel reads separately computed V values. Check both new and retained recurrent states on identical frames before comparing timings.

This example combines the depth32 gate, shared Z tiles and joint query projection.

```bash
LUMINE_PACKED_PREFILL=1 LUMINE_PREFILL_GATE=depth32 \
LUMINE_SPLIT_Z=shared LUMINE_QUERY_PANELS=1 \
LUMINE_MODEL_PATH="$HOME/models/Lumine2" bash deploy/macos/start-local.sh
```

At 895 and 896 rows, `compact` avoids storing a second, unnormalized copy of the query in seven attention layers. At 896 rows this removes 49 MiB of writes across the seven layers. The final layer keeps the query separate from the cache update. Longer panels use the existing projection. To measure the effect, compare `1` with `compact` on identical frames and check both caches and scores before comparing times.

The optional `LUMINE_PREFILL_OUTPUT` setting controls the 4,096 by 4,096 attention and recurrent output projections. It works independently of the gate setting. Use the same checkpoint and input recording for every run. Leave it unset for the original projection.

| Setting | How the projection uses 14 full panels |
|---|---|
| `fixed` | Keeps the original product and fixes the row divisor at 14 |
| `depth32` | Accumulates 32 terms at a time and reuses weights across two 32-row products |
| `depth32_rolling` | Also starts reading the next upper activation before finishing the current lower product |
| `rolling_square` | Runs the rolling product on a two-by-two group of neighboring tiles with 128 threads |

These settings apply to the 64-thread input path at 895 and 896 rows. Wide panels, other lengths, queries, feed-forward down projections and unrecognized settings keep the original path. The last 895-row tile has one padded row. Only the first 895 rows reach the output. The projection reads the row count from the source shape, so a two-dimensional shape proxy and split recurrent inputs use the same indexing.

For the feed-forward down projection, set `LUMINE_PREFILL_DOWN=fixed` to keep the original product with a fixed 14-tile grid. Set `LUMINE_PREFILL_DOWN=depth32_rolling` to read 32 terms per step and reuse a single loop body for all three 4,096-term products. Each product starts with zero FP32 accumulators. The kernel adds those partial sums in the original order, converts the result to BF16 and then adds the BF16 residual.

To test a different order of threadgroups, set `LUMINE_PREFILL_DOWN` to `strip1`, `strip4` or `strip8`. Each 64-thread group writes a 128-row by 32-channel block. The groups visit one, four or eight blocks across each row pair and reverse direction at the next pair. They reverse the order of the seven pairs at the next strip. The three schedules reuse the same 32-term product and the same residual addition as `depth32_rolling`. Compare each with `depth32_rolling` to isolate the change in traversal. Performance depends on how the device schedules adjacent groups.

All down options require a narrow 64-thread panel at 895 or 896 rows, a 12,288-channel packed input and a 4,096-channel residual. Leave the option unset to use the existing projection. Unrecognized values, wide panels and other shapes keep the original path. The down and output settings are independent. A recognized down request adds `requested_prefill.down` to the HTTP report. Use `--trace-prefill` separately to check which calls selected the kernel or fell back to `normal`. Disable tracing for timing comparisons.

From `server`, run `python -m unittest discover -s tests -p test_apple_down_panels.py` to check the down projection. The CPU tests cover panel addresses, the two BF16 rounding steps and an input sensitive to addition order within a partial sum. On a supported M5, the device tests compare the specialized kernels against the original. One test puts two unit products after a term of 2²⁴ and cancels the large term in another partial. This makes a difference of two in the FP32 sum visible even after conversion to BF16. The test covers all 496 pairs within 32 positions and another 400 pairs across a 32-term boundary.

### Transposed gate and down projection

Use a fresh process with `LUMINE_PREFILL_MLP=transpose` or `LUMINE_PREFILL_MLP=transpose_rolling`. Leave `LUMINE_PREFILL_GATE` and `LUMINE_PREFILL_DOWN` unset. Any nonempty value in either of those variables, including an unknown value, disables the pair. Both modes require a narrow BF16 panel of 895 or 896 rows. The row count and threadgroup checks select the two kernels together.

Both modes multiply the original gate and up weights by the transposed input in 32-term steps. The rolling variant begins loading the next input while the second row group still uses the current weights. Each result retains the transposed order inside a 16-by-16 fragment. Rounding, the SiLU lookup and the product happen in that order. Only the paired down kernel reads this buffer. Its left operand descriptor consumes the transposed fragments directly. It adds the three 4,096-term FP32 partial sums in order, rounds to BF16 and adds the residual.

For the same panel sizes, `LUMINE_PREFILL_MLP=feed2` and `LUMINE_PREFILL_MLP=feed4` let the tensor operator handle all 4,096 features in a single call per matrix. The residual and RMS kernel writes contiguous normalized rows, duplicating the last input row for padding at length 895. The gate processes 64 tokens with two SIMD groups for 32 channels or four groups for 64 channels. Both layouts feed the same transposed down projection. These two modes require fused residual normalization. Without it, the entire pair falls back to the original layout. The cooperative tensor element order depends on the device and compiler. Validate on the target machine before timing.

The `rows2` and `rows4` modes retain contiguous rows for both projections. Gate and up each multiply 64 token rows by 32 or 64 channels of weights. The 896-by-12,288 activation feeds the down kernel directly. Down reads the three 4,096-term slices at their original row stride and adds the FP32 results in order. At length 895 the final row stays within the private intermediate buffers. These modes have the same input and fallback requirements as `feed2` and `feed4`.

The `rows_wide` and `rows_high` settings double the number of gate results per thread. A group covers 64 tokens by 128 channels or 128 tokens by 64 channels. Both use the `rows4` down projection. The `rows_wide_keys` and `rows_high_keys` variants keep the BF16 gate indices and reuse the FP32 accumulator for the up product. All four use 1,344 groups of 128 threads for the gate. Only the gate grid changes. The activation still contains 896 rows of 12,288 elements.

The `slab64` and `slab64_shared` settings use the standard packed input. Both group 64 adjacent gate channels in each 64-row tile and keep three separate FP32 sums of 4,096 products. Two SIMD groups compute adjacent 32-column blocks of the down projection. In `slab64` each group reads directly from the gate output. In `slab64_shared` they share a load through two alternating 8 KiB buffers. Compare the two settings against the default and one another. The shared version trades fewer loads for additional synchronization.

The three exchange settings reuse the same gate output. Each SIMD group keeps one half of the activation slice in registers and reads the other half from the neighboring group through shared memory. Each lane overwrites only the slots it read on the previous iteration. The kernel completes each FP32 partial at exactly 4,096 products, including when the boundary falls inside a slice.

| Setting | Channels per exchange | Shared storage | Barriers per group |
|---|---:|---:|---:|
| `exchange64` | 64 | 8 KiB | 192 |
| `exchange96` | 96 | 12 KiB | 128 |
| `exchange128` | 128 | 16 KiB | 96 |

For a diagnostic loopback replay, add `--require-mlp` and supply a baseline through `--reference`. The diagnostic checks for 32 matching gate and down calls on each full active panel. Gate uses 128 threads (64 for `feed2`, `rows2`, `slab64`, `slab64_shared` and all three exchange settings). Down uses 64 threads (128 for `rows4` and all four larger gates). It fails if the replay has no eligible length or falls back on any of those panels. The counter records graph construction. MLX can discard the last layer’s unused result when only the cache is requested. Use a separate replay with tracing disabled to measure latency.

Compare against `LUMINE_PREFILL_GATE=rolling_square` with `LUMINE_PREFILL_DOWN=depth32_rolling` and the paired setting unset. Also compare against the default with all three variables unset. Keep input frames and history identical across runs.

### Verify kernel selection

The HTTP replay report records the recognized settings in `requested_prefill`. This field describes the request. An unsupported input or a missing cache can still select the original kernel. Check `runtime.packed_prefill` for cache availability.

For a diagnostic replay, add `--trace-prefill` to the loopback command. Each turn lists the synchronous language calls under `prefill_calls`. Each entry gives the number of rows, gate and output projection choices with their threadgroup sizes, split-Z front and split-Z tail. The output count excludes queries and down projections. For example, `rolling_square/128` identifies a 128-thread rolling square. A `pipeline/256` entry instead identifies the wide fallback. A `k32` tail can appear when the requested inline value convolution is ineligible. Empty counts mean the corresponding graph calls were absent.

To verify a joint schedule, start a fresh process with `LUMINE_PACKED_PREFILL=1` and `LUMINE_GDN_JOINT` set to a mode in the table. Unset `LUMINE_SPLIT_Z` completely, including a value of `0`, and leave the inline V overrides unset. Add `--require-joint` for a diagnostic pass. It enables tracing and requires at least one 895- or 896-row panel. Every such panel must show 23 joint calls with the selected mode. The first recurrent layer retains the image path. When `LUMINE_GDN_FULL_K32=1`, the check also requires 23 K32 projections of Z. The summary reports the number of verified panels in `joint_panels`. Repeat the replay without tracing for latency measurements.

These counts cover successful lazy graph construction. They can include work skipped during evaluation, such as the last feed-forward layer. They exclude background preparation. The wrappers affect timing, so use a separate run without tracing to measure latency. The comparison script rejects traced reports. You can still use `--reference` on the diagnostic run to check output agreement.

For a control run, keep `LUMINE_PACKED_PREFILL=1` and omit the other schedule settings. Use the same frozen checkpoint, recorded inputs, cache settings and warmup for each run. Compare the output scores and cache contents before comparing latency. Measure both panel lengths and report the median and 95th percentile separately. Concurrent GPU workloads can change the ranking.

### When preparation helps

In a two-frame Instant session, the next prompt reuses the current image and the reply just generated. A history slide changes the context of that image, so recurrent state has to be recomputed. With `--prepare-next-frame`, the model can do this after the reply is sent, while the client is waiting. A rapid follow-up request can cancel pending work. Once work has started, the next request waits on the same model thread. An immediate capture loop may leave too little time to benefit. There is no automatic delay in the client.

On the supported 720p layout, the service builds a private branch from the cached system text, retained visual features and known assistant tokens. It checks the rendered prefix, observation identity, total length and image grid before using that branch. The new frame is always processed from the received image. Incompatible prompts, reasoning sessions and other window sizes retain their ordinary scheduling. Reset clears prepared state and can start a fresh system prefix.

After a rapid request, the server gives the client 16 ms to submit another frame before starting optional preparation. After an idle interval it can start immediately. If preparation is already running, a single image worker can decode the current session’s JPEG in parallel. The model worker still validates the session, index and replay status before consuming the result.

The response header `X-Evaluation-Timing` separates computation from waiting.

| Measurement | Meaning |
| --- | --- |
| `prepare_ms` | Time already spent building a successfully reused branch, including time that overlapped the client delay |
| `prepared_tokens` | Rows processed in that branch beyond the system prompt |
| `queue_ms` | Time that this request waited for the model worker |
| `image_decode_ms` | Elapsed time spent decoding this JPEG, which may overlap preparation |
| `image_wait_ms` | Time spent on the model thread obtaining the decoded frame, including any outstanding decode work |
| `prefill_ms` | Language prefill still needed on this request, after vision and before action decoding |
| `decode_ms` | Time spent generating the reply |

Use the HTTP benchmark for latency. `wall_ms` spans JPEG encoding through parsing all six action slices, including the worker wait. `interreply_ms` also includes the client delay. For language work, add `prepare_ms` to `prefill_ms` per turn. Adding the queue again would double-count the interval where the client waited for preparation to finish.

### Reproduce the local service test

Set `BASELINE`, `MODEL` and `FRAMES` to a baseline checkout, a local checkpoint and a directory of numbered 1280 × 720 PNGs. The default segment runs from `085.png` through `110.png`. This test uses an ephemeral loopback service with the normal client. Run from the optimized checkout and use new output filenames for each comparison.

```bash
python_bin=deploy/macos/.venv/bin/python
for gap in 0 200; do
    "$python_bin" experiment/benchmark_apple_loopback.py --root "$BASELINE" \
        --model-path "$MODEL" --frames-dir "$FRAMES" --gap-ms "$gap" \
        --output "baseline-$gap.json"
    "$python_bin" experiment/benchmark_apple_loopback.py --prepare-next-frame \
        --model-path "$MODEL" --frames-dir "$FRAMES" --gap-ms "$gap" \
        --reference "baseline-$gap.json" --output "optimized-$gap.json"
done
```

The test checks every JPEG, response, sampled token sequence, parsed action batch and block of compact verifier scores. Timing summaries exclude the first two observations. For longer recordings, use the same `--offset`, `--frames` and `--seed` for each command.

For the 200 ms language target, divide `summary.prefill.under_200_ms` by `summary.slides`. Only requests strictly below 200 ms count. The `prefill_with_queue` and `prefill_with_preparation` summaries apply the same test after adding worker wait and earlier work, respectively. The top-level `over_200_ms` measures the full HTTP response. When the GPU is shared with another workload, repeat the replay after that workload finishes before comparing builds.

For a shared Mac, add `--gpu-accounting` to both commands. The benchmark reads GPU counters just before the first frame and after the last reply. The interval includes warmup and client delays. No sampling runs between frames.

Check `summary.gpu_accounting.other_gpu_ms_per_second` for activity from other processes, including the display compositor. Compare runs with similar gaps and background activity. GPU time can overlap across clients, so this rate can exceed 1,000 and cannot be subtracted from prefill latency. The report omits app names and process IDs. Clients that appear, disappear or reset their counters are excluded and counted in `unmatched_clients`. If the Mac does not expose usable counters for the replay, `gpu_accounting` is `null`.

### Compare saved runs frame by frame

The offline comparison checks both HTTP reports for the same client delay, inputs, replies, sampled tokens, action slices and verifier scores. It checks the two startup frames before excluding them from the latency statistics. It needs no GPU or model weights.

```bash
"$python_bin" experiment/compare_apple_prefill.py baseline-200.json optimized-200.json
```

`median_delta_ms` is the median of the candidate time minus the reference time for each frame. A negative value means the candidate was faster on the median pair. `gained_under_200_ms` counts frames that crossed below 200 ms. `lost_under_200_ms` counts crossings in the opposite direction. The report shows active prefill, active prefill plus worker wait, and active prefill plus preparation separately.

Use `by_rows` to check whether the two runs processed the same number of new rows. Missing queue measurements leave that comparison empty for the affected group. Check both GPU activity rates before attributing a timing change to the code. A different background workload can affect even a perfectly matched sequence.

### Check how many frames meet the 200 ms target

```bash
"$python_bin" experiment/compare_apple_prefill.py baseline-200.json optimized-200.json --budget
```

The optional `budget_200_ms` section gives the smallest uniform time saving that would bring 90%, 95% or all of the recorded slides below 200 ms. It reports each run separately, both overall and by row count. These figures describe the recorded times. An optimization can affect different frames by different amounts.

For 138 slides, 95% requires 132 successes. If the 132nd fastest slide took 204.268 ms, the required saving is 4.269 ms. A saving of 4.268 ms would leave that slide at exactly 200 ms. The calculation uses actual frame counts at microsecond precision, so subtracting 200 ms from an interpolated p95 can give a different answer.

The fixed-queue estimate keeps the recorded wait unchanged. The optional
`optimistic_shared_saving_ms` estimate asks how much faster each stage would
need to run if the same change sped up both active prefill and preparation.
It assumes that every millisecond saved in preparation reduces the wait by
one millisecond, capped by the recorded preparation and queue durations.
Active prefill can fall to zero. Each slide gets its own calculation before
the results are sorted.

For example, 204.320 ms of prefill and a 1.891 ms queue require 4.321 ms of
savings per stage if preparation accounts for the whole wait. Saving the
first 1.891 ms in both stages clears the queue. The remaining 2.430 ms must
come from active prefill. Other causes of queueing or a longer wait for image
decoding can reduce the benefit in a live session.

The shared estimate is `null` when a group lacks preparation or queue data.
An individual percentage is `null` if too much wait would remain even after
removing all prefill and preparation time. Recheck improvements by replaying
both configurations at the same frame interval.

`prefill_saving_ms` covers active prefill. `prefill_with_queue_saving_ms` includes the wait for the worker. `lost_to_queue` counts slides that met the target on active time alone and missed it once that wait was included. If any queue timing is missing, the two queue fields are `null` for the affected run and group.

### Measuring preparation by active row count

Each entry in `summary.prefill_by_rows` groups requests by the number of new rows on arrival. Its `preparation` field summarizes only requests that reused prepared history. It reports the number of prepared slides, the range of history rows, timing in milliseconds and the count where preparation took longer than that request’s actual client delay (`over_gap`). It is `null` when no request in the group reused preparation. The worker can finish during JPEG encoding, so use `queue` to measure how long the request actually waited.

A 140-frame M5 Max replay of `18c16cd` used the original BF16 weights, both optional caches and a 200 ms client delay. After two startup frames, the median active prefill was 199.875 ms and p95 was 204.101 ms. Other GPU clients recorded 20.442 ms per second across the run. All replies, sampled tokens, action batches and 1,824,950 verifier scores matched the reference.

| Active rows | History rows | Median preparation (ms) | Longer than client delay | Median active prefill (ms) | Under 200 ms | Under 200 ms with queue |
|---:|---:|---:|---:|---:|---:|---:|
| 895 | 896 | 198.201 | 2/79 | 199.514 | 48/79 | 48/79 |
| 896 | 897–910 | 203.605 | 59/59 | 200.017 | 29/59 | 16/59 |

The median including worker wait was 200.086 ms. The final 57 requests all had 896 active rows, so the two groups also differ in scene content and timing within the run. Repeat comparisons on the same sequence under similar load.

### Recovering after a slow prefill on the M5 Max

A prefill over 240 ms per image switches the scheduler to wider threadgroups. Previously, the scheduler could stay there indefinitely if times settled between 225 and 240 ms. After four 895- or 896-row calls in that band, it now tries the usual groups on the next call. If that call is still too slow, the wait doubles up to 32 qualifying calls. A time below 225 ms still restores the usual groups immediately. The retry uses a real request and adds no model evaluations. Each SIMD group computes the same tile in the same order.

We compared against `0746b1e` while the display shared the GPU. For the recovery test, both sessions started with wide groups just before preparing frame three. All subsequent decisions used actual measured durations. The normal test allowed the scheduler to choose from the start. Both tests used 140 distinct 720p images, the original BF16 weights, Instant mode, two-frame history, advance preparation, compact decode and packed prefill.

| Start and measurement | Earlier median | New median | Median paired saving | 95% interval | Faster frames |
|---|---:|---:|---:|---:|---:|
| Wide, Prefill on arrival | 233.396 | 226.845 | 6.683 | 6.361 to 6.992 | 136/138 |
| Wide, Preparation plus prefill | 466.285 | 453.599 | 11.885 | 11.192 to 12.607 | 138/138 |
| Wide, In-process call, prepared | 366.990 | 360.181 | 6.681 | 6.306 to 7.300 | 135/138 |
| Normal, Prefill on arrival | 226.902 | 226.951 | 0.007 | -0.310 to 0.307 | 69/138 |
| Normal, Preparation plus prefill | 454.052 | 453.902 | 0.100 | -0.152 to 0.341 | 71/138 |
| Normal, In-process call, prepared | 360.554 | 360.165 | 0.351 | -0.126 to 0.632 | 78/138 |

Times are milliseconds. The in-process call includes image processing, vision, prefill, decoding and action parsing. It excludes preparation and HTTP transport. Each test alternated which build ran first per frame, then reversed the order on a second pass. We averaged each build’s two times for each of the 138 requests after history setup. Savings are the median of paired differences. The 95% intervals resample blocks of six frames. Under this display load, neither build finished an active prefill in under 200 ms. The ordinary start showed no clear speed change.

All four passes matched the reference replies, sampled tokens, action batches and 1,824,950 verifier scores per pass. A separate 140-frame replay starting wide matched all 26,661,371,904 cache and projection values bit for bit.

### BF16 recurrent cache writes on the M5 Max

For 895–912 input rows with prepacked Z weights, the Z projection now also assembles the recurrent cache. Extra threadgroups copy the first 16 heads of the FP32 state and interleave the last three Q, K and V rows for the next convolution. The recurrence writes the remaining 16 heads directly into the second half of the state. This removes a temporary copy without changing the order of any reductions. The first layer retains its image projections. Two-image windows and calls with stale or missing Z tiles keep the regular cache update.

The comparison with `49240ed` used 140 distinct 720p images, the original BF16 weights, Instant mode, two-frame history and both the compact decode and packed prefill caches. With preparation, the previous image was processed before arrival. The two-image run started both images on arrival. The in-process call includes image processing, vision, active language prefill, decoding and action parsing. It excludes advance preparation and HTTP transport.

| Measurement | Earlier median | New median | Median paired saving | 95% interval | Faster frames |
|---|---:|---:|---:|---:|---:|
| Prefill on arrival | 200.6188 | 200.5312 | 0.1123 | 0.0562 to 0.1575 | 90/138 |
| Arrival, 895 rows | 200.5975 | 200.5375 | 0.1415 | 0.0295 to 0.1980 | 51/79 |
| Arrival, 896 rows | 200.6320 | 200.5165 | 0.0820 | 0.0470 to 0.1470 | 39/59 |
| Preparation | 199.8981 | 199.6366 | 0.1492 | 0.1142 to 0.1962 | 95/138 |
| Preparation plus prefill | 400.6994 | 400.4865 | 0.2874 | 0.1978 to 0.3279 | 103/138 |
| In-process call, prepared | 322.8049 | 322.3320 | -0.0703 | -0.2686 to 0.1573 | 67/138 |
| Two-image prefill | 399.6990 | 399.8768 | 0.0950 | -0.0260 to 0.2495 | 78/138 |
| In-process call, both images | 520.9398 | 521.4356 | 0.0638 | -0.2077 to 0.2107 | 71/138 |

All times are milliseconds. Each workload ran twice, alternating which build ran first on each frame and reversing that order in the second pass. The table averages each build’s two times per frame and reports the median over all 138 requests after history setup. Savings use within-frame differences. Intervals resample blocks of six frames.

Each pass reproduced all 140 replies, sampled tokens, action batches and 1,824,950 verifier scores. Independent replays matched 26,661,371,904 cache and projection values with preparation and 19,878,756,352 without, bit for bit. A separate GPU test covered all 36 lengths from 895–912 and 1,791–1,808 rows with both empty and populated caches. It checked each combination of current and stale QKV and Z tiles. All 72 combined writes and 216 fallback cases matched the reference.

### Paired BF16 query heads on the M5 Max

For packed queries of 895–912 rows and gated queries of 1,791–1,808 rows, each threadgroup works on two query heads that read the same keys and values. The dispatch grid places the longest causal spans first. The two channel halves still accumulate separately and combine in FP32. The order of keys within a query stays the same. A separate check covered all 36 supported lengths, all 32 final key positions within a tile and two cache layouts after rollback. The 2,304 outputs matched the unpaired path bit for bit.

The comparison with `62f052c` used 140 distinct 720p images, the original BF16 weights, Instant mode, two-frame history and both the compact decode and packed prefill caches. With preparation, the previous image was processed before arrival. The two-image run started both images on arrival. The in-process call includes image processing, vision, active language prefill, decoding and action parsing. It excludes advance preparation and HTTP transport.

| Measurement | Earlier median | New median | Median paired saving | 95% interval | Faster frames |
|---|---:|---:|---:|---:|---:|
| Prefill on arrival | 200.6512 | 200.4948 | 0.1180 | 0.0840 to 0.1755 | 108/138 |
| Arrival, 895 rows | 200.6455 | 200.5050 | 0.1165 | 0.0670 to 0.2070 | 63/79 |
| Arrival, 896 rows | 200.6570 | 200.4780 | 0.1210 | 0.0700 to 0.1765 | 45/59 |
| Preparation | 199.7296 | 199.5892 | 0.0617 | 0.0260 to 0.1199 | 86/138 |
| Preparation plus prefill | 400.4928 | 400.1880 | 0.2243 | 0.1563 to 0.3239 | 99/138 |
| In-process call, prepared | 321.1543 | 320.7655 | 0.0705 | -0.1947 to 0.3656 | 72/138 |
| Two-image prefill | 400.1740 | 399.5540 | 0.3328 | 0.1720 to 0.4395 | 97/138 |
| In-process call, both images | 521.0087 | 519.9647 | 0.3739 | 0.0544 to 0.5930 | 83/138 |

All times are milliseconds. Each workload ran twice, alternating which build ran first on each frame and reversing that order in the second pass. The table averages each build’s two times per frame and reports the median over all 138 requests after history setup. Savings use within-frame differences. Intervals resample blocks of six frames.

Each pass reproduced all 140 replies, sampled tokens, action batches and 1,824,950 verifier scores. Independent replays matched 26,661,371,904 cache and projection values with preparation and 19,878,756,352 without, bit for bit.

### Tiled BF16 prefill on the M5 Max

Building the optional cache took 37.0 ms in one local startup, including the memory check. Unpacking the 46 buffers reproduced all 771,751,936 BF16 values bit for bit.

The following replays compared the cache-enabled build with `f6e8dbc`. Both builds used the original BF16 checkpoint, compact decode, Instant mode, a two-frame history and the same 140 distinct 720p images. The prepared run completed the previous image before the next arrival. The other run processed both images on arrival. The full call includes JPEG processing, vision, active language prefill, decoding and action parsing. Preparation and HTTP transport are outside that call.

| Measurement | Earlier median | New median | Median paired saving | 95% interval | Faster frames |
|---|---:|---:|---:|---:|---:|
| Prefill on arrival | 200.6478 | 200.3850 | 0.2945 | 0.1870 to 0.3673 | 106/138 |
| Arrival, 895 rows | 200.6720 | 200.4535 | 0.2440 | 0.1300 to 0.2980 | 55/79 |
| Arrival, 896 rows | 200.5680 | 200.3170 | 0.3675 | 0.1990 to 0.4130 | 51/59 |
| Preparation | 204.0022 | 203.6030 | 0.2715 | 0.1638 to 0.3499 | 97/138 |
| Preparation plus prefill | 404.5301 | 403.8823 | 0.5275 | 0.3728 to 0.6370 | 107/138 |
| In-process call, prepared | 332.5019 | 330.4040 | 0.1456 | -0.0571 to 0.4801 | 77/138 |
| Two-image prefill | 400.0198 | 399.2160 | 0.7763 | 0.6520 to 0.8813 | 120/138 |
| In-process call, both images | 519.3591 | 518.6979 | 0.6712 | 0.4726 to 0.8401 | 95/138 |

All times are milliseconds. Each workload ran twice, alternating which build went first on successive frames and reversing that order on the second pass. Each frame's two times per build were averaged before taking medians. Savings are the within-frame differences. Intervals resample blocks of six frames. Timing excludes the two initial frames and retains all 138 rolling requests.

Each pass matched all 140 reference responses, sampled token sequences, action batches and 1,824,950 verifier scores. Separate state audits compared 26,661,371,904 cache and projection values with preparation and 19,878,756,352 without. All matched bit for bit.

Both prefill comparisons favored the cache. The full-call interval includes zero with preparation. Other GPU use varied during the runs. These relative measurements do not establish a 200 ms latency guarantee. Device checks also covered every length from 895 through 912 and from 1,791 through 1,808 with and without existing recurrent state.

### BF16 prefill without a prepared prefix

When requests arrive back to back, the server can have both images left to process. For 1,791–1,808 rows the split gated delta layers can now consume the normalized input panel for both halves of QKV and for the Z projection. With BF16 gate parameters they also compute the two gates in the first projection. The server keeps normalized rows when it needs them for the next frame. This optimization leaves the 895–896 rows used after successful preparation on the existing path.

The M5 Max comparison used the original BF16 checkpoint with the compact decode cache, two-frame history and 140 different 720p images. Each session processed both images after arrival, with the system text already cached. The two builds took turns running first on each image. A second pass reversed the order for every image. All times are in milliseconds.

| Measurement | Earlier median | New median | Median paired saving | 95% interval | Faster frames |
|---|---:|---:|---:|---:|---:|
| All rolling prompts | 406.3005 | 405.7795 | 0.3630 | 0.1827 to 0.5045 | 89/138 |
| 1,791 rows | 405.6150 | 404.9980 | 0.5055 | 0.3550 to 0.7005 | 56/79 |
| 1,793–1,806 rows | 415.1755 | 415.1980 | 0.1350 | -0.1860 to 0.3775 | 33/59 |
| Full call, all rolling prompts | 526.4243 | 526.2494 | 0.2577 | -0.0519 to 0.5658 | 78/138 |

The clearest gain was at 1,791 rows. For the longer prompts and the full call across all prompts, the interval includes zero.

The comparison averages each frame's times over both passes before computing medians. Paired savings use the difference from `d362270` on the same frame. The intervals resample blocks of six consecutive observations within each group. The first two frames established history. Full calls include JPEG encoding through response parsing in the same process. Other GPU activity varied during the runs.

Both passes matched all 140 reference replies, sampled token sequences, action batches and 1,824,950 verification scores. A separate replay matched all 19,878,756,352 compared cache and projection values. Device checks covered each length from 895 through 912 and 1,791 through 1,808 with both empty and populated recurrent state.

### Reusing the system tokens during BF16 preparation

The private preparation pass can reuse the system tokens up to the first image marker. It renders the template again and tokenizes the part starting at the first image. The next request still encodes the entire prompt. Before using the staged cache, the server verifies the prefix token IDs, retained observation, grid dimensions and prompt length. Reusing the remaining text embeddings and rotary positions also requires the exact remaining token IDs and image offset.

On an M5 Max, the median time to render and tokenize the tentative prompt fell from 1.067 ms to 0.226 ms over 34 changing frames. The following comparison used 140 distinct 720p observations, the original BF16 checkpoint, two-frame Instant history and the compact decode cache. Each of two sessions saw the same frames. The sessions alternated which ran first and a second pass reversed that order on every frame. These in-process measurements exclude the first two observations, the client delay and HTTP transport.

| Stage | Median paired saving | 95% interval | Faster frames |
|---|---:|---:|---:|
| Preparation | 0.785 ms | 0.706 to 0.971 ms | 125/138 |
| Prefill on arrival | −0.045 ms | −0.181 to 0.151 ms | 64/138 |
| Preparation plus prefill | 0.749 ms | 0.590 to 0.923 ms | 110/138 |

The figures use the difference from `def5de4`, averaged over the two orders for each frame before taking the median. Intervals resample circular blocks of six consecutive frames. The measurable benefit was in preparation. This can reduce waiting when the next image arrives before preparation finishes.

Both orders matched all 140 replies, sampled token sequences, parsed action batches and 1,824,950 verifier scores. An independent state comparison matched 26,661,371,904 cache and projection values. Another 22 BF16 turns matched 11,157,880 scores, covering the English prompt, reasoning mode, a smaller image, disabled drafts and a smaller prefill chunk. Another 66 BF16 turns matched 870,675 verifier scores across repeated frames, one-pixel changes, rejected drafts, resets and changes to prompts and sampling. These checks cover the tested inputs.

### Repeating the BF16 prefill measurement

The M5 Max ran the same 140 different 720p frames through local HTTP with two-frame history, the original BF16 checkpoint and the compact decode cache. The client waited 200 ms after each parsed reply. All 138 requests after startup used a prepared prefix. Timings are in milliseconds.

| Replay | Active p50 | Active p95 | Active under 200 ms | With queue p50 | Preparation plus active p50 | Response p50 |
|---|---:|---:|---:|---:|---:|---:|
| Earlier run | 200.725 | 201.328 | 0/138 | 201.266 | 402.887 | 327.386 |
| Repeat 1 | 199.817 | 232.837 | 81/138 | 201.477 | 404.624 | 376.610 |
| Repeat 2 | 199.634 | 232.403 | 99/138 | 199.713 | 399.053 | 321.209 |

All three runs used the same inference code from `bc75e7c`. Median GPU activity from other processes fell from about 4.1% to 0.2% on both repeats, with occasional spikes. The medians crossed the target while the slowest requests got slower. These runs show how much conditions matter near the threshold. No time was subtracted for other GPU work.

Active prefill starts after vision and ends before decoding. Preparation processes the known part of the next prompt between requests. It can delay the worker if the next frame arrives before it finishes. Including worker wait, 41 and 79 requests respectively came in under 200 ms on the two repeats. Each replay matched all 140 reference replies, sampled token sequences, action batches and 1,824,950 verifier scores.

Use `summary.prefill_by_rows` to check the effect of prompt length. It groups requests by input tokens minus cached prefix tokens. A fully cached request has zero new rows. The breakdown is unavailable if any rolling request lacks the token counts. Repeat 2 had 78 of 79 requests under 200 ms at 895 rows and 21 of 59 at 896 rows. The two lengths occurred at different times during the replay, so that comparison also includes changes in load.

### Preparing the first projection at `bc75e7c`

For a matching two-frame prefix, the host can build the first BF16 projection graph while the vision encoder runs. Its GPU work starts after the vision fence and the start of the prefill timer. A separate change uses 48-row panels for preparation lengths of 897 through 912 tokens. The original checkpoint, inputs, reductions and sampling settings are unchanged.

The M5 Max replay used the compact decode cache, 140 different 720p frames over local HTTP and a 200 ms wait after each reply. The first two requests established history. Each row shows milliseconds for the 138 remaining requests. Sums are calculated per request before taking percentiles.

| HTTP replay | Previous `1fe6584` p50 | New p50 | New p95 |
|---|---:|---:|---:|
| Prefill on arrival | 201.04 | 200.76 | 201.75 |
| Queue plus prefill | 201.62 | 201.62 | 204.33 |
| Preparation plus prefill | 402.69 | 403.32 | 407.17 |
| Response through parsing | 327.82 | 330.99 | 500.54 |

The shortest prefill took 200.045 ms. None of the 138 rolling requests finished prefill in less than 200 ms. Background GPU use was light. Preparation can run past the client’s wait and delay the next response.

Two separate in-process replays tested both revisions on each frame, alternating which revision ran first and reversing the order in the second replay. Averaging the two orders for each frame gave faster prefill on 112 of 138 frames, with a median saving of 0.25 ms on arrival and 0.57 ms including preparation.

All 140 HTTP replies, token sequences, action batches and 1,824,950 verifier scores matched the original reference. The cache comparison against `1fe6584` also matched all 64 active tensors and eight KV offsets after preparation and before and after decoding, along with retained image projections, rotary positions and both sampler states.

### Joint projections and prepared text at `1fe6584`

The BF16 path now projects queries, gates, keys and values in one dispatch for the first seven full-attention layers. The last layer can still skip its query projection when only the cache is needed. The recurrent layers compute the two thin gates with the first half of QKV. The MLP keeps the three original 4,096-term FP32 sums. A prepared arrival reuses text embeddings and rotary positions only after checking the prompt, image layout and history.

On the M5 Max the original BF16 checkpoint with the compact decode cache processed 140 different 720p frames over local HTTP. The client waited 200 ms after each reply. The first two frames established history. All 138 rolling requests used a prepared prefix. Times are in milliseconds. Each sum is calculated per request before taking percentiles.

| HTTP replay | Previous `2961707` p50 | Joint projections p50 | Joint projections p95 |
|---|---:|---:|---:|
| Prefill on arrival | 202.38 | 201.04 | 201.87 |
| Queue plus prefill | 203.56 | 201.62 | 205.09 |
| Preparation plus prefill | 406.46 | 402.69 | 407.68 |
| Response through parsing | 331.91 | 327.82 | 504.76 |

The fastest prefill was 200.46 ms. None of the 138 rolling requests finished prefill under 200 ms. Preparation runs between requests and can still delay the next one. This test used recorded frames with light background GPU use.

Two in-process comparisons alternated which version ran first, reversing that order in the second run. The new build finished prefill sooner in 275 of 276 comparisons. Averaging the two orders for each frame gave a median saving of 1.48 ms on arrival and 1.85 ms including preparation. The two arrival lengths, 895 and 896 tokens, both improved.

All 140 HTTP replies, generated tokens, action batches and 1,824,950 verifier scores matched the original reference. A separate comparison with `2961707` matched the live bits of all 64 cache tensors and the eight KV offsets at the prepared prefix and before and after decoding. The rotary positions, retained image projections and both sampler states also matched.

### Adaptive BF16 prefill at `2961707`

On the M5 Max, smaller threadgroups helped when the GPU was lightly loaded. Wider groups had helped during an earlier run with a second GPU workload. The BF16 two-frame path now starts with 64 or 128 threads per group. It switches to 256 after a language call exceeds 240 ms per image and returns to smaller groups below 225 ms. A direct two-image call counts as two images. Session reset clears the choice. The scheduler measures its own calls and keeps each SIMD group's products and reduction order unchanged.

The original BF16 checkpoint ran on the same 140 distinct 720p frames with the compact decode cache enabled. The HTTP client waited 200 ms between replies and requests. The first two frames filled the history, then all 138 rolling requests used their prepared branch. The numbers are milliseconds. Each combined timing is computed per request before taking percentiles.

| HTTP replay | Fixed groups at `4fe66ad` p50 | Adaptive groups p50 | Adaptive groups p95 |
|---|---:|---:|---:|
| Prefill on arrival | 206.76 | 202.38 | 203.64 |
| Queue plus prefill | 209.87 | 203.56 | 205.99 |
| Preparation plus prefill | 413.65 | 406.46 | 408.70 |
| Response through parsing | 335.94 | 331.91 | 503.67 |

Neither replay had a rolling request with prefill below 200 ms. Both matched the original reference on all JPEGs, replies, token sequences, action batches and 1,824,950 verifier scores. These measurements cover recorded inputs under light background load. They do not predict latency with a game sharing the GPU.

A separate in-process comparison alternated which session ran first on each frame. Adaptive prefill finished sooner on all 138 rolling frames, saving a median 4.11 ms on arrival and 7.01 ms including preparation. The savings are paired by frame. An untimed comparison checked all 64 live cache tensors and eight KV offsets at each prepared prefix and before and after decoding. Rotary positions, retained image projections and the states of both samplers also matched.

### M5 Max latency at `3c2fdce`

The same 128 GB M5 Max ran `c72750d` and `3c2fdce` with MLX 0.32.5 and mlx-vlm 0.8.2. The optimized BF16 runs enabled `LUMINE_COMPACT_DECODE=1`. The affine runs used the existing 8-bit checkpoint. Both models used Instant mode, two frames of history, 1280 × 720 images at JPEG quality 95, seed 42, 16 draft tokens, a 1,024-token prefill chunk, temperature 1 and top-p 0.99.

Each run used the same 140 distinct frames. The first two requests fill the history. Times in milliseconds below cover the remaining 138. Total prefill adds preparation and on-request prefill per frame before taking the median. Response includes JPEG encoding through action parsing and excludes any deliberate client delay.

| Checkpoint | Request schedule | Median prefill on request, before → after | Median total prefill, after | Median response, before → after | Response p95, after |
|---|---|---:|---:|---:|---:|
| Original BF16 | Direct model call | 496.8 → 421.9 | 421.9 | 711.5 → 647.7 | 795.9 |
| Original BF16 | Back-to-back HTTP | 488.4 → 412.4 | 412.4 | 701.9 → 535.7 | 769.1 |
| Original BF16 | HTTP with a 200 ms gap | 502.1 → 207.1 | 412.8 | 734.8 → 330.6 | 747.9 |
| Affine 8-bit | Direct model call | 471.4 → 424.8 | 424.8 | 657.2 → 539.8 | 682.1 |
| Affine 8-bit | Back-to-back HTTP | 482.1 → 418.3 | 418.3 | 676.5 → 528.8 | 678.2 |
| Affine 8-bit | HTTP with a 200 ms gap | 477.8 → 265.0 | 529.9 | 686.3 → 470.9 | 678.8 |

With a 200 ms gap, every rolling request used a prepared branch. The median preparation time was 205.5 ms for BF16 and 264.5 ms for 8-bit. Adding the worker wait to on-request prefill gave 210.1 ms for BF16 and 327.3 ms for 8-bit. Median time between replies was 530.6 ms for BF16 and 671.0 ms for 8-bit. The service prepared no branches in the back-to-back test.

Neither checkpoint reached the 200 ms prefill goal on any of the 138 rolling requests with a gap. A separate BF16 run of the same length measured 208.2 ms median on-request prefill, 216.2 ms including worker wait, 419.0 ms total prefill and 363.8 ms median response with a p95 of 588.6 ms. GPU activity varied across these runs.

Every comparison matched all 140 JPEGs, sampled token sequences, parsed action batches and verifier scores (1,824,950 scores per BF16 run and 1,626,875 per affine run). The HTTP runs also matched the response contents. The checks cover recorded inputs and do not establish equal behavior on every scene.

To reproduce, add `--offset 0 --frames 140 --seed 42` to each command above and set the BF16 cache option only for the optimized BF16 runs. For direct calls use `experiment/benchmark_apple_replay.py` with the same frame and model arguments, omitting the HTTP options.

In the 8-bit run with a gap, median total prefill rose from 477.8 to 529.9 ms even though the reply arrived sooner. The optimized BF16 and 8-bit runs recorded roughly 10.5% and 25.3% concurrent GPU time for other clients, respectively. No corresponding load measurement is available for the original runs. For a closer comparison of the schedules under changing load, see the interleaved test below.

### Interleaved prefill and cache checks at `8aae93d`

The 8-bit path can reuse first-layer image projections when the retained features and projection weights are identical. The BF16 and 8-bit paths check the saved shapes and data types before reuse. Convolution and the recurrent update still run against the new context.

Three independent sessions shared one loaded checkpoint and JPEG decoder. The test rotated the original backend from `c72750d` and the updated backend with and without preparation. Each of the six orders ran 23 times in the 138 rolling frames. Preparation completed before the active call. Times are medians in milliseconds. The cache comparisons add time outside prefill, so use the HTTP test above for response latency.

| Checkpoint | Original prefill | Direct prefill | Active after preparation | Preparation + active | Paired extra work vs. direct |
|---|---:|---:|---:|---:|---:|
| Original BF16 | 660.5 | 513.8 | 273.7 | 551.7 | 29.9 |
| Affine 8-bit | 627.5 | 497.7 | 267.4 | 533.1 | 33.7 |

Both schedules used less total prefill time than the original on all 138 rolling frames. Preparing between requests shortened active prefill but increased total work relative to the optimized direct path. The last column takes the median of the per-frame differences.

The test checked all 64 active cache tensors before and after decoding on all 140 frames. Each comparison covered 42,795,761,664 bytes on BF16 and 42,775,019,520 bytes on 8-bit. All cache values, offsets, sampled tokens, replies, actions, verifier scores and sampling states matched. The original BF16 files also passed all 11 size and SHA-256 checks in `experiment/fetch_checkpoint.py`.

A separate 140-frame 8-bit HTTP replay of `8aae93d` with a 200 ms gap measured medians of 265.3 ms active prefill, 325.9 ms with worker wait, 529.4 ms total prefill and 471.4 ms response. All 1,626,875 verifier scores and all replies matched the baseline.

The equivalent BF16 run at `74fd3d8` measured 271.2 ms active prefill, 340.1 ms with worker wait, 543.5 ms total prefill and 500.4 ms response. Other clients accounted for approximately 24.5% of recorded GPU time. All 1,824,950 verifier scores and all replies matched the baseline. The change at `74fd3d8` is confined to action decoding. The active prefill difference between separate runs cannot be attributed to that change.

#### Change from the earlier optimized build

A separate test compared `e76e2c7` with `8aae93d` on the same resident checkpoint. Both builds finished preparation before the next frame and alternated which ran first. The test covered frames 0–17, then 93–110 for BF16 or 85–110 for 8-bit. The first two frames of each segment were excluded from timing. All tokens, scores, actions and sampling states matched.

Each number below is the median saving in milliseconds calculated per pair. The last two columns cover JPEG encoding through parsing without HTTP or preparation. The stage medians do not sum to the total.

| Checkpoint | Active prefill | Preparation + active | Vision | Decode | Model call | Faster calls |
|---|---:|---:|---:|---:|---:|---:|
| Original BF16 | 1.69 | 3.63 | 6.31 | 35.44 | 41.49 | 32 / 32 |
| Affine 8-bit | 1.08 | 4.94 | 5.86 | 9.53 | 14.54 | 30 / 40 |

### BF16 replay with paired verification

A separate 140-frame loopback run at `a62b13d` measured medians of 208.9 ms active prefill, 216.6 ms with worker wait, 419.6 ms total prefill and 373.6 ms response. The client waited 200 ms after each reply. Other clients used about 14.5% of GPU time. All 140 replies and 1,824,950 scores matched the original backend. On the 138 rolling frames, active prefill and response times were lower than the original replay on every frame. Total prefill was lower on 124 frames. The fastest active prefill was 206.6 ms. The p95 was 288.3 ms for active prefill and 716.3 ms for response.

Two additional 20-frame BF16 tests at `74fd3d8` used the Chinese prompt with seed 113 on frames 116–135 and the English prompt with seed 2027 on frames 82–101. Both direct and prepared sessions matched the original backend across all 947,625 scores, sampled tokens, replies, actions, history, random states and active cache entries before and after decoding. The English segment also passed at `a62b13d`, along with 22 further turns covering English, reasoning, smaller images, disabled drafts and shorter prefill chunks (11,157,880 scores).

The interleaved comparison at `a62b13d` reversed the order of the three BF16 sessions on each of the 140 frames relative to `8aae93d`. Median prefill was 505.4 ms on the original, 416.8 ms on the optimized direct path and 211.1 ms after preparation. Preparation plus active prefill took 420.3 ms at the median. Against the original, direct prefill was faster on 137 of 138 rolling frames. The prepared path used less total prefill time on 138 of 138. All 64 active cache tensors matched before and after decoding on each frame, including all 42,795,761,664 bytes per comparison.

A second 140-frame loopback run of the installed BF16 build used the same settings. Median active prefill was 207.4 ms, or 212.3 ms with worker wait. Total prefill was 415.0 ms and median response was 332.1 ms. The p95 was 209.2 ms for active prefill and 519.9 ms for response. No rolling request reached 200 ms of active prefill. Other clients used about 10.6% of GPU time. All 1,824,950 scores and 140 replies matched the original backend.

To isolate changes since the earlier optimized build, `e76e2c7` and `a62b13d` alternated on the full 140-frame sequence. Both finished preparation before each timed call. Both active and total prefill were faster on all 138 rolling frames. The median paired saving was 3.96 ms for active prefill and 8.82 ms including earlier preparation. The median savings were 4.27 ms for vision and 24.65 ms for decoding. JPEG encoding through action parsing, excluding preparation and HTTP, was faster on 127 frames with a median paired saving of 33.46 ms. All 1,824,950 verifier scores, sampled tokens, replies, actions and sampling states matched.

#### Back-to-back requests and the 200 ms target

With `--gap-ms 0 --prepare-next-frame` at `a62b13d`, the client sent each request as soon as the previous reply arrived. None of the 138 rolling requests had a prepared branch. Median BF16 prefill rose to 412.7 ms (p95 422.9 ms) and response time to 535.0 ms (p95 726.3 ms). All 140 replies and 1,824,950 verifier scores matched the original backend. Use this run to estimate performance when the client has no work between requests. The 207.4 ms result above depends on the interval between requests.

For an isolated check on the M5 Max, each candidate and the release ran on the same 895 or 896 active rows, materialized embeddings and independent copies of the same cache. Timing began after copying and synchronization and ended when the cache was evaluated. The order reversed on alternate frames. Each run excluded two warmups and checked all 64 active cache tensors and KV offsets for exact equality.

Across 238 paired comparisons of 11 Metal variants, the fastest candidate call took 205.2 ms. Changing the dense multiply tile from 16 × 32 × 16 to 32 × 32 × 16 saved a median 0.13 ms in 28 pairs, with 17 wins. Rearranging recurrent writes into groups of four lanes saved 0.25 ms in 12 pairs, then cost 0.21 ms in a further 28 pairs. Combining both changes also cost 0.21 ms in that second run. The release retains the original tile and lane order.

#### Wider attention products

The M5 attention kernel now multiplies 32 channels per step for both query/key and probability/value products. The two 128-channel subtotals, FP32 accumulators, causal mask and 32-key softmax blocks stay the same. Widening only the query/key product cost 7.10 ms at the median in 24 paired active calls. Widening both saved 0.10 ms in 24 pairs and 0.19 ms in a further 28 pairs. The full-call differences were small relative to timing variation.

An isolated comparison replayed eight attention calls per shape for 40 interleaved pairs. All 235,208,704 BF16 output values matched the earlier kernel bit for bit. The median savings per set of eight calls were 0.061 and 0.094 ms for the two active shapes, 0.034 and 0.053 ms for preparation and 0.080 and 0.118 ms for direct prefill. Cache-only prefill normally skips the last attention output. These measurements cover attention alone.

### Affine replay on the same build

A 140-frame 8-bit replay at `a62b13d` with a 200 ms gap measured medians of 211.6 ms active prefill, 218.2 ms with worker wait, 422.1 ms total prefill and 329.3 ms response. Other GPU clients used approximately 12.2% of GPU time. All 140 replies and 1,626,875 scores matched the original 8-bit run. This checkpoint does not use the optional BF16 cache.

### M5 Max latency at 0c549f9

This replay compares `c72750d` and `0c549f9` on a 128 GB M5 Max with MLX 0.32.5 and mlx-vlm 0.8.2. Both runs used the same 140 distinct 1280 × 720 frames, JPEG quality 95, two-frame Instant history, seed 42, 16 draft tokens and the original sampling settings. The first two requests populate history. Each timing below is the median in milliseconds over the following 138 requests. Each row uses the same local checkpoint on both sides of the comparison.

| Checkpoint | Request schedule | Prefill on request, before → after | Total prefill work, after | Response, before → after | Response p95, after |
|---|---|---:|---:|---:|---:|
| Original BF16 | Direct model call | 496.8 → 419.4 | 419.4 | 711.5 → 654.4 | 799.8 |
| Original BF16 | Back-to-back HTTP | 488.4 → 418.9 | 418.9 | 701.9 → 655.3 | 790.3 |
| Original BF16 | HTTP with a 200 ms gap | 502.1 → 213.9 | 434.8 | 734.8 → 398.6 | 691.0 |
| Affine 8-bit | Direct model call | 471.4 → 431.2 | 431.2 | 657.2 → 601.9 | 729.7 |
| Affine 8-bit | Back-to-back HTTP | 482.1 → 449.7 | 449.7 | 676.5 → 608.3 | 741.1 |
| Affine 8-bit | HTTP with a 200 ms gap | 477.8 → 227.1 | 456.1 | 686.3 → 404.8 | 587.2 |

The service prepared all 138 slides with the 200 ms gap and none of the back-to-back slides. Total prefill work adds preparation and on-request prefill for each frame before taking the median. Including the worker wait, median on-request prefill was 232.5 ms for BF16 and 253.3 ms for 8-bit. Both medians exceeded the 200 ms goal.

HTTP response time includes JPEG encoding through parsing six action slices. It excludes the requested gap. With that gap, the optimized median interval between replies was 598.6 ms for BF16 and 604.9 ms for 8-bit. Separate runs can differ as system load changes.

All 140 frames matched their baseline input bytes, sampled tokens, parsed actions and compact verifier scores in each run. The comparisons checked 1,824,950 scores per BF16 run and 1,626,875 per 8-bit run. Both HTTP schedules also matched the reply contents. The results cover these recorded sequences. They do not measure live play or prove equal quality on unseen inputs.

To use this replay length, add `--offset 0 --frames 140 --seed 42` to both commands in the service example above or the direct benchmark below. Use a new output directory for each checkpoint. Allow model initialization to complete and run each pass separately on the same machine.

A second BF16 pass at `067d2fe` used the same 140 distinct frames and 200 ms gap. All 1,824,950 scores, sampled tokens, actions and HTTP replies matched. Median prefill was 238.1 ms after arrival, 278.5 ms including worker wait and 481.5 ms including earlier preparation. Median response time was 519.2 ms. Neither BF16 run reached 200 ms on any of the 138 moving requests.

#### Repeated observations at 067d2fe

An unchanged image can lead to a new action. On a local two-frame rebuild, the backend can retain a separate cache ending after the image and template tokens. It checks image identity and prefix tokens again before reusing that state. Sampling still runs.

A separate test alternated `0c549f9` and `067d2fe` across 17 observations with pauses and motion. On the 15 rolling observations, BF16 reused that prefix 12 times and total prefill fell from 7.53 to 4.92 seconds. Affine 8-bit reused it 12 times and total prefill went from 6.70 to 4.20 seconds. Both runs matched the previous revision's verifier scores, actions, sampler states and active cache bytes. The moving-frame timings above use only distinct inputs.

## Runtime choices

| Option investigated | Deployment decision |
|---|---|
| Existing SASH CUDA engine | Keep it for NVIDIA users. Its Triton, CUDA graph, FP8, speculative decoding and attention kernels depend on CUDA. Changing a device string would leave those dependencies in the execution path. |
| PyTorch MPS | Provides Metal acceleration for supported PyTorch operators. The upstream engine calls custom kernels directly. An MPS implementation would need a separate execution path for the image tower, gated recurrent layers, attention and decoding. |
| MLX and mlx-vlm | Use mlx-vlm's Qwen3.5 image tower, language layers, processor, weight loader and Metal kernels. Both the released BF16 checkpoint layout and MLX affine-quantized weights can use the same inference code. The trained Lumine tokenizer and action grammar are required. |
| Custom Metal or GGUF runtime | A custom Metal implementation would duplicate model kernels. A separate GGUF backend would also need a validated multimodal conversion, projector, tokenizer and stateful game protocol. MLX keeps the official weights as the primary deployment artifact. |

The Apple backend renders the checkpoint's chat template with the same assistant header as SASH. It computes multimodal rotary positions, uses the upstream action grammar, and validates a complete action before committing history. Instant mode selects action tokens directly. Adaptive Thinking can retain a bounded number of episodes and clear the recent action segment after a thought. The Apple decoder samples legal action tokens at temperature 1.0 and top-p 0.99. Inside a thought it uses temperature 1.0 and top-p 0.95. These match the upstream target decoder defaults. Each phase also supports greedy decoding by setting its temperature to zero. CUDA retains its multi-token speculative decoding and streaming implementation.

### Session protocol

Windows makes all connections to the Mac. The service accepts one active game session. Direct HTTPS requests carry `Authorization: Bearer <token>` on every endpoint. The SSH deployment uses a Windows loopback port forwarded to Mac loopback. Users can also configure bearer authentication on that connection.

The game loop has one observation awaiting inference at a time. A persistent HTTP connection carries a JPEG request and a short action reply for each turn. Sending the prompt at session setup removes repeated text, and a binary body removes base64 expansion. This choice reuses the client's HTTP connections, TLS support and upstream completion parser. WebSocket and gRPC streams could carry the same frames, but would require an additional client transport and reconnect protocol. Encoding, model latency and the bytes actually transferred are measured separately below.

| Request | Contract |
|---|---|
| `GET /health` | Read the mode, context limits, MLX device, busy status and `transport`. A client selects the binary path for `jpeg-v1`. |
| `POST /reset` | Send a JSON object with the `system` prompt and a unique `X-Evaluation-Request-Id`. Save the returned `session_id`. When resetting an existing session, send its `X-Session-Id`. A retry of a lost reset acknowledgment reuses the original request ID. |
| `POST /v1/frames` | Send `Content-Type: image/jpeg`, the JPEG as the body, `X-Session-Id`, increasing `X-Frame-Index` and optional `X-Max-Tokens`. Read the action from `choices[0].message.content` and timing from `X-Evaluation-Timing`. A duplicate of the latest identical frame index and request parameters gets the cached reply. |
| `POST /release` | Release the session with its `X-Session-Id`. Process termination or idle expiry also invalidates the old lease. |

An expired session, stale or conflicting index, occupied inference slot, or competing client receives HTTP 409 with a specific reason. The Windows scheduler releases held inputs on failure. After an ambiguous completion it starts a fresh session and captures the display again, so a late reply cannot replay an old action. The compatibility endpoint `POST /v1/chat/completions` accepts a system prompt and one inline JPEG. A request without a lease runs as a single turn when the service is free. [Service implementation](../server/sash/apple_server.py) · [Client transport](../client/lumine2_client/model/client.py)

### Memory and latency

The official BF16 checkpoint occupies about 19.3 GB on disk. Runtime memory also includes activations, the visual encoder, the language caches and retained image features. The Mac loads one model for the session and the server schedules one generation at a time. The context limit, image window and episode count bound retained state. A Mac with 128 GB can hold the original weights while leaving room for these buffers. Available memory alone does not establish the speed of the particular chip.

- Each Windows observation is JPEG-encoded once at 1280 × 720 by default. Windows also supports 960 × 540 and 640 × 360 observations for comparison on slower machines. The Mac's negotiated frame endpoint takes the JPEG body directly. The prompt is sent at session setup. An upstream CUDA endpoint still receives its existing JSON completion request.
- Each retained observation stores image features on the Mac. The decoder reuses its previous language cache when the token sequence and image identities match. A prompt change or window slide invalidates the corresponding prefix. This matters for Qwen3.5's recurrent state as well as its attention cache.
- With the published image processor, a 1280 × 720 frame yields 880 visual tokens, 960 × 540 yields 510, and 640 × 360 yields 220. Lowering the resolution reduces work in both the image tower and language prefill. Fine HUD text is the first thing to compare on the actual game.
- The Apple backend projects the last hidden state onto grammar-relevant output rows during action generation. It uses the full output head during a thought. Cold and sliding prefill run in chunks to limit transient allocations.
- `--history-frames` includes the current frame. `--history-trim 1` slides one frame at a time. For a longer window, increasing the trim removes older frames together and gives subsequent turns a chance to reuse the language cache. Benchmark at a full window as well as immediately after startup.
- Windows still schedules six input slices per action over about 200 ms. Network, vision encoding, language prefill and decoding all consume time before an action is available. The RTX timings in the project README were measured on different hardware.

## Recorded checks

| Check | Result |
|---|---|
| Actual Windows graphics and input | A hosted Windows Server 2025 runner installed the client, captured an owned window, delivered a native W press and release, captured the resulting colour change and closed the capture and action timer. [Windows job](https://github.com/EdDiboi/Lumine2/actions/runs/46996220031/job/143876239307) |
| Cross-platform network and scheduler | The client sent Genshin-prompted JPEGs through the real HTTP service. A simulated game changed screen colour in response to actions. A proxy dropped a reply after generation and delayed a subsequent response. The scheduler discarded the lost action, resumed from a new frame and released keys. Additional checks exercised TLS trust, credentials, ownership, stale frame rejection and replay. [Network tests](../tests/lan/) |
| Recommended SSH tunnel | PowerShell ran the Windows tunnel script on Linux using the real OpenSSH client and a temporary loopback SSH server. The saved-image client received six W slices for a blue frame, and the service rejected a bad bearer token with HTTP 401. Terminating the active SSH connection and stopping its listener removed the forwarded port. The same launcher retried at 1 s and 2 s. After the SSH server returned, a new client received six D slices for a red frame on the original port. This used an image-dependent test model and issued no game input. [Tunnel launcher](../deploy/windows/tunnel.ps1) |
| Language and vision correctness | A tiny MLX Qwen3.5 with both GatedDeltaNet and full attention processed multiple images. Cached and cold language outputs agreed within the test tolerance of 0.001, including after a history slide. On an M5 Max the largest difference was 0.00087; float32 sums in chunked and full prefill run in a different order on its Metal kernels. Both Instant and Adaptive Thinking produced parseable actions. [Model tests](../server/tests/test_apple_backend.py) |
| Native Metal | The macOS 26 arm64 runner ran the deployment installer, used the installed launcher from outside the checkout, and passed all 11 backend tests. They cover native sampling, seeded replay, JPEG generation over HTTP and worker shutdown. It also used Metal for a digest-checked 3.54 MB subset of the released BF16 checkpoint. Its visual patch projection matched the float32 reference with relative L2 errors of 0.001991 and 0.002067 on the two screenshots. [Metal job](https://github.com/EdDiboi/Lumine2/actions/runs/46996220031/job/143876238858) |
| Original checkpoint structure | The immutable Lumine2 and Lumine2-EN shard headers contain 775 tensors and 19,306,208,736 bytes of weight data per model. Checking all inferred shapes and names against the pinned loader accounted for 760 inference tensors and 15 CUDA speculative-draft tensors. |
| Upstream input and decoding parity | The Apple and SASH paths produced identical English prompt token IDs and multimodal rotary positions at 640 × 360 and 1280 × 720. On the combat JPEG the normalized patch arrays differed by relative L2 0.00049 between the two image processors. The compiled action grammar matched for all 1,042 states and 475 tokens. On one test hidden vector, the complete trained output head and Apple's compact projection produced identical values for all 475 token scores. |
| Trained weights on Linux CPU | MLX loaded a complete, digest-checked 8-bit Lumine2-EN checkpoint. On a 64 × 32 downsample of the room image with greedy decoding, a reduced image-processing budget and an empty system prompt, it returned a valid six-slice no-op action. Load took 11 s and the observation plus generation took 342 s. This run used the stock Linux CPU operators. [Tested model revision](https://huggingface.co/audiohacking/Lumine2-EN-8bit-mlx/tree/a136309907760a014c34d4ce12de5f1f6b34fe93) |
| Full-resolution client and trained service | During development, two Linux processes ran the normal saved-image client and HTTP service over TCP with the complete 8-bit checkpoint in greedy mode. The client sent the English Genshin prompt and a 1280 × 720 room screenshot. It parsed six no-op action slices in 1,443.6 s and released its session. For this x86 CPU check, the test process accelerated multi-token prefill by performing the affine matrix multiplication in float32 and casting back to the activation dtype. Single-token decoding used stock MLX. The Mac launcher uses the unmodified MLX operators. |
| Genshin combat screenshot | The same complete 8-bit checkpoint, with greedy decoding and the x86 CPU prefill optimization above, processed an actual upstream combat image with the English Genshin prompt. The saved-image client sent a 640 × 360 JPEG and parsed six no-op slices in 592.8 s. The observation showed two Pyro Slimes and the Chinese party HUD. Testing whether the model can defeat those enemies requires a live game. Source image SHA-256 is `079d9245ed3f7876245ee36588caf4303c620c0e542ae3c0976641b6473f7127`. [Upstream gameplay frame](https://www.lumine2-ai.org/img/runs/genshin-impact/gi08.webp) |
| Two consecutive riverbank frames | The 8-bit Linux CPU test also replayed the first two 5 Hz observations of dataset recording `006f44a9e078aaa3b81b84cfcabaf315` in one session, with the Chinese prompt, an explicit instruction to hold W, upstream action sampling and seed 42. The first reply took 629.06 s and the cached second reply took 280.00 s. Both contained six idle slices. The source recording had no keyboard or relative mouse events in either interval. The model did not follow the added movement instruction in this replay. [Pinned dataset](https://huggingface.co/datasets/LumineResearch/Lumine2-data/tree/935e1050bd11cf45415c475a9ce89f73c232ef46/genshin/shards) |

### Complete trained model on hosted Metal

Two Apple Silicon runners downloaded the official English BF16 checkpoint, verified all four shard digests, and converted the complete inference weights locally to 4-bit affine groups of 64. The resulting weights occupied 5.49 GB. With the WAN-independent inference mode enabled, the real service and saved-image client processed the same 640 × 360 Genshin combat screenshot in separate processes. Both used Instant mode, the default action sampling settings and seed 42. Each turn had 1,554 input tokens, no cached prefix and 18 output tokens.

| Apple runner | Load to ready | Vision | Language prefill | Decode | Frame to parsed action | Peak MLX allocation |
|---|---:|---:|---:|---:|---:|---:|
| macOS 15 arm64 | 27.1 s | 3.83 s | 66.86 s | 11.68 s | 82.52 s | 6.11 GB |
| macOS 26 arm64 | 34.3 s | 5.38 s | 156.07 s | 8.39 s | 170.09 s | 6.10 GB |

Both returned the same six slices. Each had a relative mouse movement of +5 on the horizontal axis, with the A key held in the first four. The saved-image client parsed them with game input disabled. Each VM had 7.52 GB of memory, used swap and reported a recommended Metal working set of 5.01 GB. A rerun after merging the deployment returned six slices again on each OS, in 86.68 s on macOS 15 and 199.32 s on macOS 26. These are individual cold measurements. Use the live LAN benchmark on the 128 GB Mac to measure cold and sustained latency there. [macOS 15 log](https://github.com/EdDiboi/Lumine2/actions/runs/46994314002/job/143869436804) · [macOS 26 log](https://github.com/EdDiboi/Lumine2/actions/runs/46994314002/job/143869436553) · [Merged English rerun](https://github.com/EdDiboi/Lumine2/actions/runs/47020396251) · [Exact validation source](https://github.com/EdDiboi/Lumine2/tree/efc0bf39eda32bba905771c90c5fae5e8dc8afa9/experiment)

### Original story checkpoint and long-session checks

On macOS 15, all four original Lumine2 BF16 shard digests matched the release. Its complete vision encoder, including 333 trained tensors, 27 layers and the merger, processed the combat image and a riverbank frame at 1280 × 720. Each produced an array of 880 × 4,096 features. The two images took 7.22 s and 3.05 s respectively. Peak MLX allocation during this test was 1.53 GB. The initial whole-model loading method then attempted to evaluate the complete BF16 model. Metal reported a command-buffer timeout during weight loading after 21.1 s, before the service became ready. The runner had 7.52 GB of memory. This attempt produced no BF16 gameplay action. [Original BF16 job](https://github.com/EdDiboi/Lumine2/actions/runs/47016875355/job/143948419955)

Using mlx-vlm’s sequential loading path, the same 7.52 GB class of Mac evaluated all 32 original BF16 language layers, reached service health in 169.0 s, and accepted the Chinese client’s session reset over loopback. The first 1280 × 720 observation timed out after 900 s without returning an action. Sampled system swap reached 15.41 GB. This separates successful service startup from successful generation. [Resident BF16 service trial](https://github.com/EdDiboi/Lumine2/actions/runs/47021843829/job/143965229888)

In a fresh runner with the original release verified by digest, the final default Mac launcher evaluated all 32 language layers in its production path and reported `Device(gpu, 0)`, `bfloat16` and `checkpoint_loading: layerwise` in 88.24 s. The real client established a Chinese Genshin session and released it. This health check ends before sending an image. [Default BF16 launcher job](https://github.com/EdDiboi/Lumine2/actions/runs/47026556797/job/143980798151)

One final resident BF16 test used a 64 × 32 combat JPEG, the standard released processor, a short Chinese prompt, greedy Instant decoding and a 16-token output budget. The production launcher became ready in 88.55 s, accepted the session reset, and stayed busy on the frame. The client received no action within 900 s. Together with the 720p trial, this establishes the resident service’s limit on these 7.52 GB hosts. [Small resident frame log](https://github.com/EdDiboi/Lumine2/actions/runs/47028290334/job/143986571703)

The complete original **BF16** checkpoint produced a valid six-slice action on the same class of hosted Mac using the SSD-streamed diagnostic. It exercised all 760 base inference tensors, including all 32 language layers, and compared the full vocabulary projection against the compact action projection with zero difference on the checked hidden state. A cold, greedy Instant turn on a 64 × 32 downsample of the combat image took 947.71 s and returned six idle slices. Across 33 language passes the diagnostic read 459.64 GB from the local weight files. Peak MLX allocation was 926.52 MB. The diagnostic verifies full-precision computation on Metal under a tight memory limit. The production server on a 128 GB Mac keeps its weights in memory. [Full BF16 Metal job](https://github.com/EdDiboi/Lumine2/actions/runs/47020969183/job/143962261743)

For the same combat JPEG, Linux MLX computed the original vision tower’s entire 880 × 4,096 BF16 output. An independent Transformers float32 forward pass used all the same trained weights and BF16-rounded patch inputs. The two outputs had cosine similarity 0.99750 and relative L2 error 0.07074. This comparison covers the complete visual encoder on CPU. [Reference comparison](../experiment/story_vision_reference.py)

The complete original model converted to 4-bit ran the stock Mac service with the published story settings and the Chinese Genshin client. It became ready in 50.4 s. A 1280 × 720 combat observation produced six valid slices in 181.8 s, including a camera turn and an E press. The same service processed two consecutive riverbank frames in a fresh session in 185.7 s and 104.8 s. It returned six idle slices for each and reused 2,330 prefix tokens on the second frame. Peak MLX allocation was 6.33 GB. These three recorded observations verify the complete trained model and client at 4-bit on this 7.52 GB Mac. [Original 4-bit Metal job](https://github.com/EdDiboi/Lumine2/actions/runs/47016875355/job/143948420328)

On the merged deployment code, the original 4-bit run reproduced the same three seeded outputs. The combat image took 149.4 s. The river frames took 138.0 s and 221.7 s, and the second reused the same 2,330 tokens. Timing varied even on identical runner labels. [Story-profile rerun from main](https://github.com/EdDiboi/Lumine2/actions/runs/47020401610) · [Merged platform checks](https://github.com/EdDiboi/Lumine2/actions/runs/47020370570)

A separate Linux test used a tiny MLX model to check the published 131,072-token limit, 120-frame window and 15-episode history. Through the real client and HTTP service, 242 turns reached scheduled thoughts at turns 120 and 240. Replaying a duplicate preserved the history. A second sequence filled the episode window, replaced the oldest episodes, and compared the cached model output with independent cold inference at three turns. Maximum absolute error was 0.000000477. The permanent backend regression exercises the 135-image boundary, including the current observation, and checks which images survive the next turn. These tests measure state handling with synthetic weights. [Backend regression](../server/tests/test_apple_backend.py)

On a cache hit the server now calculates multimodal rotary positions only for new tokens. With 120 image grids the median position calculation fell from 155.0 ms to 2.9 ms on Linux MLX CPU, and with 135 grids it fell from 200.5 ms to 3.3 ms. Each timing used 11 alternating repetitions and a 920-token new suffix. All 60 randomized layouts produced exactly the full calculation’s coordinates and next decode position. On a hosted macOS 26 Metal device with five repetitions, the same measurement fell from 616.9 ms to 11.3 ms at 120 images and from 657.1 ms to 10.7 ms at 135. These timings cover one preprocessing step. To repeat on Metal, run `deploy/macos/.venv/bin/python experiment/benchmark_positions.py --device gpu`. [Metal timings](https://github.com/EdDiboi/Lumine2/actions/runs/47019592106/job/143957648186) · [Benchmark](../experiment/benchmark_positions.py)

On Windows Server 2025 with both Git and Windows OpenSSH installed, the PowerShell launcher selected the first SSH executable on PATH. Windows OpenSSH 9.5p2 forwarded a saved-image request to the token-authenticated test service. The client received six W slices for a blue image. After a forced disconnect the local port closed, the launcher reconnected on the same port, and the client received six D slices for a red image. The test confirmed that the tunnel process and listener closed on shutdown. It used a disposable SSH identity, a loopback SSH server and an image-dependent test model. [Native Windows tunnel job](https://github.com/EdDiboi/Lumine2/actions/runs/47018302668/job/143953290042)

A supplemental Ubuntu test verified the same original BF16 checkpoint on stock Linux MLX CPU. A first hosted runner lost contact during inference. In a resource-bounded retry the model loaded in 131.28 s, but the cold turn on the 64 × 32 observation produced no action before the 36-minute process limit. The inference process group peaked at 11.94 GB of memory and 11.22 GB of swap. The workflow retained separate proof of loading and the timeout diagnostics. [Initial CPU check](https://github.com/EdDiboi/Lumine2/actions/runs/47019071639) · [Bounded CPU check](https://github.com/EdDiboi/Lumine2/actions/runs/47025915739/job/143978661179)

### Resident BF16 on a 128 GB Mac

An M5 Max with 128 GB of unified memory on macOS 27.2 ran the stock launcher with the original Lumine2 BF16 release, the published story settings (Adaptive Thinking, 131,072 tokens, 120 frames, 15 episodes, a thought forced every 120 steps) and seed 42. It used `experiment/story_trial.py` and the same digest-checked frames as above. The service evaluated all 32 layers resident on `Device(gpu, 0)` and reached health in 4.0 s, with the checkpoint files already in the page cache from the download.

| Observation | Input tokens | Cached prefix | Vision | Prefill | Decode | Server total |
|---|---:|---:|---:|---:|---:|---:|
| Combat image, first turn after load | 2,318 | 0 | 1,677 ms | 2,841 ms | 1,240 ms | 5,763 ms |
| Riverbank frame 0, new session | 2,318 | 0 | 229 ms | 951 ms | 446 ms | 1,628 ms |
| Riverbank frame 12 | 3,223 | 2,330 | 156 ms | 343 ms | 440 ms | 942 ms |

The combat reply turned the camera left, held W and pressed E. Both riverbank replies were six idle slices, matching the source recording. Peak MLX allocation was 19.94 GB. All 18 Apple backend and history tests passed on the same machine. A warm 1280 × 720 turn took about 1 s at these settings, so this Mac does not reach the 200 ms per-turn target at 720p with the BF16 weights. The live LAN benchmark measures how lower frame heights, shorter histories and quantized weights change that.

A longer 60-frame session on the same Mac, with a game running on the same GPU, showed the service growing to a 103 GB footprint and pushing 24 GB to swap. MLX keeps freed buffers for reuse, and its default cache bound on this machine is larger than physical memory. Each turn has a different context length, so the cache kept collecting buffers it could not reuse and macOS paged out the model weights. The service now bounds the cache at 4 GB by default (`--mlx-cache-gb`) and reports `active_memory_bytes` and `cache_memory_bytes` with each turn. Replaying the same 60 frames with seed 42 gave the same actions and thought turns. Swap stayed at 1.0 GB, the footprint stayed at 22 GB, and the 95th percentile for action turns fell from 3,182 ms to 1,394 ms. The median action turn was 1,030 ms: 157 ms vision, 396 ms prefill and 452 ms decode at 35 ms per token.

### Faster turns on a 128 GB Mac

The same M5 Max replayed 120 consecutive 5 Hz frames from a recorded Genshin session with Instant actions, a 135-frame window and sampling at temperature 1. Each configuration ran in process with a game running on the same GPU. Quality is the mean KL divergence of the grammar-legal next-token distribution from BF16 at 720p, measured by teacher-forcing the BF16 replies over 2,463 action tokens.

| Configuration | Median turn | 95th percentile | Vision | Prefill | Decode | KL from BF16 |
|---|---:|---:|---:|---:|---:|---:|
| BF16, previous decoder, 256-token prefill | 1,416 ms | 1,918 ms | 138 ms | 609 ms | 656 ms | 0 |
| 8-bit affine | 1,128 ms | 1,482 ms | 139 ms | 579 ms | 405 ms | 0.0014 |
| MXFP8 | 1,161 ms | 1,562 ms | 139 ms | 601 ms | 413 ms | 0.0029 |
| Mixed 4/6-bit | 1,023 ms | 1,400 ms | 139 ms | 584 ms | 294 ms | 0.0114 |
| 4-bit affine | 1,019 ms | 1,459 ms | 138 ms | 587 ms | 294 ms | 0.0130 |
| BF16, copy drafts, 1,024-token prefill | 830 ms | 1,149 ms | 135 ms | 428 ms | 248 ms | 0 |
| 8-bit, copy drafts, 1,024-token prefill | 739 ms | 1,030 ms | 138 ms | 407 ms | 198 ms | 0.0014 |
| 4-bit, copy drafts, 1,024-token prefill | 725 ms | 983 ms | 137 ms | 405 ms | 171 ms | 0.0130 |
| 8-bit as above, 960 × 540 frames | 483 ms | 636 ms | 76 ms | 224 ms | 193 ms | 0.0152 |
| 8-bit as above, 640 × 360 frames | 310 ms | 437 ms | 37 ms | 95 ms | 179 ms | 0.0398 |

Action replies repeat earlier text: the same key names, separators and often the same mouse values as recent turns. While sampling an action, the service now copies the longest continuation it finds in the current reply, the prompt or the last four replies, walks it through the action grammar and verifies up to 16 copied tokens in one forward pass. Each copied token is accepted with its probability under the grammar-masked, temperature-scaled nucleus distribution; a rejection samples from that distribution with the copied token removed. Emitted tokens therefore follow the same distribution as single-token sampling, and greedy output is identical. Recurrent layers roll back to the last accepted token. `--draft-tokens 0` restores single-token decoding. Prefill now runs 1,024 tokens per pass by default (`--prefill-chunk`), so a 720p frame enters in one pass instead of four.

8-bit weights changed the top token at 1.1% of positions and are the best quality trade-off. With copy drafts, 4-bit saved only 14 ms per turn over 8-bit. Lower frame heights remove most of the vision and prefill time but drift further from 720p than 4-bit weights do, and their effect on task progress is unmeasured.

With the published story settings and 8-bit weights, a 200-frame replay took a median of 952 ms per turn with the previous service and 703 ms with these changes (95th percentile 1,540 ms and 1,078 ms). A thought clears the action window but keeps earlier episodes, and the recurrent state cannot be truncated, so the turn after a thought previously rebuilt from the system prompt in 1.1 to 1.7 s. The service now keeps a copy of the language state after the retained episodes and resumes from it, taking 749 to 816 ms. When the episodic window is full, `--episode-trim` evicts several episodes at once so more thoughts can reuse that state.

With Instant actions and no thoughts, the window slides on every turn once it is full, and each turn rebuilds about 123,000 tokens. That took 94 to 104 s per turn on this Mac. Use shorter histories or a larger `--history-trim` for long Instant sessions.

### Transport benchmark

The benchmark alternated the room and corridor screenshots, resized them to 1280 × 720, encoded at JPEG quality 95, and parsed every returned action. These runs used a deterministic image-dependent model and a loopback socket on each host. They measure encoding, service and protocol overhead. A live run against the Mac includes actual model latency and your network.

| Host | Measured turns at 5 Hz | Frame to parsed action p50 | p95 | p99 | Over 200 ms |
|---|---:|---:|---:|---:|---:|
| Linux x86_64 cloud workspace | 300 | 8.75 ms | 12.84 ms | 19.90 ms | 0 |
| GitHub Windows Server 2025 | 50 | 15.36 ms | 16.05 ms | 18.26 ms | 0 |
| GitHub Ubuntu 24.04 | 50 | 8.66 ms | 9.15 ms | 9.55 ms | 0 |
| GitHub macOS 15 arm64 | 50 | 12.65 ms | 18.19 ms | 30.43 ms | 0 |

The workspace run averaged 127,793 JPEG bytes per turn and 5.11 Mbit/s at 5.00 completed turns/s. The compatible JSON transport averaged 176,054 body bytes for the same pictures and Genshin prompt. Sending raw JPEG saved 27.4% per turn. Actual scene detail, JPEG quality, processor, LAN and chip determine the numbers on the gaming setup. [Hosted benchmark artifacts](https://github.com/EdDiboi/Lumine2/actions/runs/46988746216) · [Benchmark source](../tests/lan/benchmark.py)

### Reproduce the checks

The fork includes manually triggered full-checkpoint workflows under **Actions → Run workflow**. **Full English checkpoint on hosted Metal** verifies and converts Lumine2-EN and sends a saved 640 × 360 combat observation. **Original Genshin story configuration on Metal** uses the original Lumine2 checkpoint, Adaptive Thinking and 1280 × 720 observations. Select `bf16-health` to verify default BF16 startup, client reset and release. The `bf16-smoke` check sends one 64 × 32 combat JPEG through the same resident HTTP service with its released image processor, a short Chinese prompt and a 16-token Instant budget. Select `bf16-staged` to attempt BF16 gameplay frames with sequential loading, `bf16` to reproduce the original eager-loading experiment, `4bit` for the converted full-model replay, or `all`. Both workflows keep model weights on the runner, disable game input and report an error when a selected trial fails. [English workflow](../.github/workflows/full-metal-trial.yml) · [Original story workflow](../.github/workflows/original-metal-trial.yml)

To repeat the stock BF16 story check on the 128 GB Mac, first complete the original checkpoint installation in the [deployment guide](genshin-lan.md#match-the-published-genshin-story-run). Run the following commands from the repository root in a fresh terminal with loopback port 18328 available. The setup commands install the test client, fetch the public images and verify their digests. The final command only uses local files, starts its own service and closes it afterward. The log includes startup time, precision, actions, per-stage latency, cache reuse and memory samples.

```bash
deploy/macos/.venv/bin/python -m pip install -e ./client
frames="$(mktemp -d)"
curl --fail --location --retry 3 https://www.lumine2-ai.org/img/runs/genshin-impact/gi08.webp -o "$frames/gi08.webp"
(cd "$frames" && echo "079d9245ed3f7876245ee36588caf4303c620c0e542ae3c0976641b6473f7127  gi08.webp" | shasum -a 256 -c -)
deploy/macos/.venv/bin/python experiment/story_frames.py "$frames"
PYTHONPATH="$PWD/server:$PWD/client" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    deploy/macos/.venv/bin/python experiment/story_trial.py "$HOME/models/Lumine2" "$frames" --precision bf16
```

A third workflow runs a stock Linux MLX CPU smoke test of the original BF16 weights with a small observation and greedy decoding. It verifies the checkpoint by digest, inspects the output-head precision and parses the action through the Windows client’s protocol code. It requests a standard disposable Ubuntu runner and provisions temporary disk swap. [Linux BF16 workflow](../.github/workflows/original-bf16-cpu.yml)

The **Stream original BF16 layers on hosted Metal** workflow tests the complete original checkpoint on a small Mac by reading one language layer at a time from the verified on-disk shards. It runs a single cold, greedy Instant turn on a 64 × 32 image and checks all six slices. The 128 GB deployment keeps the model resident. The ordinary CI suite checks the streamed implementation against a tiny resident model before either full-checkpoint experiment. [Streamed Metal workflow](../.github/workflows/stream-bf16.yml) · [Parity test](../experiment/test_stream_bf16.py)

For the portable checks, use a separate CPython 3.12 or 3.13 virtual environment at the repository root. Install the client and the small HTTP test service, then run the suites and the benchmark. Windows uses the same Python commands. The deployment guide includes the pinned Windows installer and live Mac benchmark command.

```sh
python -m pip install -e ./client pillow starlette uvicorn httpx
python -m unittest discover -s client/tests -v
python -m unittest discover -s tests/lan -v
python tests/lan/benchmark.py --samples 300 --warmup 10 --rate-hz 5
```

After native Mac setup, run the local model and history tests from the repository root. These tests use small fixtures and can run offline. The separate trained projection test downloads a digest-checked byte range from the pinned English checkpoint.

```bash
(cd server && ../deploy/macos/.venv/bin/python -m unittest tests.test_apple_backend tests.test_apple_history -v)
deploy/macos/.venv/bin/python -m unittest discover -s experiment -p 'test_*.py' -v
deploy/macos/.venv/bin/python tests/lan/checkpoint_projection.py
```

The live Apple benchmark reports vision, language prefill and decoding times. `cached_prefix_tokens` shows how much language state a turn reused. The optional peak-memory measurement is the MLX allocator's process high-water mark in bytes. Use Activity Monitor to check total system memory pressure and swap during a session.

### Coverage limits

The cloud workspace had four CPU cores available, a 17.18 GB memory limit and no Apple GPU. The full server suite passed 182 tests and skipped 41 requiring optional dependencies or hardware. One skipped case also passed separately with the official tokenizer cached locally. All 21 client tests, all 19 portable LAN tests and seven checkpoint experiment tests passed. The final merged source passed four CI jobs across Ubuntu, Windows Server 2025 and Apple Silicon macOS 15 and 26. [Final platform checks](https://github.com/EdDiboi/Lumine2/actions/runs/47029622064) GitHub's Windows runner provided an interactive test window. The installed Windows launcher also submitted a saved image through Windows PowerShell and verified all six action slices against the expected response. In the hosted validation run, the Mac reported a Metal GPU, 7.52 GB of unified memory and about 102 GB of free storage. The original BF16 weights alone occupy 19.3 GB. [Windows launcher test](https://github.com/EdDiboi/Lumine2/actions/runs/46996220031/job/143876239307) · [Native and portable CI](https://github.com/EdDiboi/Lumine2/actions/runs/46996220031)

The two physical computers, their LAN and a signed-in Genshin session were unavailable. Sustained latency with the original BF16 checkpoint on the 128 GB Mac beyond the three turns above, memory pressure over long play, control acceptance inside Genshin and actual task progression remain to be measured on that setup. The reported CUDA gameplay times in the root README apply to the upstream NVIDIA deployment.

## What to measure on the two computers

1. Use the Windows launcher's screenshot check before opening the game. It exercises authentication, JPEG transport, real model generation and client parsing without sending input.
2. Run the benchmark against the live Mac endpoint with the same prompt, checkpoint, mode and history settings you plan to use. Record chip, OS, model revision, connection type, frame size, p50/p95/p99 response times and fraction over 200 ms. The two fixed screenshots make configurations comparable.
3. Start with a five-step Genshin run. Check that the capture follows the chosen monitor, the game receives the intended input, and Ctrl+F12 releases it. Test a connection interruption with no keys held, then repeat while moving. Confirm that recovery starts with a fresh observation.
4. Run a longer session past multiple history-window slides. Watch macOS memory pressure and swap, inference delays and Windows log growth. Compare actual in-game response times and task progress with the screenshot benchmark. Windows `--no-frame-log` retains action and timing records and reduces disk use.

## Initial M5 Max replay at b64062b

On the M5 Max, the pinned environment (MLX 0.32.5 and mlx-vlm 0.8.2) selects a specialized Metal path for the standard Lumine2 image tower. It packs RGB patches and rotary attention inputs, combines the language tower’s depthwise convolution, SiLU and head normalization during prefill, and restores rejected draft state by replaying only the accepted recurrence. The sampler, 8-bit checkpoint, prefill block sizes and image resolution stay fixed.

The backend reuses attention storage across history slides and restores the original recurrent prefix. Consecutive byte-identical RGB images can reuse vision features. In a two-frame Instant session, the pre-decode state can also be reused when both images and the complete rendered prompt match a previous slide. Each observation still gets its own serial, sampling step and validated reply. Reset clears these snapshots.

The following measurements compare against `c72750d` using local 1280 × 720 game frames, JPEG quality 95, the Chinese Instant prompt, an 8-bit affine checkpoint, 1,024-token chunks, 16 draft tokens, and default temperature and top-p. Timings start at JPEG encoding and end after parsing six action slices. They exclude model load, capture, HTTP, and input scheduling.

| Scenario | Timed turns | Median ms, baseline → optimized | p95 ms, baseline → optimized |
| --- | ---: | ---: | ---: |
| Two-frame slides, two runs in opposite order | 48 | 737.8 → 672.4 | 807.7 → 734.8 |
| 135-frame capacity, separate movement segment | 24 | 562.6 → 500.6 | 625.7 → 545.6 |
| 135-frame capacity, 120 observations | 118 | 624.1 → 621.5 | 1,313.6 → 1,021.8 |
| Unchanged image and prompt, cache hits only | 4 | 651.4 → 46.0 | 652.1 → 46.7 |

The two-frame test used frames 85–110 and seed 42. The shorter long-context run used frames 110–135 and seed 71. The 120-observation run started at frame 0 with seed 42. Each excludes the first two turns from latency statistics. Long-context measurements cover appends before eviction. The fixed-image check used seven copies of frame 0 followed by frames 1, 2 and 85, with only turns 4–7 counted as cache hits. Peak MLX allocation on two-frame movement dropped from 12.42 to 11.72 GB. Reserving space for a long context raises peak allocation on the full run from 16.86 to 17.86 GB.

Across 182 turns, including startup and counting the two-frame replay once, all sampled tokens, parsed action slices and 2,169,325 compact verifier scores matched the baseline. These recordings overlap and do not establish accuracy on unseen scenes. Timing varies with other GPU activity. Active movement still exceeds a 200 ms action interval.

Two further runs checked different execution paths. The original BF16 checkpoint on frames 93–110 matched all 18 replies and 326,800 compact scores against its own BF16 baseline. Its 16 slides improved from 835.0 to 793.8 ms median. A separate 8-bit loopback test used the HTTP service and client on 14 frames from offset 110 with seed 71. All actions matched and the 12 slides improved from 799.7 to 710.9 ms median.

### Repeat the comparison

Use two local checkouts and a directory of numbered 720p PNGs such as `085.png`. Set `BASELINE`, `MODEL` and `FRAMES` to their paths. Run from the optimized checkout. The script reads local files and writes timing and comparison data without saving the images or model outputs.

```bash
python_bin=deploy/macos/.venv/bin/python
"$python_bin" experiment/benchmark_apple_replay.py --root "$BASELINE" \
    --model-path "$MODEL" --frames-dir "$FRAMES" --output baseline.json
"$python_bin" experiment/benchmark_apple_replay.py --reference baseline.json \
    --model-path "$MODEL" --frames-dir "$FRAMES" --output candidate.json
```

For the longer replay, add `--history 135 --offset 0 --frames 120` to both commands and choose fresh output filenames. The comparison checks model configuration, runtime versions, prompt, JPEG, sampled token IDs, parsed slices and all compact logits, including rejected draft suffixes.
