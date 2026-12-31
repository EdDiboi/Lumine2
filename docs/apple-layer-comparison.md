# BF16 layer comparisons on the M5 Max

Keep the current settings. No candidate reduced median time relative to the paired controls in every warm test of its operation. A speedup in one layer does not establish a reduction in full prefill time. See the [separate full prefill measurements](apple-prefill-comparison.md) for that comparison.

The [timing data](apple-layer-timings.csv) cover 1,268 measured calls in 188 sets. The output hashes matched the references for 7,304,478,720 output values across those calls. The count includes repeated controls and all tested alternatives. Warm-up calls also had to match and are excluded from the count and CSV.

From the repository root, run `python3 experiment/summarize_apple_layers.py` with Python 3.10 or later to reproduce the tables. This command reads the CSV and checks the run order. Verifying numerical equivalence requires the original outputs.

The table below takes the smallest median increase in each warm row. It shows the range across the tested inputs. A different option may be closest on each row.

| Operation | Warm cases | Smallest increase per case (µs) |
|---|---:|---:|
| Recurrent update | 2 | +678.0 to +774.4 |
| Feed-forward block | 4 | +657.0 to +866.1 |
| Gate only | 2 | +108.0 to +189.4 |

## How to read the tables

All times are in microseconds. For each set, take the average of the two original calls, labeled `base` and `plain`. The reference column is the median of those averages. The gap is the median absolute difference between the two controls. Subtract the same-set reference from each alternative and take the median of those differences. Positive changes mean the alternative took longer. A cell gives the change followed by the number of sets in which it beat the reference.

The recurrent tests have 12 sets per row. The other tests have 14. In each row, every configuration occupied every position twice and immediately followed every other configuration twice within the sets. The first two sets were warm-ups and are excluded.

Each call builds a fresh graph. A host clock measures one synchronous MLX evaluation after construction. Output checks run outside the timed interval. The tests use original BF16 weights and seeded inputs. Feed-forward runs cross both layers with both lengths. The gate and recurrent tests use a different layer at each length, so layer and length effects cannot be separated there.

## Warm measurements

The GPU was idle before each trial. Every timed set starts after six extra calls of the original path for the recurrence and feed-forward tests, or four for the gate. Output checks run after the set. Other compute activity, paging and memory pressure are checked during the trial.

### Recurrent projection and update after warm-up

| Tokens | Layer | Reference | Gap | `ctrl16` | `packet` | `pair32` | `pair64` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 895 | 1 | 3981.0 | 153.9 | +905.8 (0) | +774.4 (0) | +1106.6 (0) | +1873.7 (0) |
| 896 | 30 | 4022.0 | 173.4 | +900.2 (0) | +678.0 (0) | +1062.0 (0) | +1961.4 (0) |

### Feed-forward block after warm-up

| Tokens | Layer | Reference | Gap | `slab64` | `slab64_shared` | `exchange64` | `exchange96` | `exchange128` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 895 | 13 | 7359.8 | 150.1 | +829.1 (0) | +2848.4 (0) | +1741.0 (0) | +1196.6 (0) | +5984.4 (0) |
| 895 | 30 | 5184.8 | 143.7 | +657.0 (0) | +2213.0 (0) | +1311.3 (0) | +1014.3 (0) | +4480.0 (0) |
| 896 | 13 | 7318.5 | 126.2 | +866.1 (0) | +2961.7 (0) | +1344.9 (0) | +1221.8 (0) | +6196.2 (0) |
| 896 | 30 | 7366.9 | 135.3 | +847.9 (0) | +2810.5 (0) | +1660.0 (0) | +1281.5 (0) | +6073.9 (0) |

### Gate product after warm-up

| Tokens | Layer | Reference | Gap | `flat4` | `g8` | `g4_scalar` | `g4_serial` | `g4_keys_early` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 895 | 13 | 6377.4 | 159.1 | +372.5 (0) | +108.0 (3) | +1778.6 (0) | +1648.2 (0) | +1405.9 (0) |
| 896 | 30 | 6367.9 | 114.4 | +528.6 (0) | +189.4 (2) | +1807.8 (0) | +1662.4 (0) | +1451.1 (0) |

## Sensitivity to pauses

These earlier trials had a pause before each set and checked outputs between calls. They include a large first-position penalty. The warm and paused runs also differ in output lifetimes and allocation limits. Compare options within one table. Neither cadence reproduces the whole service.

### Recurrent projection and update with pauses

| Tokens | Layer | Reference | Gap | `ctrl16` | `packet` | `pair32` | `pair64` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 895 | 1 | 5186.0 | 654.4 | +823.1 (3) | +429.3 (5) | +1799.5 (3) | +1366.8 (2) |
| 896 | 30 | 4777.8 | 614.0 | +594.2 (4) | +396.5 (4) | +1945.2 (2) | +1863.8 (1) |

### Feed-forward block with pauses

| Tokens | Layer | Reference | Gap | `slab64` | `slab64_shared` | `exchange64` | `exchange96` | `exchange128` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 895 | 13 | 6843.2 | 929.8 | +450.7 (5) | +2378.6 (4) | +1676.3 (3) | +392.2 (4) | +4778.3 (1) |
| 895 | 30 | 7038.5 | 1205.7 | +401.8 (6) | +2234.5 (3) | +1137.4 (3) | +812.4 (4) | +5161.5 (0) |
| 896 | 13 | 7368.5 | 659.9 | +738.1 (3) | +2677.1 (1) | +885.7 (5) | +1271.8 (4) | +5563.9 (0) |
| 896 | 30 | 6538.1 | 846.4 | +689.1 (4) | +2670.3 (4) | +1167.5 (3) | +1041.8 (4) | +5221.7 (0) |

## What each option changes

The original recurrent path uses five calls. The three-call control prepares the queries and keys in a separate call. The [two-call packet path](https://github.com/EdDiboi/Lumine2/commit/2e637a82cd798fedb9e7faab55ea17308fa92999) prepares them inside the update in blocks of 16 tokens. The 32- and 64-token experiments use 512 and 1,024 threads per group. Each test includes the first projection and compares both output halves, state, history and Z.

The feed-forward test covers residual packing, the gate and the down projection. The two [slab layouts](https://github.com/EdDiboi/Lumine2/commit/6dd3d2f527649f9c0eb0893290d79e5972312570) use direct or staged reads. The [exchange layouts](https://github.com/EdDiboi/Lumine2/commit/cbc529d7aa1b454b6eced247ee230ce8d6dcab5e) share 64, 96 or 128 channels between adjacent groups. The comparison checks the final BF16 output.

The gate-only test compares the original packed layout with a row-major control, an eight-group tile and three four-group variants that passed the release checks. The four-group variants use direct scalar stores, a store loop without unrolling or an early BF16 lookup. Input conversion is outside the clock. All 896 rows, including the padded row for 895 tokens, are compared in a common layout. Two four-group implementations that produced incorrect values were excluded before timing.
