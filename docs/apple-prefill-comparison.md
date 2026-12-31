# Active language prefill on the M5 Max

Keep the default packed BF16 path for these two inputs. None of the tested settings reduced mean latency at both lengths. The fastest of 320 timed calls took 201.086 ms. The results describe repeated calls on two fixed inputs. Service latency also depends on changes between frames and on other work on the device.

## Timings

A is the original path in each study. The other columns give the change in milliseconds from A in the same sets. A positive value means the option took longer. Each set contains four measured calls per option.

| Study | Tokens | Sets | Mean A (ms) | B − A | C − A | D − A |
|---|---:|---:|---:|---:|---:|---:|
| Rolling products | 895 | 2 | 202.034 | +0.719 | +0.276 | +0.329 |
| Rolling products | 896 | 1 | 202.040 | -0.162 | -0.004 | +0.417 |
| Paired layout | 895 | 3 | 201.745 | +20.094 | +63.222 | +7.245 |
| Paired layout | 896 | 2 | 202.643 | +19.914 | +63.688 | +7.173 |
| Gate and down | 895 | 3 | 201.743 | +1.593 | +0.084 | +1.814 |
| Gate and down | 896 | 2 | 201.904 | +1.736 | +0.468 | +1.952 |
| Recurrent update | 895 | 3 | 201.819 | +9.295 | +9.879 | +10.228 |
| Recurrent update | 896 | 2 | 201.979 | +10.053 | +10.379 | +10.141 |
| Attention | 895 | 1 | 201.578 | +1.874 | +2.348 | +0.015 |
| Attention | 896 | 1 | 201.792 | +2.110 | +2.048 | +0.002 |

## Settings

Prefix the variable names with `LUMINE_`. All calls used `LUMINE_PACKED_PREFILL=1`. Leave the optional variables unset for A. The attention study repeats A under a different label to measure variation.

| Study | CSV label | B | C | D |
|---|---|---|---|---|
| Rolling products | rolling | `PREFILL_GATE=rolling_square` | `PREFILL_DOWN=depth32_rolling` | B and C together |
| Paired layout | layout | `PREFILL_MLP=slab64` | `PREFILL_MLP=slab64_shared` | `PREFILL_MLP=rows4` |
| Gate and down | fixed | `PREFILL_GATE=depth32` | `PREFILL_DOWN=fixed` | B and C together |
| Recurrent update | recurrent | `GDN_JOINT=decay` | `GDN_JOINT=ctrl16` | `GDN_JOINT=ctrl32` |
| Attention | query | `QUERY_PANELS=1` | `QUERY_PANELS=compact` | Baseline repeat |

[Individual layer timings](apple-layer-comparison.md) cover the follow-up tests of recurrence, gate output and the feed-forward block.

## Method and checks

The Mac Studio ran MLX 0.32.5 with the original BF16 checkpoint. The rolling study used revision `ef91936`. The others used `6dd3d2f`. Each call started from the same prepared history for its input length, with separate mutable caches. Timings start after vision finishes and end before decoding. They exclude initialization, queueing, and verification.

Each set uses four warmup calls to check the intended dispatches, one extra call to balance the preceding configuration, and 16 timed calls. Every configuration occurs once in each of the four positions and follows each configuration once, including itself. Because the eight-set order blocks are incomplete, the direction and size of small differences are provisional.

Each accepted call matched the reference cache, verifier scores, sampled reply, action slices and random state. Checks covered 78,184,448 cache values and 6,175 scores at 895 tokens, and 78,299,136 values and 27,075 scores at 896 tokens. This is evidence for the measured inputs only.

The accepted sets covered 1,204 monitored intervals. Sets were discarded if other compute activity reached 0.8%, paging counters changed or memory and timing checks failed. Display activity was allowed.

The [per-call measurements](apple-prefill-timings.csv) list the study, set, token count, position, previous configuration, current configuration and latency. To reproduce each row, group by study and token count, take the arithmetic mean for each letter and subtract A from B, C and D before rounding.
