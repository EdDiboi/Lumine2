"""Compare two saved loopback reports on identical frames. No model or GPU is needed.

Deltas are candidate minus reference. Each pair is formed before taking a
percentile or testing the strict 200 ms target. GPU counters describe the
entire run and do not enter the latency calculation.
"""

import argparse
from contextlib import redirect_stdout
import json
import math
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .benchmark_apple_loopback import check
else:
    from benchmark_apple_loopback import check


def duration(ms):
    if type(ms) not in (int, float) or not math.isfinite(ms) or ms < 0:
        raise ValueError("Expected a finite, nonnegative duration")
    return ms


def timings(turn):
    server = turn["server"]
    active = duration(server["prefill_ms"])
    wait = server.get("queue_ms")
    prepare = turn.get("prepare_ms")
    return (active,
            None if wait is None else active + duration(wait),
            None if prepare is None else active + duration(prepare))


def rows(turn):
    server = turn["server"]
    n, cached = server.get("input_tokens"), server.get("cached_prefix_tokens")
    if n is None or cached is None:
        return None
    if type(n) is not int or type(cached) is not int or not 0 <= cached <= n:
        raise ValueError("Invalid token counts")
    return n - cached


def target_budget(samples):
    """Minimum uniform savings for a strict 200 ms target at the recorded precision."""
    def micros(ms):
        # Use the same rounding as paired(), including after adding queue time.
        return round(round(ms, 3) * 1000)

    def targets(required):
        # An unattainable slide sorts after all finite requirements.
        ordered = sorted(required, key=lambda x: math.inf if x is None else x)
        result = {}
        for percent in (90, 95, 100):
            rank = (percent * len(ordered) + 99) // 100
            value = ordered[rank - 1]
            result[f"{percent}%"] = None if value is None else value / 1000
        return result

    def savings(times):
        # Exactly 200.000 ms still misses.
        return targets(max(0, ms - 199999) for ms in times)

    def shared(active, queued, prepared):
        # Assume every microsecond saved in preparation removes up to one
        # microsecond of queue time. Neither stage can shrink below zero.
        excess = max(0, queued - 199999)
        overlap = min(queued - active, prepared - active)
        if excess > active + overlap:
            return None
        # The first min(active, overlap) microseconds help twice. After the
        # shorter stage runs out, only the longer one can help.
        return max((excess + 1) // 2, excess - min(active, overlap))

    active = [micros(t[0]) for t in samples]
    result = dict(prefill_saving_ms=savings(active), prefill_with_queue_saving_ms=None,
                  lost_to_queue=None, optimistic_shared_saving_ms=None)
    if all(t[1] is not None for t in samples):
        queued = [micros(t[1]) for t in samples]
        result.update(prefill_with_queue_saving_ms=savings(queued),
                      lost_to_queue=sum(a < 200000 <= q for a, q in zip(active, queued, strict=True)))
        if all(t[2] is not None for t in samples):
            prepared = [micros(t[2]) for t in samples]
            result["optimistic_shared_saving_ms"] = targets(
                shared(a, q, p) for a, q, p in zip(active, queued, prepared, strict=True)
            )
    return result


def paired(samples, *, budget=False):
    def distribution(times):
        # Match the loopback summary, including rounding after interpolation.
        return dict(p50_ms=round(float(np.median(times)), 3),
                    p95_ms=round(float(np.percentile(times, 95)), 3),
                    under_200_ms=sum(round(t, 3) < 200 for t in times))

    def scope(i):
        values = [(a[i], b[i]) for a, b in samples]
        if any(a is None or b is None for a, b in values):
            return None
        # Classify ties at the server's microsecond precision. For example,
        # 199.998 + 0.001 and 199.999 must be equal when a wait is added.
        pairs = [(round(a, 3), round(b, 3)) for a, b in values]
        changes = [round((b - a) * 1000) for a, b in pairs]
        return dict(
            reference=distribution([a for a, _ in values]),
            candidate=distribution([b for _, b in values]),
            median_delta_ms=round(float(np.median(changes)) / 1000, 4),
            faster=sum(delta < 0 for delta in changes),
            tied=sum(delta == 0 for delta in changes),
            slower=sum(delta > 0 for delta in changes),
            gained_under_200_ms=sum(b < 200 <= a for a, b in pairs),
            lost_under_200_ms=sum(a < 200 <= b for a, b in pairs),
        )

    result = dict(slides=len(samples), prefill=scope(0), prefill_with_queue=scope(1),
                  prefill_with_preparation=scope(2))
    if budget:
        result["budget_200_ms"] = dict(reference=target_budget([a for a, _ in samples]),
                                       candidate=target_budget([b for _, b in samples]))
    return result


def compare_prefill(reference, candidate, *, budget=False):
    if any("gap_ms" not in report for report in (reference, candidate)):
        raise ValueError("Provide two HTTP loopback reports")
    if any(report.get("summary", {}).get("trace_prefill") or any("prefill_calls" in t for t in report["turns"])
           for report in (reference, candidate)):
        raise ValueError("Use untraced loopback reports for timing comparisons")
    with redirect_stdout(sys.stderr):
        check(candidate, reference)
    samples = []
    groups = {}
    for a, b in zip(reference["turns"][2:], candidate["turns"][2:], strict=True):
        pair = timings(a), timings(b)
        samples.append(pair)
        groups.setdefault((rows(a), rows(b)), []).append(pair)
    if not samples:
        raise ValueError("No slides after the two startup frames")
    by_rows = None
    if all(None not in sizes for sizes in groups):
        by_rows = [dict(reference_rows=n, candidate_rows=m, **paired(group, budget=budget))
                   for (n, m), group in sorted(groups.items())]

    def load(report):
        gpu = report.get("summary", {}).get("gpu_accounting") or {}
        return dict(prepare_next_frame=report.get("prepare_next_frame"),
                    other_gpu_ms_per_second=gpu.get("other_gpu_ms_per_second"),
                    unmatched_clients=gpu.get("unmatched_clients"))

    return dict(gap_ms=reference["gap_ms"], reference=load(reference), candidate=load(candidate),
                **paired(samples, budget=budget), by_rows=by_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--budget", action="store_true",
                        help="Include active, fixed-queue and shared-stage savings for the strict 200 ms target")
    args = parser.parse_args()
    print(json.dumps(compare_prefill(json.loads(args.reference.read_text(encoding="utf-8")),
                                     json.loads(args.candidate.read_text(encoding="utf-8")),
                                     budget=args.budget), indent=2))
