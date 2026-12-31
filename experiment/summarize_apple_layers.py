"""Recompute the paired layer comparisons in docs using the standard library."""

import argparse
from collections import Counter, defaultdict
import csv
from itertools import pairwise
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parents[1] / "docs" / "apple-layer-timings.csv"
FIELDS = "study,cadence,tokens,layer,set,position,case,duration_ns".split(",")
OPTIONS = {
    "recurrence": ("ctrl16", "packet", "pair32", "pair64"),
    "mlp": ("slab64", "slab64_shared", "exchange64", "exchange96", "exchange128"),
    "gate": ("flat4", "g8", "g4_scalar", "g4_serial", "g4_keys_early"),
}
LAYERS = {"recurrence": (1, 30), "mlp": (13, 30), "gate": (13, 30)}


def read_trials(source):
    """Retain order metadata even when the CSV itself has been sorted."""
    data = csv.reader(source)
    if next(data, []) != FIELDS:
        raise ValueError("Unexpected layer timing columns")
    trials = defaultdict(lambda: defaultdict(dict))
    for line, row in enumerate(data, 2):
        if len(row) != len(FIELDS):
            raise ValueError(f"Invalid timing row at line {line}")
        study, cadence, tokens, layer, group, position, label, ns = row
        if study not in OPTIONS or cadence not in ("warm", "paused"):
            raise ValueError(f"Unknown study or cadence at line {line}")
        tokens, layer, group, position, ns = map(int, (tokens, layer, group, position, ns))
        if (tokens not in (895, 896) or layer not in LAYERS[study]
                or (study == "gate" and cadence != "warm")
                or (study != "mlp" and LAYERS[study][tokens - 895] != layer)):
            raise ValueError(f"Unknown test case at line {line}")
        if label not in ("base", "plain", *OPTIONS[study]) or not 0 < ns < 1_000_000_000:
            raise ValueError(f"Invalid label or latency at line {line}")
        trial = trials[study, cadence, tokens, layer][group]
        if position in trial:
            raise ValueError(f"Duplicate position at line {line}")
        trial[position] = (label, ns)
    if not trials:
        raise ValueError("No timing rows")
    return trials


def summarize(study, sets):
    """Validate a complete balanced run before forming within-set differences."""
    choices = ("base", "plain", *OPTIONS[study])
    size = len(choices)
    if sorted(sets) != list(range(1, 2 * size + 1)):
        raise ValueError("Missing or unexpected set")
    positions, transitions = Counter(), Counter()
    times = []
    for trial in sets.values():
        if sorted(trial) != list(range(1, size + 1)):
            raise ValueError("Missing or unexpected position")
        ordered = [trial[i] for i in sorted(trial)]
        values = dict(ordered)
        if set(values) != set(choices):
            raise ValueError("Each set needs one timing per configuration")
        labels = [name for name, _ in ordered]
        positions.update(enumerate(labels))
        transitions.update(pairwise(labels))
        times.append(values)
    for name in choices:
        if any(positions[j, name] != 2 for j in range(size)):
            raise ValueError("Unbalanced positions")
        if any(transitions[name, nxt] != 2 for nxt in choices if nxt != name):
            raise ValueError("Unbalanced transitions")

    controls = [(r["base"] + r["plain"]) / 2 for r in times]
    gap = median(abs(r["base"] - r["plain"]) for r in times)
    changes = {}
    for name in OPTIONS[study]:
        diffs = [r[name] - control for r, control in zip(times, controls)]
        changes[name] = (median(diffs) / 1000, sum(d < 0 for d in diffs))
    return median(controls) / 1000, gap / 1000, changes


def tables(source):
    trials = read_trials(source)
    lines = []
    for cadence in ("warm", "paused"):
        for study, options in OPTIONS.items():
            body = []
            for key, sets in sorted(trials.items()):
                if key[:2] != (study, cadence):
                    continue
                tokens, layer = key[2:]
                ref, gap, deltas = summarize(study, sets)
                cells = [f"{delta:+.1f} ({wins})" for delta, wins in deltas.values()]
                body.append(f"| {tokens} | {layer} | {ref:.1f} | {gap:.1f} | " + " | ".join(cells) + " |")
            if body:
                cols = " | ".join(f"`{name}`" for name in options)
                lines.extend([f"### {study} ({cadence})", "",
                              f"| Tokens | Layer | Reference | Gap | {cols} |",
                              "|" + "---:|" * (4 + len(options)), *body, ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=DATA)
    args = parser.parse_args()
    try:
        with args.path.open(encoding="utf-8", newline="") as src:
            print(tables(src))
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
