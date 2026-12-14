"""Use the first three batches for selection and the remaining 18 for evaluation."""

import csv
from collections import defaultdict
from statistics import median, geometric_mean
import sys


def key(row):
    return tuple(
        row[k]
        for k in ("graph", "rows", "cols", "plan", "steps", "traffic", "peak", "stages")
    )


repeat = {}
if len(sys.argv) > 2:
    with open(sys.argv[2]) as f:
        for row in csv.DictReader(f):
            repeat[key(row)] = median(float(row[f"ns{i}"]) for i in range(21))

groups = defaultdict(list)
with open(sys.argv[1]) as f:
    for row in csv.DictReader(f):
        samples = [float(row[f"ns{i}"]) for i in range(21)]
        cost = tuple(int(row[x]) for x in ("steps", "traffic", "peak", "stages"))
        groups[row["graph"], row["rows"], row["cols"]].append(
            (
                cost,
                int(row["plan"]),
                median(samples[:3]),
                repeat.pop(key(row)) if len(sys.argv) > 2 else median(samples[3:]),
                int(row["reps"]) * sum(samples[:3]) / 1e6,
            )
        )
if repeat:
    raise ValueError("unmatched repeat entries")
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(
    "graph rows cols budget default pilot fastest default_ns pilot_ns fastest_ns default_ratio pilot_ratio pilot_ms".split()
)
for budget in (None, 3):
    errors = [[], []]
    times = []
    for key, plans in groups.items():
        feasible = [p for p in plans if budget is None or p[0][2] <= budget]
        default = min(feasible)
        pilot = min(feasible, key=lambda p: p[2])
        best = min(feasible, key=lambda p: p[3])
        ratios = [p[3] / best[3] for p in (default, pilot)]
        for group, ratio in zip(errors, ratios):
            group.append(ratio)
        times.append(sum(p[4] for p in feasible))
        out.writerow(
            [
                *key,
                budget if budget is not None else "all",
                default[1],
                pilot[1],
                best[1],
                *[round(p[3], 3) for p in (default, pilot, best)],
                *[round(r, 4) for r in ratios],
                round(times[-1], 3),
            ]
        )
    for name, e in zip(("default", "pilot"), errors):
        print(
            budget,
            name,
            len(e),
            sum(x == 1 for x in e),
            sum(x <= 1.05 for x in e),
            round(geometric_mean(e), 4),
            round(max(e), 4),
            round(median(times), 2),
            file=sys.stderr,
        )
