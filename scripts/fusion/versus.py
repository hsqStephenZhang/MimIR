"""Choose on process one, evaluate on process two. Exclude groups failing either numerical check."""

import csv
import sys
from collections import defaultdict
from statistics import median, geometric_mean


def load(path):
    groups = defaultdict(dict)
    bad = set()
    with open(path) as f:
        for x in csv.DictReader(f):
            key = x["graph"], x["rows"], x["cols"]
            if any(int(v) for k, v in x.items() if k.endswith(("_fp64", "_eager"))):
                bad.add(key)
            groups[key][x["mode"], int(x["plan"])] = median(
                float(x[f"ns{i}"]) for i in range(23)
            )
    return groups, bad


horizontal = "--horizontal" in sys.argv
tree = horizontal or "--tree" in sys.argv
if not tree:
    with open(sys.argv[3]) as file:
        choices = {
            (x["graph"], x["rows"], x["cols"]): int(x["default"])
            for x in csv.DictReader(file)
            if x["budget"] == "all"
        }

a, bad1 = load(sys.argv[1])
b, bad2 = load(sys.argv[2])
assert a.keys() == b.keys()
refine = "--refine" in sys.argv
main, control = ("refined", "torch") if refine else ("torch", "strict")
if tree:
    main, control = "tree", "refined"
if horizontal:
    main, control = "horizontal", "tree"
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(
    f"graph rows cols valid ind_ns {main}_plan {main}_ns {main}_ratio {control}_plan {control}_ns {control}_ratio oracle_ratio first_ratio".split()
    + ([] if tree else ["default_ratio"])
)
stats = defaultdict(list)
for key, x in sorted(a.items()):
    y = b[key]
    assert x.keys() == y.keys()
    valid = key not in bad1 | bad2
    ind = ("inductor", -1)

    def pick(mode, source):
        return min((k for k in x if k[0] == mode), key=source.get)

    t, s = pick(main, x), pick(control, x)
    ts = y[ind] / y[t]
    ss = y[ind] / y[s]
    oracle = y[ind] / y[pick(main, y)]
    first = x[ind] / x[t]
    if not tree:
        default = y[ind] / y["torch", choices[key]]
    writer.writerow(
        [
            *key,
            int(valid),
            round(y[ind], 3),
            t[1],
            round(y[t], 3),
            round(ts, 4),
            s[1],
            round(y[s], 3),
            round(ss, 4),
            round(oracle, 4),
            round(first, 4),
            *([] if tree else [round(default, 4)]),
        ]
    )
    stats["all"].append(ts)
    if valid:
        for name, value in [
            (main, ts),
            (control, ss),
            ("oracle", oracle),
            ("first", first),
            *([] if tree else [("default", default)]),
            (key[0], ts),
        ]:
            stats[name].append(value)
        if refine or tree:
            stats["new_vs_old"].append(ts / ss)
            stats["gain_" + key[0].removesuffix("_sq")].append(ts / ss)
        stats["multiple8" if int(key[2]) % 8 == 0 else "tail"].append(ts)
        stats["family_" + key[0].removesuffix("_sq")].append(ts)
        if int(key[1]) > 7:
            stats["without_small"].append(ts)
for name, v in stats.items():
    print(
        name,
        len(v),
        sum(x > 1 for x in v),
        sum(x > 1.05 for x in v),
        sum(x < 1 / 1.05 for x in v),
        *[round(f(v), 4) for f in [geometric_mean, median, min, max]],
        file=sys.stderr,
    )
