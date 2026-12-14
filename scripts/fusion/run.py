"""Generate and execute every frontier candidate, using one binary per graph and shape."""

import csv
import os
from pathlib import Path
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

here = Path(__file__).resolve().parent
src = here.parents[1]
build = Path(sys.argv[1]).resolve()
cpu = int(sys.argv[2])
mim = build / "bin/mim"
horizontal = "--horizontal" in sys.argv
tree = horizontal or "--tree" in sys.argv
refine = tree or "--refine" in sys.argv
flags = (
    [
        "-X",
        f"sched:refine={3 if horizontal else 2 if tree else 1}",
        "-X",
        "sched:math=torch",
    ]
    if refine
    else []
)
out = build / (
    "horizontal"
    if horizontal
    else "tree"
    if tree
    else "refined"
    if refine
    else "frontier"
)
out.mkdir(exist_ok=True)
shapes = [
    (7, 31),
    (32, 128),
    (127, 65),
    (64, 512),
    (128, 32),
    (65, 127),
    (512, 64),
    (256, 256),
]
if "--holdout" in sys.argv:
    shapes = [(96, 96), (384, 128), (192, 255), (32, 1024)]
cases = [
    (g, r, c)
    for r, c in shapes
    for g in ("siblings", "mixed", "siblings_sq", "mixed_sq", "broadcast", "chain")
]


def graph(g, rows, cols):
    values = ["sched.input dims"]

    def add(d, op, args, red="none", comb="sum"):
        values.append(
            f"sched.compute ({d}, sched.ops.{op}, {args}, {red}, sched.combs.{comb})"
        )

    if g.startswith(("siblings", "mixed")):
        if g.endswith("_sq"):
            add("dims", "mul", "sched.list (rx, rx)")
        else:
            add("dims", "relu", "sched.one rx")
        add("sched.one r", "id", "sched.one rp", "sched.one c")
        add("sched.one r", "id", "sched.one rp", "sched.one c", "max")
        if g.startswith("mixed"):
            add("sched.one c", "id", "sched.one rp", "sched.one r")
        axes = "sched.list (sched.ax r, sched.ax c)"
    else:
        add("sched.one r", "id", "sched.one rx", "sched.one c")
        if g == "broadcast":
            add("dims", "add", "sched.list (rx, rp)")
        else:
            add("none", "id", "sched.one rp", "sched.one r")
        axes = "sched.one (sched.ax r)"
    n = len(values)
    outputs = (
        "sched.one 2_3"
        if n == 3
        else "sched.list (" + ", ".join(f"{i}_{n}" for i in range(2, n)) + ")"
    )
    text = f"""plugin core;
plugin mem;
plugin sched;
let (r,c) = (0_2,1_2);
let dims = sched.list (r,c);
let none = sched.list @0 @(Idx 2) ();
let rx: sched.Access ({n},2) = sched.access (0_{n}, sched.list (sched.ax r, sched.ax c));
let rp: sched.Access ({n},2) = sched.access (1_{n}, {axes});
"""
    for i, v in enumerate(values):
        text += f"let v{i}: sched.Val ({n},2) = {v};\n"
    vs = ", ".join(f"v{i}" for i in range(n))
    return (
        text
        + f"let sp = sched.spec (sched.list ({rows},{cols}), sched.list ({vs}), {outputs});\n"
    )


def compile_case(case):
    g, r, c = case
    d = out / f"{g}_{r}_{c}"
    d.mkdir(exist_ok=True)
    spec = graph(g, r, c)
    path = d / "graph.mim"
    path.write_text(
        spec
        + "let (pr,n,a,b,h,t) = sched.fusion_plan (sp,0);\nextern fun count (): Nat = return n;\n"
    )
    dump = subprocess.check_output([mim, *flags, path, "-o", "-"], text=True)
    count = int(re.search(r"extern fun count .*?return (\d+);", dump, re.S)[1])
    code = spec + "extern fun cells (): Nat = return (sched.arena (sched.naive sp));\n"
    decl = 'extern "C" uint64_t cells();\n'
    kernels = {"reference": "(sched.naive sp)", "outputs": "(sched.outputs sp)"}
    entries = []
    for i in range(count):
        fields = [f"{f}{i}" for f in ("steps", "traffic", "peak", "stages")]
        code += (
            f"let (prog{i}, n{i}, {', '.join(fields)}) = sched.fusion_plan (sp,{i});\n"
        )
        for f in fields:
            code += f"extern fun get_{f} (): Nat = return {f};\n"
            decl += f'extern "C" uint64_t get_{f}();\n'
        kernels[f"plan{i}"] = f"prog{i}"
        entries.append(
            "{" + f"plan{i}, " + ", ".join(f"get_{f}()" for f in fields) + "}"
        )
    for name, prog in kernels.items():
        code += f"extern con {name} (mm: mem.M 0, base: sched.Flat, return: Cn mem.M 0) = return (sched.exec_arena {prog} (mm, base));\n"
        decl += f'extern "C" void {name}(float*);\n'
    path.write_text(code)
    (d / "entries.inc").write_text(
        decl + "Entry entries[] = {" + ", ".join(entries) + "};\n"
    )
    subprocess.run(
        [
            mim,
            *flags,
            "-p",
            "opt",
            path,
            "-p",
            "ll",
            "-X",
            "ll:o=graph.ll",
            "-o",
            "out.mim",
        ],
        cwd=d,
        check=True,
    )
    if refine or "--compile-only" in sys.argv:
        subprocess.run(
            [
                "clang++",
                "-O3",
                "-march=native",
                "-fPIC",
                "-shared",
                "-fopenmp",
                "-Wno-override-module",
                "graph.ll",
                "-o",
                "torch.so",
            ],
            cwd=d,
            check=True,
        )
        print(d.name, count, flush=True)
        return d, count
    subprocess.run(
        [
            "clang++",
            "-std=c++20",
            "-O3",
            "-march=native",
            "-fopenmp",
            "-Wno-override-module",
            "-I.",
            "-I",
            src / "lit/sched",
            here / "bench.cpp",
            "graph.ll",
            "-o",
            "bench",
        ],
        cwd=d,
        check=True,
    )
    return d, count


if refine or "--compile-only" in sys.argv:
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(compile_case, cases))
    sys.exit(0)

if "--reuse" in sys.argv[3:]:
    dirs = []
    for g, r, c in cases:
        d = out / f"{g}_{r}_{c}"
        dirs.append((d, (d / "entries.inc").read_text().count("void plan")))
    filename = "repeat.csv"
else:
    with ThreadPoolExecutor(3) as pool:
        dirs = list(pool.map(compile_case, cases))
    filename = "samples.csv"
with (out / filename).open("w") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(
        ["graph", "rows", "cols", "plan", "steps", "traffic", "peak", "stages", "reps"]
        + [f"ns{i}" for i in range(21)]
    )
    for case, (d, count) in zip(cases, dirs):
        data = subprocess.check_output(
            ["taskset", "-c", str(cpu), "./bench"],
            cwd=d,
            env={**os.environ, "OMP_NUM_THREADS": "1"},
            text=True,
        )
        if len(data.splitlines()) != count:
            raise RuntimeError(f"Missing measurements for {case}")
        for i, line in enumerate(csv.reader(data.splitlines())):
            writer.writerow([*case, i, *line])
        print(case, "OK", flush=True)
