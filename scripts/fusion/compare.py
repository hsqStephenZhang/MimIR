"""Measure both native kernels in the same process, excluding allocation and wrappers."""

import csv
import ctypes as ct
import random
import sys
import subprocess
from pathlib import Path
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
base = Path(sys.argv[1]).resolve()
out = base / "vs_inductor"
subprocess.run(
    [
        "clang++",
        "-O3",
        "-fPIC",
        "-shared",
        Path(__file__).with_name("timer.cpp"),
        "-o",
        out / "timer.so",
    ],
    check=True,
)
bench = ct.CDLL(str(out / "timer.so")).bench
bench.argtypes = [ct.c_int, ct.c_int] + [ct.c_void_p] * 5
bench.restype = ct.c_double
rng = random.Random(921)
torch.manual_seed(578)


def reference(x, g):
    if g == "chain":
        return x.sum(1).sum().reshape(1)
    if g == "broadcast":
        return (x + x.sum(1, keepdim=True)).flatten()
    y = x.square() if g.endswith("_sq") else x.relu()
    parts = [y.sum(1), y.amax(1)]
    if g.startswith("mixed"):
        parts.append(y.sum(0))
    return torch.cat(parts)


def measure(d, writer):
    g, r, c = d.name.rsplit("_", 2)
    r, c = int(r), int(c)
    n = r * c
    size = {"chain": 1, "broadcast": n}.get(
        g, 2 * r + (c if g.startswith("mixed") else 0)
    )
    mem = torch.empty(n + size)
    x = mem[:n].view(r, c)
    a, b, z = torch.empty(r), torch.empty(n if g == "broadcast" else r), torch.empty(c)
    ptrs = [v.data_ptr() for v in (mem, a, b, z)]
    ind = ct.CDLL((d / "inductor.path").read_text())
    kernels = [("inductor", -1, 4 if g.startswith("mixed") else 3, ind.kernel)]
    modes = ("torch", "refined") if "--refine" in sys.argv else ("torch", "strict")
    if "--tree" in sys.argv:
        modes = ("refined", "tree")
    if "--horizontal" in sys.argv:
        modes = ("tree", "horizontal")
    for mode in modes:
        src = (
            base
            / (mode if mode in ("refined", "tree", "horizontal") else "frontier")
            / d.name
        )
        lib = ct.CDLL(
            str(
                src / "torch.so"
                if mode in ("refined", "tree", "horizontal") or "--holdout" in sys.argv
                else d / f"{mode}.so"
            )
        )
        lib.cells.restype = ct.c_uint64
        assert lib.cells() == n + size
        for i in range((src / "entries.inc").read_text().count("void plan")):
            kernels.append((mode, i, 1, getattr(lib, f"plan{i}")))

    def run(j, reps):
        return bench(reps, kernels[j][2], kernels[j][3], *ptrs)

    # Uniform input for timing, independent Gaussian and special values for validation.
    timed = torch.empty_like(x).uniform_(-1, 1)
    special = torch.zeros_like(x)
    special[0, 0] = float("nan")
    special[1, 1] = float("inf")
    special[2, 2] = -float("inf")
    special[3, :] = -0.0
    probes = [timed, torch.randn_like(x), torch.randn_like(x), special]
    checks = [[] for _ in kernels]
    for data in probes:
        baseline = {}
        x.copy_(data)
        ref = reference(data.double(), g)
        eager = reference(data, g)
        for j in range(len(kernels)):
            for buf in (mem[n:], a, b, z):
                buf.fill_(1e30)
            run(j, 1)
            assert torch.allclose(x, data, rtol=0, atol=0, equal_nan=True)
            got = (
                mem[n:]
                if j
                else (
                    b[:size]
                    if g in ("chain", "broadcast")
                    else torch.cat([a, b, z])[:size]
                )
            )

            if "--pairs" in sys.argv and j:
                mode, index = kernels[j][:2]
                if mode == "tree":
                    baseline[index] = got.clone()
                elif mode == "horizontal":
                    expected = baseline.pop(index)
                    neq = ~torch.isclose(got, expected, rtol=0, atol=0, equal_nan=True)
                    if neq.any():
                        raise AssertionError(
                            "DIFF",
                            d.name,
                            index,
                            int(neq.sum()),
                            (got[neq] - expected[neq]).abs().max().item(),
                        )

            def mismatch(want):
                return ~torch.isclose(
                    got.double(), want.double(), rtol=1e-4, atol=1e-5, equal_nan=True
                )

            a64, a32 = mismatch(ref), mismatch(eager)
            bad = a64 | a32
            if bad.any():
                idx = bad.nonzero()[0].item()
                print(
                    d.name,
                    kernels[j][:2],
                    idx,
                    got[idx].item(),
                    ref[idx].item(),
                    eager[idx].item(),
                    flush=True,
                )
            checks[j].extend([a64.sum().item(), a32.sum().item()])
        if "--pairs" in sys.argv:
            assert not baseline
    if "--pairs" in sys.argv:
        return
    x.copy_(timed)
    reps = []
    for j in range(len(kernels)):
        count = 1
        while run(j, count) < 500000 and count < 2**21:
            count *= 2
        reps.append(count)
    samples = [[] for _ in kernels]
    order = list(range(len(kernels)))
    for k in range(25):
        rng.shuffle(order)
        for j in order:
            t = run(j, reps[j]) / reps[j]
            if k >= 2:
                samples[j].append(round(t, 3))
    for j, (mode, i, _, _) in enumerate(kernels):
        writer.writerow([g, r, c, mode, i, *checks[j], reps[j], *samples[j]])
    print(d.name, checks[0], max(map(sum, checks)), flush=True)


if "--pairs" in sys.argv and "--horizontal" not in sys.argv:
    raise SystemExit("--pairs requires --horizontal")

with (Path("/dev/null") if "--pairs" in sys.argv else out / sys.argv[2]).open("w") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(
        ["graph", "rows", "cols", "mode", "plan"]
        + [
            f"{p}_{ref}"
            for p in ["timed", "normal1", "normal2", "special"]
            for ref in ["fp64", "eager"]
        ]
        + ["reps"]
        + [f"ns{i}" for i in range(23)]
    )
    dirs = sorted(p.parent for p in out.glob("*/wrapper.py"))
    assert len(dirs) == (24 if "--holdout" in sys.argv else 48)
    if "reverse" in sys.argv:
        dirs.reverse()
    for d in dirs:
        measure(d, writer)
