"""Generate a standalone SM86 GEMM timing payload using the current MimIR build."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
CASES = [
    (128, 128, 64, 32, 32),
    (128, 128, 32, 64, 32),
    (128, 128, 64, 64, 32),
    (128, 64, 64, 32, 32),
    (64, 128, 32, 64, 32),
    (64, 64, 32, 32, 32),
    (64, 128, 32, 32, 32),
    (128, 128, 64, 32, 16),
    (128, 64, 64, 32, 64),
]


SMALL = [
    CASES[0],
    CASES[5],
    CASES[6],
    (128, 64, 32, 32, 32),
    (64, 64, 32, 16, 32),
    (32, 64, 16, 32, 32),
    (64, 32, 32, 16, 32),
    (32, 64, 16, 32, 64),
    (64, 32, 32, 16, 64),
    (32, 32, 16, 16, 32),
    (32, 32, 16, 16, 64),
    (16, 32, 16, 16, 32),
    (32, 16, 16, 8, 32),
    (64, 64, 32, 32, 64),
]


def choose_3090(m, n, candidates):
    # Grow to 128x128 once the grid fills >=4 waves at occ=2 (> 2048^2).
    # Medium square shapes (512^2..2048^2) stay at 64x64 for high SM occupancy;
    # narrow shapes (32xN, Mx32) use 32x64/64x32 with BK=64.
    area = m * n
    order = [(128, 128), (64, 64), (32, 64) if n >= m else (64, 32), (32, 32)]
    if area <= 128**2:
        order.insert(0, (32, 16))
    for bm, bn in order:
        if (bm, bn) == (128, 128) and area <= 2048**2:
            continue
        if bm * bn > 1024 and area < 64 * bm * bn:
            continue
        options = [s for s in candidates if s[:2] == (bm, bn)]
        if options:
            depth = 2 if (bm, bn) == (128, 128) else 3
            panel = (
                64 if (bm * bn <= 2048 or (bm == bn == 64 and area <= 512**2)) else 32
            )
            return min(options, key=lambda s: (s[4] != panel, s[5] != depth))
    return candidates[0]


def compile_case(task):
    (M, N, K), shape = task
    spec = (HERE / "gemm.mim.in").read_text()
    params = dict(DIM_M=M, DIM_N=N, DIM_K=K)
    if shape is None:
        # One CTA per row. Lanes stride by the team size until column N.
        spec = spec[: spec.index("let warp =")] + (HERE / "tail.mim.in").read_text()
        threads, blocks, smem = 128, M, 0
        name = f"{M}x{N}x{K}_simt"
    else:
        m, n, x, y, k, stages = shape
        params.update(BM=m, BN=n, WM=x, WN=y, BK=k, STAGES=stages)
        smem = 2 * stages * (m * k + k * n)
        threads = m * n * 32 // (x * y)
        blocks = M * N // (m * n)
        name = f"{M}x{N}x{K}_b{m}x{n}w{x}x{y}k{k}s{stages}"
    work = out / name
    work.mkdir(parents=True, exist_ok=True)
    params["THREADS"] = threads
    for key, value in params.items():
        spec = spec.replace(key, str(value))
    (work / "gemm.mim").write_text(spec)
    with (work / "compile.log").open("w") as log:
        subprocess.run(
            [
                mim,
                "-p",
                "opt",
                "-p",
                "gpu",
                "gemm.mim",
                "-p",
                "nvptx",
                "-X",
                "nvptx:sm=86",
                "-X",
                "nvptx:o=host.ll",
                "-X",
                "nvptx:o-dev=device.ll",
                "-o",
                "/dev/null",
            ],
            cwd=work,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    host = (work / "host.ll").read_text()
    launch = f"i32 {blocks}, i32 1, i32 1, i32 {threads}, i32 1, i32 1"
    if not any(
        launch in line and "cuLaunchKernel" in line for line in host.splitlines()
    ):
        raise ValueError(f"{name}: launch shape changed")
    ptx = (work / "gemm_dev.ptx").read_text()
    entries = re.findall(r"\.entry (kernel_\d+)\(", ptx)
    abi_bytes = 32 if shape is None else 48
    if len(entries) != 1 or entries[0] + f"_param_0[{abi_bytes}]" not in ptx:
        raise ValueError(f"{name}: expected one kernel with {abi_bytes} argument bytes")
    (payload / (name + ".ptx")).write_text(ptx.replace(entries[0], "gemm_kernel"))
    dyns = smem if smem > 49152 else 0
    return name, blocks, threads, dyns


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--size", type=int, default=2048)
    group.add_argument("--shapes", nargs="+", help="MxNxK triples")
    parser.add_argument("--stages", type=int, nargs="+", choices=(2, 3, 4, 5, 6))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--tile",
        type=int,
        nargs=5,
        metavar=("BM", "BN", "WM", "WN", "BK"),
        help="Pin one of the known schedule tiles for stage comparisons",
    )
    mode.add_argument("--small", action="store_true")
    mode.add_argument(
        "--auto-3090",
        action="store_true",
        help="Generate one schedule per shape, using guarded SIMT for unsupported tiles",
    )
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    try:
        dims = (
            [tuple(map(int, d.split("x"))) for d in args.shapes]
            if args.shapes
            else [(args.size,) * 3]
        )
        if any(len(d) != 3 for d in dims):
            raise ValueError
    except ValueError:
        parser.error("Expected MxNxK triples")
    if args.stages is None:
        args.stages = [2, 3] if args.auto_3090 else [2]
    if len(set(args.stages)) != len(args.stages):
        parser.error("Duplicate stage count")
    mim = args.build.resolve() / "bin/mim"
    out = (
        args.build.resolve()
        / "sgpu-bench"
        / ("suite" if args.shapes else str(args.size))
    )
    if args.tile:
        if tuple(args.tile) not in CASES + SMALL:
            parser.error("Unknown tile, choose a tuple from CASES or SMALL")
        out = out.with_name(out.name + "-tile")
    elif args.auto_3090:
        out = out.with_name(out.name + "-auto")
    elif args.stages != [2]:
        out = out.with_name(out.name + "-pipeline")
    payload = out / "payload"

    tiles = SMALL if args.small or args.auto_3090 else CASES
    if args.tile:
        tiles = [tuple(args.tile)]
    tasks = {}
    for M, N, K in dims:
        candidates = [
            (*s, depth)
            for s in tiles
            for depth in args.stages
            if 2 * (s[0] + s[1]) * s[4] * depth <= 101376 and K >= depth * s[4]
            if not (M % s[0] or N % s[1] or K % s[4])
        ]
        if any(x * y > 2**30 - 1 for x, y in [(M, N), (N, K), (M, K)]):
            parser.error("Benchmark matrix exceeds the 32-bit byte count limit")
        if not candidates and args.auto_3090 and min(M, N, K) > 0:
            tasks[M, N, K] = [None]
            continue
        if min(M, N, K) <= 0 or not candidates:
            parser.error(f"No aligned schedule for {M}x{N}x{K}")
        tasks[M, N, K] = (
            [choose_3090(M, N, candidates)] if args.auto_3090 else candidates
        )
    payload.mkdir(parents=True, exist_ok=True)
    with (
        ThreadPoolExecutor(args.jobs) as pool,
        (payload / "kernels.txt").open("w") as manifest,
        (payload / "cases.inc").open("w") as f,
    ):
        results = pool.map(compile_case, [(d, s) for d in tasks for s in tasks[d]])
        for (m, n, k), candidates in tasks.items():
            cases = [next(results) for _ in candidates]
            for name, _, _, _ in cases:
                print(name + ".ptx", file=manifest)
            print(
                '{ const char* names[] = {"cublas", '
                + ", ".join(f'"{c[0]}"' for c in cases)
                + "};",
                file=f,
            )
            for i, key in enumerate(["blocks", "threads", "dyns"], 1):
                print(
                    "const int "
                    + key
                    + "[] = {0, "
                    + ", ".join(str(c[i]) for c in cases)
                    + "};",
                    file=f,
                )
            print(
                f"failed |= measure(blas, {m}, {n}, {k}, names, blocks, threads, dyns); }}",
                file=f,
            )
    for name in ["bench.cpp", "run.sh"]:
        shutil.copyfile(HERE / name, payload / name)
    print(payload)
