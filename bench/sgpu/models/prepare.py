"""Generate the fused-model benchmarks from Mim schedules for SM80 or SM86."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shutil
import subprocess

HERE = Path(__file__).resolve().parent


def generate(build, payload, name, sm):
    work = payload.parent / name
    work.mkdir(parents=True, exist_ok=True)
    if name.startswith("fa"):
        seq = int(name[2:])
        if sm == 80:
            cfg = {
                256: (32, 64, 16, 64),
                512: (64, 64, 16, 128),
                1024: (64, 128, 16, 128),
                2048: (128, 64, 32, 128),
            }
        else:
            cfg = {
                256: (64, 64, 16, 128),
                512: (64, 64, 16, 128),
                1024: (64, 32, 16, 128),
                2048: (64, 32, 16, 128),
            }
        br, bc, wm, nt = cfg[seq]
        spec = (HERE / "attention.mim.in").read_text()
        spec = (
            spec.replace("SEQ", str(seq))
            .replace("BRW", str(br))
            .replace("BCW", str(bc))
            .replace("WMW", str(wm))
            .replace("NTW", str(nt))
        )
    else:
        spec = (HERE / (name + ".mim.in")).read_text()
        if name == "geglu" and sm == 80:
            spec = spec.replace("sched.lit 3,", "sched.lit 4,", 1)
    (work / "model.mim").write_text(spec)
    cmd = [
        build / "bin/mim",
        "-p",
        "opt",
        "-p",
        "gpu",
    ]
    if name.startswith("fa"):
        cmd += ["-X", "sched:math=fast"]
    cmd += [
        "model.mim",
        "-p",
        "nvptx",
        "-X",
        f"nvptx:sm={sm}",
        "-X",
        "nvptx:o=host.ll",
        "-X",
        "nvptx:o-dev=device.ll",
        "-o",
        "out.mim",
    ]
    with (work / "compile.log").open("w") as log:
        subprocess.run(
            cmd,
            cwd=work,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    host = (work / "host.ll").read_text()
    ptx = (work / "model_dev.ptx").read_text()
    launches = re.findall(
        r"call i32 @cuLaunchKernel.*?i32 (\d+), i32 1, i32 1, i32 (\d+), i32 1, i32 1, i32 (\d+)",
        host,
    )
    entries = re.findall(r"\.entry (kernel_\d+)\(\s*\.param .*?_param_0\[(\d+)\]", ptx)
    if len(launches) != 1 or len(entries) != 1 or ptx.count(".entry ") != 1:
        raise ValueError(f"{name} requires one fused entry and one launch")
    entry, size = entries[0]
    grid, threads, smem = map(int, launches[0])
    slots = {
        int(off or 0) // 8
        for off in re.findall(
            r"ld.param.b64\s+[^,]+, \[" + entry + r"_param_0(?:\+(\d+))?\]", ptx
        )
    }
    if slots != set(range(5 if name == "geglu" else 4)) or int(size) > 512:
        raise ValueError(f"{name} unexpected buffer arguments {slots}")
    (payload / (name + ".ptx")).write_text(ptx)
    return dict(
        cubin=name + ".cubin",
        entry=entry,
        nptrs=int(size) // 8,
        grid=grid,
        threads=threads,
        dyn_smem=smem,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--sm", type=int, default=86, choices=[80, 86])
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    build = args.build.resolve()
    payload = build / f"sgpu-models-sm{args.sm}" / "payload"
    payload.mkdir(parents=True, exist_ok=True)
    names = ["fa256", "fa512", "fa1024", "fa2048", "conv", "geglu", "residual"]
    with ThreadPoolExecutor(args.jobs) as pool:
        manifest = dict(
            zip(
                names,
                pool.map(lambda name: generate(build, payload, name, args.sm), names),
                strict=True,
            )
        )
    (payload / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (payload / "arch.txt").write_text(f"sm_{args.sm}\n")
    for f in ["bench.py", "mimir_runner.cpp", "run.sh"]:
        shutil.copyfile(HERE / f, payload / f)
    print(payload)
