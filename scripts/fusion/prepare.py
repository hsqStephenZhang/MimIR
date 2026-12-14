"""Build both MimIR modes and match actual Inductor native objects by source."""

import os
import sys
import re
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

base = Path(sys.argv[1]).resolve()
cache = Path(os.environ["TORCHINDUCTOR_CACHE_DIR"])
sources = [(f, f.read_text()) for f in cache.glob("*/*.main.cpp")]


def build(d):
    dest = base / "vs_inductor" / d.name
    wrapper = (dest / "wrapper.py").read_text()
    kernels = re.findall(r"cpp_pybinding\(.*?, r'''(.*?)'''\)", wrapper, re.S)
    assert len(kernels) == 1, d
    matches = [p.with_suffix(".so") for p, s in sources if kernels[0].strip() in s]
    assert len(matches) == 1, (d, matches)
    (dest / "inductor.path").write_text(str(matches[0]))
    args = "arg0_1, buf0, buf1" + (", buf2" if d.name.startswith("mixed") else "")
    assert re.findall(r"^        cpp_fused_\w+\((.*?)\)", wrapper, re.M) == [args]
    ret = (
        "buf1, "
        if d.name.startswith(("broadcast", "chain"))
        else args.split(", ", 1)[1] + ", "
    )
    assert f"return ({ret})" in wrapper
    subprocess.run(
        [
            base / "bin/mim",
            "-p",
            "opt",
            d / "graph.mim",
            "-X",
            "sched:math=strict",
            "-p",
            "ll",
            "-X",
            "ll:o=strict.ll",
            "-o",
            "strict.mim",
        ],
        cwd=dest,
        check=True,
    )
    torch = (d / "graph.ll").read_text()
    (dest / "torch.ll").write_text(torch)
    for name in ("strict", "torch"):
        ll = (dest / f"{name}.ll").read_text()
        assert not re.search(r"\b(fast|reassoc|nnan|ninf)\b", ll)
        if name != "torch":
            assert " contract " not in ll
        subprocess.run(
            [
                "clang++",
                "-O3",
                "-march=native",
                "-fPIC",
                "-shared",
                "-fopenmp",
                "-Wno-override-module",
                f"{name}.ll",
                "-o",
                f"{name}.so",
            ],
            cwd=dest,
            check=True,
        )
    print(d.name, flush=True)


with ThreadPoolExecutor(4) as pool:
    list(
        pool.map(
            build, sorted(p.parent for p in (base / "frontier").glob("*/graph.mim"))
        )
    )
