"""Recover the unconstrained static choice from each compiled logical frontier."""

import csv
import ctypes as ct
from pathlib import Path
import sys

writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["graph", "rows", "cols", "budget", "default"])
for so in sorted(Path(sys.argv[1]).resolve().glob("frontier/*/torch.so")):
    lib = ct.CDLL(str(so))

    def cost(i):
        result = []
        for field in ("steps", "traffic", "peak", "stages"):
            f = getattr(lib, f"get_{field}{i}")
            f.restype = ct.c_uint64
            result.append(f())
        return result

    n = (so.parent / "entries.inc").read_text().count("void plan")
    writer.writerow([*so.parent.name.rsplit("_", 2), "all", min(range(n), key=cost)])
