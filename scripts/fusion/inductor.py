"""Generate static FP32 CPU kernels and record the actual Inductor wrappers."""

from pathlib import Path
import sys
import torch
from torch._inductor.utils import run_and_get_code
from torch._inductor import config
from torch._inductor.cpp_builder import _get_ffast_math_flags

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.manual_seed(55)
assert not config.cpp.enable_unsafe_math_opt_flag
assert config.cpp.enable_floating_point_contract_flag == "off"
print(torch.__version__, _get_ffast_math_flags(), flush=True)
base = Path(sys.argv[1]).resolve()


def graph(x, g):
    if g == "chain":
        return (x.sum(1).sum(),)
    if g == "broadcast":
        return (x + x.sum(1, keepdim=True),)
    y = x * x if g.endswith("_sq") else x.relu()
    pair = (y.sum(1), y.amax(1))
    return pair + (y.sum(0),) if g.startswith("mixed") else pair


for d in sorted((base / "frontier").glob("*/graph.mim"))[
    int(sys.argv[2]) :: int(sys.argv[3])
]:
    g, r, c = d.parent.name.rsplit("_", 2)
    torch._dynamo.reset()
    x = torch.randn(int(r), int(c))
    out, code = run_and_get_code(
        torch.compile(graph, fullgraph=True, dynamic=False, backend="inductor"), x, g
    )
    torch.testing.assert_close(out, graph(x, g), atol=2e-4, rtol=2e-4)
    assert len(code) == 1
    dest = base / "vs_inductor" / d.parent.name
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "wrapper.py").write_text(code[0])
    print(d.parent.name, flush=True)
