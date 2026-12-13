#!/usr/bin/env python3
import ctypes
import json
import math
import os
import statistics
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

# ==============================================================================
# STRICT MATHEMATICAL FAIRNESS CONTROLS
# ==============================================================================
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
torch.backends.cudnn.benchmark = True

assert torch.cuda.is_available()
torch.cuda.init()
_ctx_init = torch.empty(1, device="cuda")
torch.cuda.synchronize()
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}")
print(
    f"Math flags: allow_tf32={torch.backends.cuda.matmul.allow_tf32}, "
    f"cudnn_tf32={torch.backends.cudnn.allow_tf32}, "
    f"fp16_reduced_red={torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction}"
)

# Load MimIR C++ CUDA Driver runner
HERE = Path(__file__).resolve().parent
lib = ctypes.CDLL(str(HERE / "libmimir_runner.so"))
lib.mimir_load.argtypes = [
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
]
lib.mimir_load.restype = ctypes.c_int
lib.mimir_launch_seq.argtypes = [
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_int,
    ctypes.c_uint64,
]
lib.mimir_launch_seq.restype = ctypes.c_int

manifest = json.loads((HERE / "manifest.json").read_text())
KIDS = {}
for kname, info in manifest.items():
    kid = lib.mimir_load(
        str(HERE / info["cubin"]).encode(),
        info["entry"].encode(),
        info["grid"],
        info["threads"],
        info["dyn_smem"],
        info["nptrs"],
    )
    assert kid >= 0, f"Failed to load {kname}"
    KIDS[kname] = kid


def make_seq_launcher(steps):
    """Bind device pointers to a sequence on the current CUDA stream."""
    n_steps = len(steps)
    stride = 64
    kids_arr = (ctypes.c_int * n_steps)(*[KIDS[kname] for kname, _ in steps])
    ptr_arr = (ctypes.c_uint64 * (n_steps * stride))()
    for s, (_, slot_map) in enumerate(steps):
        for slot, ten in slot_map.items():
            ptr_arr[s * stride + slot] = ten.data_ptr()

    def _run(_keep_alive=steps):
        stream = torch.cuda.current_stream().cuda_stream
        rc = lib.mimir_launch_seq(n_steps, kids_arr, ptr_arr, stride, stream)
        assert rc == 0

    return _run


def capture_cudagraph(fn):
    # Warmup on side stream as required by PyTorch CUDAGraph
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(5):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return lambda: g.replay()


def bench_candidates(title, candidates, reps=25, rounds=21, warmup=8):
    """Interleaved round-robin CUDA-event benchmark; returns dict[name -> median_us]."""
    names = list(candidates.keys())
    fns = [candidates[n] for n in names]
    times = {n: [] for n in names}
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    # Warmup all
    for fn in fns:
        for _ in range(warmup):
            fn()
    torch.cuda.synchronize()
    for r in range(rounds):
        for off in range(len(names)):
            idx = (r + off) % len(names)
            fn = fns[idx]
            start.record()
            for _ in range(reps):
                fn()
            end.record()
            end.synchronize()
            times[names[idx]].append(start.elapsed_time(end) * 1000.0 / reps)
    meds = {n: statistics.median(times[n]) for n in names}
    print(f"\n================ {title} ================")
    base = meds[names[0]]
    for n in names:
        us = meds[n]
        iqr = statistics.quantiles(times[n], n=4)
        print(
            f"  {n:28s}: {us:9.2f} us  (p25={iqr[0]:7.2f}, p75={iqr[2]:7.2f})  vs {names[0]}: {base / us:5.2f}x"
        )
    return meds


def check_err(label, got, ref):
    diff = (got.float() - ref.float()).abs()
    max_abs = diff.max().item()
    max_rel = (diff / (ref.float().abs() + 1e-6)).max().item()
    cos = F.cosine_similarity(
        got.float().reshape(-1), ref.float().reshape(-1), dim=0
    ).item()
    print(
        f"  [Verify {label}] max_abs={max_abs:.3e}, max_rel={max_rel:.3e}, cos={cos:.6f}"
    )
    return max_abs


def attention(N):
    H, D = 12, 64
    torch.manual_seed(200 + N)
    # Scale Q by 1/sqrt(D) into Q itself (or use scale=1.0 identically everywhere)
    q = (
        torch.randn(H, N, D, device="cuda", dtype=torch.float16) * (1.0 / math.sqrt(D))
    ).contiguous()
    k = (torch.randn(H, N, D, device="cuda", dtype=torch.float16) * 0.5).contiguous()
    kt = k.transpose(-2, -1).contiguous()  # The transpose is outside timing.
    v = (torch.randn(H, N, D, device="cuda", dtype=torch.float16) * 0.5).contiguous()
    out_mim = torch.empty(H, N, D, device="cuda", dtype=torch.float16)

    q4, k4, v4 = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)

    def flash():
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            return F.scaled_dot_product_attention(q4, k4, v4, scale=1.0)

    ref = flash().squeeze(0)
    run = make_seq_launcher([(f"fa{N}", {0: q, 1: kt, 2: v, 3: out_mim})])
    for _ in range(3):
        out_mim.fill_(float("nan"))
        run()
        assert check_err(f"attention {N}", out_mim, ref) < 0.002
    bench_candidates(
        f"attention {N}",
        {"flash": capture_cudagraph(flash), "MimIR": capture_cudagraph(run)},
    )


for N in (256, 512, 1024, 2048):
    attention(N)


def geglu():
    tag, M, D, Dff, up_k, dn_k = "Large", 2048, 512, 1024, "geglu", "residual"
    L = 4
    torch.manual_seed(100)
    x0 = (torch.randn(M, D, device="cuda", dtype=torch.float16) * 0.25).contiguous()
    w1s = [
        (
            torch.randn(D, Dff, device="cuda", dtype=torch.float16)
            * (0.5 / math.sqrt(D))
        ).contiguous()
        for _ in range(L)
    ]
    b1s_h = [
        (torch.randn(Dff, device="cuda", dtype=torch.float16) * 0.1).contiguous()
        for _ in range(L)
    ]
    b1s = [
        b.float().contiguous() for b in b1s_h
    ]  # Exact same FP16 values represented in FP32 for MimIR
    w3s = [
        (
            torch.randn(D, Dff, device="cuda", dtype=torch.float16)
            * (0.5 / math.sqrt(D))
        ).contiguous()
        for _ in range(L)
    ]
    w2s = [
        (
            torch.randn(Dff, D, device="cuda", dtype=torch.float16)
            * (0.5 / math.sqrt(Dff))
        ).contiguous()
        for _ in range(L)
    ]

    # Exact fair math: FP16 matmul (FP32 acc), GeLU(approximate='tanh'), FP16 H, FP16 down-proj + residual
    def geglu4_torch(
        x,
        w1_0,
        b1_0,
        w3_0,
        w2_0,
        w1_1,
        b1_1,
        w3_1,
        w2_1,
        w1_2,
        b1_2,
        w3_2,
        w2_2,
        w1_3,
        b1_3,
        w3_3,
        w2_3,
    ):
        for w1, b1, w3, w2 in [
            (w1_0, b1_0, w3_0, w2_0),
            (w1_1, b1_1, w3_1, w2_1),
            (w1_2, b1_2, w3_2, w2_2),
            (w1_3, b1_3, w3_3, w2_3),
        ]:
            g = F.gelu(x @ w1 + b1, approximate="tanh")
            u = x @ w3
            h = g * u
            x = (h @ w2) + x
        return x

    args_t = [x0]
    for layer in range(L):
        args_t.extend([w1s[layer], b1s_h[layer], w3s[layer], w2s[layer]])

    ref = geglu4_torch(*args_t)

    # MimIR ping-pong activation buffers (no allocation during forward)
    h_buf = torch.empty(M, Dff, device="cuda", dtype=torch.float16)
    xs_mim = [x0] + [
        torch.empty(M, D, device="cuda", dtype=torch.float16) for _ in range(L)
    ]
    steps = []
    for layer in range(L):
        steps.append(
            (
                up_k,
                {
                    0: xs_mim[layer],
                    1: w1s[layer],
                    2: b1s[layer],
                    3: w3s[layer],
                    4: h_buf,
                },
            )
        )
        steps.append(
            (dn_k, {0: h_buf, 1: w2s[layer], 2: xs_mim[layer], 3: xs_mim[layer + 1]})
        )
    mim_run = make_seq_launcher(steps)
    mim_run()
    torch.cuda.synchronize()
    err = check_err(f"GeGLU-4L {tag}", xs_mim[L], ref)
    assert err < 2e-3, f"GeGLU-4L {tag} mismatch: {err}"

    candidates = {
        "Eager": capture_cudagraph(lambda: geglu4_torch(*args_t)),
        "MimIR": capture_cudagraph(mim_run),
    }
    if os.getenv("COMPARE_COMPILE") == "1":
        compiled = torch.compile(geglu4_torch, mode="max-autotune")
        for _ in range(3):
            compiled(*args_t)
        candidates["max-autotune"] = lambda: compiled(*args_t)
    bench_candidates("GeGLU-4L", candidates, reps=8)


geglu()

L = 4
H, W, C = 56, 56, 64
torch.manual_seed(300)
# MimIR layout: x[H, W, C], dw[3, 3, C], pw[C_in, C_out]
x0_hwc = (torch.randn(H, W, C, device="cuda", dtype=torch.float32) * 0.3).contiguous()
dws_mim = [
    (torch.randn(3, 3, C, device="cuda", dtype=torch.float32) * 0.2).contiguous()
    for _ in range(L)
]
pws_mim = [
    (
        torch.randn(C, C, device="cuda", dtype=torch.float32) * (0.5 / math.sqrt(C))
    ).contiguous()
    for _ in range(L)
]

# Equivalent PyTorch channels_last NHWC tensors (exact same memory order!)
x0_cl = (
    x0_hwc.permute(2, 0, 1).unsqueeze(0).contiguous(memory_format=torch.channels_last)
)
dws_pt = [
    dw.permute(2, 0, 1).unsqueeze(1).contiguous(memory_format=torch.channels_last)
    for dw in dws_mim
]  # [C, 1, 3, 3]
pws_pt = [
    pw.t().unsqueeze(-1).unsqueeze(-1).contiguous(memory_format=torch.channels_last)
    for pw in pws_mim
]  # [C_out, C_in, 1, 1]


def convnet4_torch(x, d0, p0, d1, p1, d2, p2, d3, p3):
    for dw, pw in [(d0, p0), (d1, p1), (d2, p2), (d3, p3)]:
        x = F.relu(F.conv2d(x, dw, padding=1, groups=C))
        x = F.relu(F.conv2d(x, pw))
    return x


pt_args = [
    x0_cl,
    dws_pt[0],
    pws_pt[0],
    dws_pt[1],
    pws_pt[1],
    dws_pt[2],
    pws_pt[2],
    dws_pt[3],
    pws_pt[3],
]
ref_cl = convnet4_torch(*pt_args)
ref_hwc = ref_cl.squeeze(0).permute(1, 2, 0).contiguous()

xs_c = [x0_hwc] + [
    torch.empty(H, W, C, device="cuda", dtype=torch.float32) for _ in range(L)
]
steps_c = [
    ("conv", {0: xs_c[layer], 1: dws_mim[layer], 2: pws_mim[layer], 3: xs_c[layer + 1]})
    for layer in range(L)
]
mim_c = make_seq_launcher(steps_c)
mim_c()
torch.cuda.synchronize()
err = check_err("ConvNet-4L FP32", xs_c[L], ref_hwc)
assert err < 1e-4, f"ConvNet-4L FP32 mismatch: {err}"


bench_candidates(
    "ConvNet-4L",
    {
        "cuDNN": capture_cudagraph(lambda: convnet4_torch(*pt_args)),
        "MimIR": capture_cudagraph(mim_c),
    },
)
