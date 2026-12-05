"""spconv dtype / memory check (no ffgsplat): SubMConv3d forward + backward on a
surface-like sparse cloud, in fp32 / fp16 / bf16 (weights and features cast) and under
torch.autocast(bf16) with fp32 weights. Reports output dtype, peak memory above the
inputs (bytes per point) and time, for LitePT-like stems (kernel 5) and blocks (kernel 3).

    python spconv_dtype_test.py [--n 200000]
"""
import argparse
import time

import torch
import spconv
import spconv.pytorch as spc

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=200_000)
args = ap.parse_args()
dev = torch.device("cuda")
print(f"spconv {spconv.__version__}, torch {torch.__version__}, {torch.cuda.get_device_name()}")

# Surface-like voxels: a wavy height field z = f(x, y) on a 0.005 grid, unique coords.
g = torch.Generator().manual_seed(0)
side = int((args.n * 1.3) ** 0.5)
x, y = torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij")
x, y = x.flatten(), y.flatten()
z = (40 * torch.sin(x / 60.0) * torch.cos(y / 45.0) + 60).long()
keep = torch.randperm(len(x), generator=g)[: args.n]
idx = torch.stack([torch.zeros_like(x), x, y, z], 1)[keep].int()
idx = torch.unique(idx, dim=0).contiguous()
n = len(idx)
shape = [int(idx[:, i].max()) + 1 for i in (1, 2, 3)]
idx = idx.to(dev)
print(f"{n} voxels, spatial shape {shape}")


def run(cin, cout, k, dtype, autocast):
    torch.manual_seed(0)
    conv = spc.SubMConv3d(cin, cout, k, padding=k // 2, bias=False, indice_key="t").to(dev)
    wdtype = torch.float32 if autocast else dtype
    conv = conv.to(wdtype)
    feat = torch.randn(n, cin, device=dev, dtype=wdtype, requires_grad=True)
    torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    t = time.perf_counter()
    try:
        with torch.autocast("cuda", dtype=dtype, enabled=autocast):
            x = spc.SparseConvTensor(feat, idx, shape, 1)
            out = conv(x).features
        fwd_peak = torch.cuda.max_memory_allocated() - base
        held = torch.cuda.memory_allocated() - base
        out.float().square().mean().backward()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t
        peak = torch.cuda.max_memory_allocated() - base
        ok = bool(torch.isfinite(feat.grad).all()) and bool(torch.isfinite(conv.weight.grad).all())
        return (f"out {str(out.dtype):15s} held after fwd {held / n:7.0f} B/pt, fwd peak {fwd_peak / n:7.0f} B/pt, "
                f"fwd+bwd peak {peak / n:7.0f} B/pt ({peak / 2**30:5.2f} GiB), {dt * 1e3:7.1f} ms, grads finite {ok}")
    except Exception as e:  # noqa: BLE001
        return f"FAILED: {type(e).__name__}: {str(e).splitlines()[0][:200]}"
    finally:
        del conv, feat
        torch.cuda.empty_cache()


cases = [  # (name, cin, cout, k)
    ("stem small  91->36  k5", 91, 36, 5),
    ("stem wide  155->64  k5", 155, 64, 5),
    ("stem wide  155->64  k3", 155, 64, 3),
    ("block      64->64   k3", 64, 64, 3),
    ("dec block 128->128  k3", 128, 128, 3),
]
modes = [("fp32", torch.float32, False), ("fp16", torch.float16, False), ("bf16", torch.bfloat16, False),
         ("autocast bf16", torch.bfloat16, True), ("autocast fp16", torch.float16, True)]
for name, cin, cout, k in cases:
    print(f"\n== {name}  (plain activations: in {cin * 4} + out {cout * 4} B/pt in fp32)")
    for _ in range(2):  # first call per shape builds the indice pairs / tunes; report the second
        res = {m: run(cin, cout, k, dt, ac) for m, dt, ac in modes}
    for m in res:
        print(f"  {m:14s} {res[m]}")
