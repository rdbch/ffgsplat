"""Checks of `input.image_encoder_bf16` (PlainImageEncoder.set_speed(bf16=True)) on random inputs, no data:

1. bilinear_gather(f32_grad=True) on a bf16 map: forward bit-identical to the old path; map gradient vs
   the fp32 truth (map.float() gathered), next to the old path's bf16-accumulated gradient.
2. Encoder fp32 vs bf16 (same weights, grad checkpoint on, as in training): per-level relative error of
   the per-point features, and per-parameter gradient cosine / relative norm, with a fixed random loss.
3. (indicative, MIG slice) encoder fwd+bwd time and peak memory: fp32, bf16, bf16 + channels_last.

    python scripts/bf16enc_check.py [--points 100000] [--views 16]
"""
import argparse
import copy
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.image_encoder import PlainImageEncoder, bilinear_gather  # noqa: E402

ok_all = True


def check(name, ok, detail):
    global ok_all
    ok_all &= bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def rel(a, b):
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def inputs(V, P, H=540, W=960, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    imgs = torch.randint(0, 256, (V, 3, H, W), dtype=torch.uint8, device="cuda", generator=g)
    slot = torch.randint(0, V, (P,), device="cuda", generator=g)
    slot[torch.rand(P, device="cuda", generator=g) < 0.05] = -1   # points without a view
    uv = torch.rand(P, 2, device="cuda", generator=g) * 2 - 1
    return imgs, slot, uv


def test_gather(P):
    torch.manual_seed(0)
    for n, C, h, w in ((4, 32, 540, 960), (4, 256, 17, 30)):   # L0 and L5 shapes
        base = torch.randn(n, C, h, w, device="cuda")
        slot = torch.randint(0, n, (P,), device="cuda")
        uv = torch.rand(P, 2, device="cuda") * 2 - 1
        R = torch.randn(P, C, device="cuda")
        m_old = base.bfloat16().requires_grad_()
        m_new = base.bfloat16().requires_grad_()
        m_ref = base.bfloat16().float().requires_grad_()
        o_old, o_new, o_ref = (bilinear_gather(m_old, slot, uv), bilinear_gather(m_new, slot, uv, f32_grad=True),
                               bilinear_gather(m_ref, slot, uv))
        check(f"gather fwd {C}x{h}x{w}", torch.equal(o_old, o_new), f"max |diff| {(o_old - o_new).abs().max().item():.2e}")
        for o, m in ((o_old, m_old), (o_new, m_new), (o_ref, m_ref)):
            (o * R).sum().backward()
        e_old, e_new = rel(m_old.grad.float(), m_ref.grad), rel(m_new.grad.float(), m_ref.grad)
        check(f"gather grad {C}x{h}x{w}", e_new <= e_old * 1.01 and e_new < 1e-2,
              f"rel err vs fp32 truth: f32_grad {e_new:.2e}, old bf16 path {e_old:.2e} "
              f"({P / (n * h * w):.2f} points per pixel)")


def run(enc, imgs, slot, uv, R):
    enc.zero_grad(set_to_none=True)
    out = enc(imgs, slot, uv)
    (out * R).sum().backward()
    return out.detach(), {k: p.grad.detach().clone() for k, p in enc.named_parameters()}


def test_encoder(V, P):
    torch.manual_seed(0)
    enc32 = PlainImageEncoder(chunk=V, grad_checkpoint=True, verbose=False).cuda()
    enc16 = copy.deepcopy(enc32)
    enc16.set_speed(bf16=True)
    imgs, slot, uv = inputs(V, P)
    R = torch.randn(P, enc32.out_channels, device="cuda")
    o32, g32 = run(enc32, imgs, slot, uv, R)
    o16, g16 = run(enc16, imgs, slot, uv, R)
    check("encoder output dtype", o16.dtype == torch.float32, str(o16.dtype))
    check("no-view points are zero", (o16[slot < 0] == 0).all().item(), "slot -1 rows")
    c0 = 0
    for k, c in enumerate(enc32.level_channels):
        e = rel(o16[:, c0:c0 + c], o32[:, c0:c0 + c])
        check(f"fwd level L{k} ({c} ch)", e < 3e-2, f"rel err {e:.2e}")
        c0 += c
    worst = (1.0, "")
    for k in g32:
        cos = torch.nn.functional.cosine_similarity(g16[k].flatten(), g32[k].flatten(), dim=0).item()
        e = rel(g16[k], g32[k])
        if cos < worst[0]:
            worst = (cos, f"{k}: cos {cos:.5f}, rel {e:.2e}")
        if not (cos > 0.99):
            check(f"grad {k}", False, f"cos {cos:.5f}, rel norm err {e:.2e}")
    check("grads (all params)", worst[0] > 0.99, f"worst {worst[1]}")


def test_compile(P, V=13):
    """Compiled (static shapes, chunk padded 13 -> 16 views) vs eager, both bf16: same features / grads
    up to rounding (inductor fuses LayerNorm / GELU differently)."""
    torch.manual_seed(0)
    eager = PlainImageEncoder(chunk=16, grad_checkpoint=True, verbose=False).cuda()
    comp = copy.deepcopy(eager)
    eager.set_speed(bf16=True)
    comp.set_speed(bf16=True, channels_last=True, compile_stages=True)
    imgs, slot, uv = inputs(V, P, seed=2)
    R = torch.randn(P, eager.out_channels, device="cuda")
    oe, ge = run(eager, imgs, slot, uv, R)
    oc, gc = run(comp, imgs, slot, uv, R)
    check("compile pad", comp.compile_pad == 8, f"compile_pad {comp.compile_pad}")
    check("compiled vs eager fwd", rel(oc, oe) < 2e-2, f"rel err {rel(oc, oe):.2e} ({V} views padded to 16)")
    worst = min(torch.nn.functional.cosine_similarity(gc[k].flatten(), ge[k].flatten(), dim=0).item() for k in ge)
    check("compiled vs eager grads", worst > 0.99, f"worst cos {worst:.5f}")


def bench(V, P, reps=5):
    print(f"\nencoder fwd+bwd, {V} views 540x960, {P} points, grad checkpoint (MIG slice: indicative only)")
    imgs, slot, uv = inputs(V, P, seed=1)
    base = None
    for name, kw in (("fp32", {}), ("bf16", dict(bf16=True)), ("bf16+CL", dict(bf16=True, channels_last=True))):
        torch.manual_seed(0)
        enc = PlainImageEncoder(chunk=V, grad_checkpoint=True, verbose=False).cuda()
        enc.set_speed(**kw)
        R = torch.randn(P, enc.out_channels, device="cuda")
        run(enc, imgs, slot, uv, R)   # warm-up (cuDNN algorithm choice)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        m0 = torch.cuda.memory_allocated()
        t = time.perf_counter()
        for _ in range(reps):
            run(enc, imgs, slot, uv, R)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t) / reps
        peak = (torch.cuda.max_memory_allocated() - m0) / 2**30
        base = base or dt
        print(f"  {name:8} {dt * 1e3:8.1f} ms  ({base / dt:.2f}x vs fp32)   peak above inputs {peak:6.2f} GiB")
        del enc
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", type=int, default=100_000)
    ap.add_argument("--views", type=int, default=16)
    ap.add_argument("--no-bench", action="store_true")
    a = ap.parse_args()
    print(f"torch {torch.__version__}, {torch.cuda.get_device_name()}")
    test_gather(a.points)
    test_encoder(a.views, a.points)
    test_compile(a.points)
    if not a.no_bench:
        bench(a.views, a.points)
    print("\nALL PASS" if ok_all else "\nSOME CHECKS FAILED")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
