"""Repro of smoke 2493's failure (torch.compile of the bf16 plain encoder, chunk 32: inductor stride assert on
the LayerNorm statistics in the backward). Runs PlainImageEncoder fwd + bwd (grad checkpoint, as in training)
for several settings, each in a fresh process (no shared compile caches), and prints OK / the error.

    python scripts/bf16enc_compile_repro.py [--views 40] [--points 200000]
"""
import argparse
import subprocess
import sys
from pathlib import Path

CASES = {
    "bf16+CL+compile c32": dict(bf16=True, channels_last=True, chunk=32),
    "bf16+compile c32": dict(bf16=True, channels_last=False, chunk=32),
    "bf16+CL+compile c64": dict(bf16=True, channels_last=True, chunk=64),
    "fp32+compile c32": dict(bf16=False, channels_last=False, chunk=32),
}


MIXED = False
VARY = False


def child(case, views, points, steps=3):
    import time
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from models.image_encoder import PlainImageEncoder
    kw = CASES[case]
    torch.manual_seed(0)
    enc = PlainImageEncoder(chunk=kw["chunk"], grad_checkpoint=True, verbose=False).cuda()
    enc.set_speed(channels_last=kw["channels_last"], compile_stages=True, bf16=kw["bf16"])
    imgs = torch.randint(0, 256, (views, 3, 540, 960), dtype=torch.uint8, device="cuda")
    if MIXED:   # as after data/image_augment.py: a list, some views channel-last in memory (apply_color's movedim)
        imgs = [im.permute(1, 2, 0).contiguous().permute(2, 0, 1) if i % 3 else im.clone() for i, im in enumerate(imgs)]
    slot = torch.randint(0, views, (points,), device="cuda")
    uv = torch.rand(points, 2, device="cuda") * 2 - 1
    R = torch.randn(points, enc.out_channels, device="cuda")
    eager = None
    if VARY:   # as in training: a different view count every step (158, 161, 150, ...), checked against eager
        import copy
        eager = PlainImageEncoder(chunk=kw["chunk"], grad_checkpoint=True, verbose=False).cuda()
        eager.load_state_dict(enc.state_dict())
        eager.set_speed(bf16=kw["bf16"])
    counts = [views, views + 3, views - 8, views + 7, views - 18, views + 14, views - 21, views + 17, views + 10, views - 13] if VARY else [views] * steps
    for i, n in enumerate(counts):
        sl = torch.randint(0, n, (points,), device="cuda")
        im = imgs[:n] if not isinstance(imgs, list) else imgs[:n]
        if n > len(imgs):
            extra = torch.randint(0, 256, (n - len(imgs), 3, 540, 960), dtype=torch.uint8, device="cuda")
            im = list(imgs) + list(extra)
        torch.cuda.synchronize()
        t = time.perf_counter()
        enc.zero_grad(set_to_none=True)
        out = enc(im, sl, uv)
        (out * R).sum().backward()
        torch.cuda.synchronize()
        msg = f"  step {i} ({n} views): {time.perf_counter() - t:.2f} s"
        if eager is not None:
            eager.zero_grad(set_to_none=True)
            oe = eager(im, sl, uv)
            (oe * R).sum().backward()
            g = min(torch.nn.functional.cosine_similarity(a.grad.flatten(), b.grad.flatten(), dim=0).item()
                    for a, b in zip(enc.parameters(), eager.parameters()))
            bad = [k for k, p_ in enc.named_parameters() if not torch.isfinite(p_.grad).all()]
            msg += f"  pad->{-(-(n % kw['chunk'] or kw['chunk']) // 8) * 8}  nonfinite grads: {bad[:3] or 'none'}"
            msg += f"  vs eager: fwd rel {((out - oe).norm() / oe.norm()).item():.2e}, worst grad cos {g:.5f}"
        print(msg, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", type=int, default=40)
    ap.add_argument("--points", type=int, default=200_000)
    ap.add_argument("--case", default=None)
    ap.add_argument("--mixed", action="store_true")
    ap.add_argument("--vary", action="store_true")
    ap.add_argument("--only", default=None, help="comma list of case names")
    a = ap.parse_args()
    global MIXED, VARY
    MIXED, VARY = a.mixed, a.vary
    if a.case:
        child(a.case, a.views, a.points)
        return
    for case in (a.only.split(",") if a.only else CASES):
        print(f"== {case}", flush=True)
        r = subprocess.run([sys.executable, __file__, "--case", case, "--views", str(a.views),
                            "--points", str(a.points)] + (["--mixed"] if a.mixed else []) + (["--vary"] if a.vary else []), capture_output=True, text=True)
        print(r.stdout, end="")
        if r.returncode:
            err = [l for l in r.stderr.splitlines() if "Error" in l or "error" in l][-2:]
            print("  FAILED:", " | ".join(err)[:400])
        else:
            print("  OK")


if __name__ == "__main__":
    main()
