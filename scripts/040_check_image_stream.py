"""(040) Checks of the plain image encoder + geo_xattn fusion (modules only, no data).

    python scripts/040_check_image_stream.py            # small sizes, CPU or GPU
    python scripts/040_check_image_stream.py --bench    # + time / peak memory at 32 views 540x960, 1M points (GPU)

Checks: shapes; no-view points exactly zero (encoder) / exactly the `noview` vector (fusion);
gradients reach every encoder level, every level projection, the query and the level embedding;
gradient checkpointing and point chunking give the same outputs / gradients; the default ConvNeXt
encoder's state dict is unchanged by 040 (no new keys).
"""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.image_encoder import ConvNeXtImageEncoder, PlainImageEncoder  # noqa: E402
from models.image_fusion import LevelCrossAttention  # noqa: E402


def ok(cond, msg):
    print(("OK   " if cond else "FAIL ") + msg)
    if not cond:
        ok.failed = True


ok.failed = False


def inputs(V, H, W, P, dev, g):
    imgs = [torch.randint(0, 256, (3, H, W), generator=g, dtype=torch.uint8).to(dev) for _ in range(V)]
    slot = torch.randint(-1, V, (P,), generator=g).to(dev)
    slot[0] = -1
    uv = (torch.rand(P, 2, generator=g) * 2 - 1).to(dev)
    return imgs, slot, uv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = torch.Generator().manual_seed(0)
    torch.manual_seed(0)

    # ---- encoder ----
    enc = PlainImageEncoder(chunk=2, verbose=True).to(dev)
    imgs, slot, uv = inputs(5, 64, 96, 3000, dev, g)
    f = enc(imgs, slot, uv)
    ok(f.shape == (3000, 896), f"plain encoder output {tuple(f.shape)} == (3000, 896)")
    ok(bool((f[slot < 0] == 0).all()), "no-view points are exactly 0 in the encoder output")
    w = torch.randn_like(f)
    (f * w).sum().backward()
    ok(all(p.grad is not None and p.grad.abs().sum() > 0 for p in enc.parameters()),
       "every encoder parameter (all 6 levels) gets a gradient")
    g_ckpt = [p.grad.clone() for p in enc.parameters()]
    enc.zero_grad()
    enc.grad_checkpoint = False
    f2 = enc(imgs, slot, uv)
    (f2 * w).sum().backward()
    ok(torch.allclose(f, f2, atol=1e-5) and all(torch.allclose(x, p.grad, atol=1e-4, rtol=1e-3)
                                               for x, p in zip(g_ckpt, enc.parameters())),
       "encoder: checkpoint on/off give the same output and gradients")
    n = sum(p.numel() for p in enc.parameters())
    print(f"     plain encoder params {n / 1e6:.3f}M")

    # ---- fusion ----
    E, G = 1, 384
    fus = LevelCrossAttention(enc.level_channels, E, G, out_channels=384, chunk=700).to(dev)
    with torch.no_grad():
        fus.noview.normal_()   # non-zero, to check no-view rows are exactly it
    geom = torch.randn(3000, G, device=dev, requires_grad=True)
    extra = torch.randn(3000, E, device=dev)
    feat = torch.cat([extra, f.detach(), (slot < 0).float()[:, None]], 1).requires_grad_(True)
    out = fus(geom, feat)
    ok(out.shape == (3000, 384), f"fusion output {tuple(out.shape)} == (3000, 384)")
    ok(bool((out[slot < 0] == fus.noview).all()), "no-view points get exactly the learned noview vector")
    w = torch.randn_like(out)
    (out * w).sum().backward()
    named = dict(fus.named_parameters())
    need = [k for k in named if k.startswith(("level_proj.", "query_proj.", "level_emb", "cross_blocks.", "out_proj"))]
    ok(all(named[k].grad is not None and named[k].grad.abs().sum() > 0 for k in need),
       f"gradients reach all level projections, the query, the level embedding and both blocks ({len(need)} tensors)")
    ok(bool((feat.grad[slot < 0] == 0).all()) and feat.grad[slot >= 0].abs().sum() > 0,
       "no gradient into the image features of no-view points; non-zero for the others")
    g1 = {k: p.grad.clone() for k, p in named.items() if p.grad is not None}
    fus.zero_grad()
    fus.chunk, fus.grad_checkpoint = 10 ** 9, False
    out2 = fus(geom, feat)
    (out2 * w).sum().backward()
    ok(torch.allclose(out, out2, atol=1e-5) and all(torch.allclose(g1[k], named[k].grad, atol=1e-4, rtol=1e-3)
                                                   for k in g1),
       "fusion: chunks + checkpoint vs one pass give the same output and gradients")
    print(f"     fusion params {sum(p.numel() for p in fus.parameters()) / 1e6:.3f}M")

    # ---- backward compatibility: default ConvNeXt encoder state dict ----
    cnx = ConvNeXtImageEncoder(pretrained=False, verbose=False)
    keys = set(cnx.state_dict())
    ok(cnx.level_channels == [3, 96, 192] and not any("level" in k for k in keys),
       "ConvNeXt encoder: level_channels [3, 96, 192], no new state-dict keys")

    if a.bench and dev.type == "cuda":
        for name, V, P in (("encoder 32 views 540x960", 32, 1_000_000),):
            enc = PlainImageEncoder(chunk=32, verbose=False).to(dev)
            fus = LevelCrossAttention(enc.level_channels, 0, 384, out_channels=384).to(dev)
            imgs, slot, uv = inputs(V, 540, 960, P, dev, g)
            geom = torch.randn(P, 384, device=dev, requires_grad=True)
            for it in range(2):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                t0 = time.perf_counter()
                f = enc(imgs, slot, uv)
                t1 = time.perf_counter()
                out = fus(geom, torch.cat([f, (slot < 0).float()[:, None]], 1))
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                out.square().mean().backward()
                torch.cuda.synchronize()
                t3 = time.perf_counter()
                peak = (torch.cuda.max_memory_allocated() - base) / 2 ** 30
                print(f"BENCH {name}, {P} points (iter {it}): encoder fwd {t1 - t0:.2f}s, fusion fwd {t2 - t1:.2f}s, "
                      f"backward {t3 - t2:.2f}s, peak +{peak:.1f} GiB")
                enc.zero_grad(); fus.zero_grad(); geom.grad = None
                del f, out
    print("ALL OK" if not ok.failed else "SOME CHECKS FAILED")
    sys.exit(1 if ok.failed else 0)


if __name__ == "__main__":
    main()
