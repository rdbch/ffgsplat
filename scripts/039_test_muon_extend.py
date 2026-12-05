"""Checks of the 039 `optimizer.muon_extend` (Muon on every weight it can take), with a checkpoint's
config (e.g. 037's 2312 smoke):

 flag off  the optimizer groups are the ones the run was built with (Muon 0 + fused 0 main matrices,
           AdamW 30 tensors; Utonia AdamW 199 / Muon 74; ConvNeXt AdamW 62 for 037's model);
 flag on   every parameter in exactly one group; the new groups (Utonia convs, ConvNeXt, stem convs,
           hypercolumn + image MLP input) hold what they should; one real optimizer step (forward,
           backward, step at step 2000, encoders trainable) leaves every parameter finite and the
           Muon guard silent; the flattened polar factor of a Utonia conv / the ConvNeXt downsampling
           conv / a 4-D test tensor matches the exact one (SVD) and has singular values near 1.

    python scripts/039_test_muon_extend.py --config_from <ckpt> [--max_points N] [key=value ...]
"""
import argparse

import torch
from omegaconf import OmegaConf

from core.trainer_dl3dv import DL3DVTrainConfig, TrainerDL3DV
from others.muon_optimizer import polar_express

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)


def build(args, overrides, extend):
    saved = torch.load(args.config_from, map_location="cpu", weights_only=False)["config"]
    cfg = OmegaConf.merge(OmegaConf.structured(DL3DVTrainConfig), saved, OmegaConf.from_dotlist(overrides))
    cfg.wandb.mode = "disabled"
    cfg.data.train_num_workers = 0
    cfg.dl3dv.points_in_workers = False
    cfg.trainer.output_dir = "results/_muon_extend_test"
    cfg.trainer.random_bkgd = False
    cfg.optimizer.muon_extend = extend
    t = TrainerDL3DV(cfg)
    t.build_dataloaders(); t.build_model(); t.build_optimizer(); t.model.train()
    return t


def groups_of(t):
    return {g.get("tag"): (len(g["params"]), sum(p.numel() for p in g["params"]), g.get("use_muon", True),
                           g.get("muon_flatten", False)) for g in t.optimizer.param_groups}


def polar_quality(name, G, steps):
    """Polar Express vs the exact polar factor on the input's singular directions: with M = U S V^T,
    f_i = u_i^T X v_i should be ~1 wherever s_i / ||M||_F is above the polynomials' design floor
    (1e-3); directions below it are left partly unorthogonalized (reported, not failed)."""
    M = G.reshape(G.shape[0], -1).float()
    if M.shape[0] > M.shape[1]:
        M = M.T
    X = polar_express(M.cuda(), steps=steps).float().cpu().double()
    U, S, Vh = torch.linalg.svd(M.double(), full_matrices=False)
    f = torch.einsum("ij,ik,kj->j", U, X, Vh.T)
    rel = S / M.double().norm()
    above = rel >= 1e-3
    good = ((f > 0.7) & (f < 1.3))[above]
    frac = good.float().mean().item() if above.any() else 1.0
    check(f"polar of {name} {tuple(M.shape)}: directions above the floor orthogonalized", frac > 0.98,
          f"({frac * 100:.1f} % of {int(above.sum())} in [0.7, 1.3]; f median {f[above].median().item():.3f}; "
          f"{int((~above).sum())} of {len(S)} directions below the floor, f there median "
          f"{(f[~above].median().item() if (~above).any() else float('nan')):.3f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config_from", required=True)
    ap.add_argument("--max_points", type=int, default=0)
    args, overrides = ap.parse_known_args()

    off = build(args, overrides, False)
    g_off = groups_of(off)
    print(" flag off groups:", {k: v[:2] for k, v in g_off.items()})
    check("flag off: no 039 groups", not ({"muon_conv", "encoder_conv_muon", "convnext_muon"} & set(g_off)))
    check("flag off: main AdamW 30 tensors, Muon 0 (as in 2317)", g_off["adamw"][0] == 30 and g_off["muon"][0] == 0,
          f"(adamw {g_off['adamw'][:2]}, muon {g_off['muon'][:2]})")
    check("flag off: Utonia AdamW 199 / Muon 74, ConvNeXt AdamW 62 (as in 2317)",
          g_off["encoder_adamw"][0] == 199 and g_off["encoder_muon"][0] + g_off["encoder_muon_qkv"][0] == 74
          and g_off["convnext"][0] == 62)
    del off
    torch.cuda.empty_cache()

    t = build(args, overrides, True)
    g_on = groups_of(t)
    print(" flag on groups:", {k: (v[0], f"{v[1] / 1e6:.3f}M", "muon" if v[2] else "adamw") for k, v in g_on.items()})
    ids = {}
    for gi, g in enumerate(t.optimizer.param_groups):
        for p in g["params"]:
            ids.setdefault(id(p), []).append(gi)
    bad = [n for n, p in t.model.named_parameters() if len(ids.get(id(p), [])) != 1]
    check("flag on: every parameter in exactly one group", not bad, f"({len(bad)} not: {bad[:5]})")
    check("flag on: Utonia convs / ConvNeXt / stem convs on Muon (flattened)",
          all(k in g_on and g_on[k][2] and g_on[k][3] for k in ("encoder_conv_muon", "convnext_muon", "muon_conv")))
    muon_total = sum(v[1] for v in g_on.values() if v[2])
    adamw_total = sum(v[1] for v in g_on.values() if not v[2])
    print(f"    Muon {muon_total / 1e6:.2f}M params, AdamW {adamw_total / 1e6:.2f}M "
          f"(flag off: Muon {sum(v[1] for v in g_off.values() if v[2]) / 1e6:.2f}M, "
          f"AdamW {sum(v[1] for v in g_off.values() if not v[2]) / 1e6:.2f}M)")
    names = {id(p): n for n, p in t.model.named_parameters()}
    for g in t.optimizer.param_groups:
        if g.get("tag") in ("adamw", "encoder_adamw", "convnext"):
            big = sorted(((p.numel(), names[id(p)]) for p in g["params"]), reverse=True)[:4]
            print(f"    largest left on AdamW in {g['tag']}: {big}")

    # One real step.
    torch.manual_seed(0)
    b = next(t._train_batches())
    scene = t.scenes[int(b["scene"][0])]
    b["means"], b["feat"], b["pos_radius"], b["cull_keep_frac"] = t._train_points(scene, b)
    b["utonia_scale"] = getattr(scene, "utonia_scale", 1.0)
    if args.max_points and len(b["means"]) > args.max_points:
        idx = torch.randperm(len(b["means"]), generator=torch.Generator().manual_seed(0))[:args.max_points]
        b["means"], b["feat"] = b["means"][idx], b["feat"][idx]
    t.step = 2000
    t._set_encoder_frozen(); t._set_image_encoder_frozen()
    t.optimizer.zero_grad(set_to_none=True)
    part = t._forward_backward(b, 1.0, log_image=False)
    grads = {g.get("tag"): [p.grad for p in g["params"] if p.grad is not None] for g in t.optimizer.param_groups}
    check("gradients reach the new Muon groups", all(grads.get(k) for k in ("encoder_conv_muon", "convnext_muon", "muon_conv")),
          f"({ {k: len(grads.get(k) or []) for k in ('encoder_conv_muon', 'convnext_muon', 'muon_conv')} })")
    before = {id(p): p.detach().clone() for g in t.optimizer.param_groups if g.get("muon_flatten") for p in g["params"]}
    t.optimizer.step()
    torch.cuda.synchronize()
    fin = all(torch.isfinite(p).all().item() for p in t.model.parameters())
    rep = t.optimizer.pop_guard_report()
    check("one optimizer step: all parameters finite, guard silent", fin and not (rep or {}).get("skipped"),
          f"(loss {part['loss']:.4f}; guard {rep})")
    moved = [((p - before[id(p)]).norm() / before[id(p)].norm().clamp_min(1e-12)).item()
             for g in t.optimizer.param_groups if g.get("muon_flatten") for p in g["params"] if p.grad is not None]
    check("flattened Muon weights moved by a small step", moved and max(moved) < 0.05 and min(moved) > 0,
          f"(relative change {min(moved):.2e}-{max(moved):.2e})")

    # Polar quality of flattened matrices (the momentum buffers after the step).
    steps = t.cfg.optimizer.muon_polar_steps
    for tag in ("encoder_conv_muon", "convnext_muon"):
        g = next(g for g in t.optimizer.param_groups if g.get("tag") == tag)
        p = max((p for p in g["params"] if p.ndim > 2 and p in t.optimizer.state), key=lambda p: p.numel())
        polar_quality(f"{tag} {names[id(p)]}", t.optimizer.state[p]["momentum_buffer"].cpu(), steps)
    polar_quality("random [64, 3, 3, 3, 32]", torch.randn(64, 3, 3, 3, 32), steps)
    print("ALL PASS" if ok else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
