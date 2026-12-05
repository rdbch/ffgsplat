#!/usr/bin/env python3
"""Do points in the same 0.005 voxel get the same embedding? (029, inference only)

    python scripts/029_voxel_collapse.py --ckpt <run>/ckpts/step_*.pt --scenes 07d9f972 ef59aac4

For each scene's fixed eval subset (as the trainer's eval): LitePT's grid coordinates
(floor((coord - min) / grid_size), as `Point.sparsify`), then for the points that share a
voxel with at least one other point, the spread inside the voxel of
    x0 (the backbone input), the stem output, LitePT's output, and the predicted
    Gaussian parameters (log-scale, opacity logit, sh0, offset),
as max_i ||f_i - mean_voxel(f)|| relative to the median distance of random point pairs.
~0 means "identical inside a voxel". Also: two forwards, to see the run-to-run noise.
"""
import argparse
import sys

import torch
from omegaconf import OmegaConf

from core.trainer import Point
from core.trainer_dl3dv import DL3DVTrainConfig, TrainerDL3DV


def spread(f, inv, multi, ref):
    """Median and 95th pct over multi-point voxels of max ||f_i - voxel mean|| / ref."""
    f = f.float()
    n_vox = int(inv.max()) + 1
    mean = torch.zeros(n_vox, f.shape[1], device=f.device).index_add_(0, inv, f)
    cnt = torch.bincount(inv, minlength=n_vox).clamp_min(1).unsqueeze(1)
    dev = (f - (mean / cnt)[inv]).norm(dim=1)
    vmax = torch.zeros(n_vox, device=f.device).scatter_reduce_(0, inv, dev, reduce="amax")[multi]
    r = vmax / ref
    return r.median().item(), r.quantile(0.95).item(), (r < 1e-4).float().mean().item()


def pair_ref(f, n=200_000):
    f = f.float()
    i, j = torch.randint(len(f), (2, n), device=f.device)
    return (f[i] - f[j]).norm(dim=1).median().clamp_min(1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--scenes", nargs="+", required=True)
    args, overrides = ap.parse_known_args()
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = OmegaConf.merge(OmegaConf.structured(DL3DVTrainConfig), ckpt["config"], OmegaConf.from_dotlist(overrides))
    cfg.trainer.output_dir = "/tmp/unused"
    trainer = TrainerDL3DV(cfg)
    names = [n for n in trainer.split["environment"] if any(n.startswith(p) for p in args.scenes)]
    built = {n: trainer._build_dl3dv_scene(n) for n in names}
    trainer.feature_channels = next(iter(built.values()))[1] + int(cfg.input.sky)
    trainer.build_model()
    model = trainer.model
    model.load_state_dict(ckpt["model"])
    model.eval()
    dev, gs = trainer.device, cfg.trainer.point_grid_size
    print(f"ckpt {args.ckpt} step {ckpt['step']}; skip {cfg.head.skip}; colour residual {cfg.head.color_residual}; grid {gs}")

    cap = {}
    model.backbone.embedding.register_forward_hook(lambda m, i, o: cap.__setitem__("stem", o.feat.detach().clone()))
    model.backbone.register_forward_hook(lambda m, i, o: cap.__setitem__("litept", o.feat.detach().clone()))
    if model.skip_proj is not None:
        model.skip_proj.register_forward_hook(lambda m, i, o: cap.__setitem__("x0", i[0].detach().clone()))

    for name in names:
        scene = built[name][0]
        view = trainer._eval_view(scene)
        coord, feat = view.means.to(dev), view.feat.to(dev)
        grid = torch.div(coord - coord.min(0).values, gs, rounding_mode="trunc").long()
        _, inv, counts = torch.unique(grid, dim=0, return_inverse=True, return_counts=True)
        multi = counts >= 2
        in_multi = multi[inv]
        print(f"\n[{name[:8]} {scene.environment}] {len(coord)} points, {len(counts)} voxels; "
              f"{in_multi.float().mean() * 100:.1f} % of the points share a voxel "
              f"({multi.sum().item()} voxels with ≥ 2, max {counts.max().item()} per voxel)")
        outs = []
        for rep in range(2):
            with torch.no_grad(), trainer._autocast():
                s = model(Point(coord=coord, feat=feat, grid_size=gs, offset=torch.tensor([len(coord)], device=dev)),
                          pos_radius=view.fixed_pos_radius)
            outs.append(({k: v.float() for k, v in s.items()}, {k: v.float() for k, v in cap.items()}))
        s, c = outs[0]
        x0 = c.get("x0", feat.float())          # without the skip: x0 = feat (+ PE), approximated by feat
        rows = [("x0 (input)", x0), ("stem output", c["stem"]), ("LitePT output", c["litept"]),
                ("log-scale", s["scales"]), ("opacity logit", s["opacities"][:, None]),
                ("sh0 (colour)", s["sh0"].flatten(1))]
        if "offsets" in s:
            rows.append(("offset Δ", s["offsets"]))
        print(f"  {'quantity':<16} {'median':>9} {'p95':>9} {'identical':>10}   (within-voxel spread / random-pair distance)")
        for lab, f in rows:
            med, p95, ident = spread(f, inv, multi, pair_ref(f))
            print(f"  {lab:<16} {med:9.4f} {p95:9.4f} {ident * 100:9.1f} %")
        noise = (outs[0][1]["litept"] - outs[1][1]["litept"]).norm(dim=1)
        print(f"  run-to-run |Δ LitePT output|: median {noise.median().item():.2e}, "
              f"points that changed: {(noise > 1e-5).float().mean() * 100:.1f} %, "
              f"of those in shared voxels: {(noise[in_multi] > 1e-5).float().mean() * 100:.1f} %, "
              f"in single voxels: {(noise[~in_multi] > 1e-5).float().mean() * 100:.1f} %")
        scene.eval_view = None
        torch.cuda.empty_cache()


if __name__ == "__main__":
    sys.exit(main())
