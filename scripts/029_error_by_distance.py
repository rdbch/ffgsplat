#!/usr/bin/env python3
"""Eval error by distance from the scene centre / camera (029, inference only).

    python scripts/029_error_by_distance.py --ckpts <run>/ckpts/step_001999.pt <run>/ckpts/step_059999.pt \
        [--groups eval_unseen eval_seen] [--scenes 07d9f972 ...] --out results/029_<tag>.json [key=value ...]

Question: on unseen scenes, does the model get better and better on the central part of
the scene while the far part stays bad? For every checkpoint (same run) and every eval
scene (its fixed eval subset of points, + sky with `input.sky`, exactly as the trainer's
eval) and every eval view:

- pixel geometry, **independent of the model** (so the bins are identical across
  checkpoints): z-buffer of all valid EDGS scene points (sky rows excluded) projected into
  the view, min-pooled 3x3, holes filled by a 9x9 min-pool; pixels without any point = the
  "empty" bin (sky / far background without EDGS points);
- each pixel's 3D point x (unprojected z-buffer depth) -> radial distance |x| / r (r = the
  PE radius the model used for this scene: fixed sigma radius, or the percentile radius of
  the eval subset) and camera distance |x - cam| / r;
- per bin: sum of squared error (mean over RGB), |error|, pixel count -> pooled PSNR;
  the same with the bins from the model's own rendered depth (RGB+ED, alpha > 0.5);
- per input point by radial bin: count, mean opacity, mean max scale.
Also the per-image PSNR (as logged in W&B) as a check. Results to `--out` (JSON), the
summary table to the log.
"""
import argparse
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from gsplat.rendering import rasterization
from omegaconf import OmegaConf

from core.trainer import Point
from core.trainer_dl3dv import DL3DVTrainConfig, TrainerDL3DV

RAD_EDGES = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, float("inf")]   # |x| / r
CAM_EDGES = [0.0, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, float("inf")]               # |x - cam| / r


def bin_labels(edges):
    return [f"{a:g}-{b:g}" for a, b in zip(edges[:-1], edges[1:])] + ["empty"]


def new_acc(edges):
    n = len(edges)                                   # len(edges) - 1 bins + "empty"
    return {"se": np.zeros(n), "ae": np.zeros(n), "count": np.zeros(n)}


def accumulate(acc, idx, se, ae):
    """idx: [P] long bin index (last = empty), se / ae: [P] per-pixel errors."""
    n = len(acc["count"])
    acc["se"] += torch.bincount(idx, weights=se.double(), minlength=n).cpu().numpy()
    acc["ae"] += torch.bincount(idx, weights=ae.double(), minlength=n).cpu().numpy()
    acc["count"] += torch.bincount(idx, minlength=n).cpu().numpy()


def finish(acc, edges):
    c = acc["count"]
    with np.errstate(divide="ignore", invalid="ignore"):
        mse = acc["se"] / c
        psnr = np.where(c > 0, -10 * np.log10(np.maximum(mse, 1e-12)), np.nan)
    return {"bins": bin_labels(edges), "psnr": psnr.tolist(), "l1": (acc["ae"] / np.maximum(c, 1)).tolist(),
            "pixel_frac": (c / max(c.sum(), 1)).tolist(), "count": c.tolist(), "se": acc["se"].tolist()}


def to_bins(d, edges, valid):
    idx = torch.bucketize(d, torch.tensor(edges[1:-1], device=d.device), right=True)
    return torch.where(valid, idx, torch.full_like(idx, len(edges) - 1))


@torch.no_grad()
def zbuffer(points, viewmat, K, h, w, near):
    """Nearest EDGS point depth per pixel (inf where none), min-pooled 3x3, holes by 9x9."""
    pc = points @ viewmat[:3, :3].T + viewmat[:3, 3]
    z = pc[:, 2]
    front = z > near
    pc, z = pc[front], z[front]
    uv = pc @ K.T
    u = torch.floor(uv[:, 0] / z).long()
    v = torch.floor(uv[:, 1] / z).long()
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    zb = torch.full((h * w,), float("inf"), device=points.device)
    zb.scatter_reduce_(0, v[ok] * w + u[ok], z[ok], reduce="amin")
    zb = zb.view(1, 1, h, w)
    big = torch.finfo(zb.dtype).max
    zf = torch.where(torch.isinf(zb), torch.full_like(zb, big), zb)
    z3 = -F.max_pool2d(-zf, 3, stride=1, padding=1)
    z9 = -F.max_pool2d(-zf, 9, stride=1, padding=4)
    out = torch.where(z3 < big, z3, z9)
    return torch.where(out < big, out, torch.full_like(out, float("inf")))[0, 0]


def unproject(depth, K, c2w):
    """[H, W] depth (z) -> world points [H*W, 3] and camera-distance [H*W]."""
    h, w = depth.shape
    vs, us = torch.meshgrid(torch.arange(h, device=depth.device), torch.arange(w, device=depth.device), indexing="ij")
    pix = torch.stack([us + 0.5, vs + 0.5, torch.ones_like(us, dtype=torch.float32)], -1).float().view(-1, 3)
    rays = pix @ torch.linalg.inv(K).T
    d = depth.reshape(-1, 1)
    d = torch.where(torch.isfinite(d), d, torch.zeros_like(d))
    xc = rays * d
    xw = xc @ c2w[:3, :3].T + c2w[:3, 3]
    return xw, xc.norm(dim=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpts", nargs="+", required=True, help="checkpoints of one run")
    ap.add_argument("--groups", nargs="+", default=["eval_unseen", "eval_seen"])
    ap.add_argument("--scenes", nargs="*", default=None, help="hash prefixes (default: all of the groups)")
    ap.add_argument("--out", required=True)
    args, overrides = ap.parse_known_args()

    ckpts = [torch.load(p, map_location="cpu", weights_only=False) for p in args.ckpts]
    cfg = OmegaConf.merge(OmegaConf.structured(DL3DVTrainConfig), ckpts[0]["config"], OmegaConf.from_dotlist(overrides))
    cfg.trainer.output_dir = "/tmp/unused"
    trainer = TrainerDL3DV(cfg)
    names = [(g, n) for g in args.groups for n in trainer.split[g]]
    if args.scenes:
        names = [(g, n) for g, n in names if any(n.startswith(p) for p in args.scenes)]
    built = {n: trainer._build_dl3dv_scene(n) for _, n in names}
    trainer.feature_channels = next(iter(built.values()))[1] + int(cfg.input.sky)
    trainer.build_model()
    model, device = trainer.model, trainer.device
    near, far = cfg.trainer.near_plane, cfg.trainer.far_plane
    grid = cfg.trainer.point_grid_size
    steps = [c["step"] for c in ckpts]
    print(f"run {cfg.wandb.name}\nsteps {steps}; sky {cfg.input.sky}; pos_radius {cfg.input.pos_radius}; "
          f"{len(names)} scenes", flush=True)

    results = {"run": cfg.wandb.name, "ckpts": args.ckpts, "steps": steps, "rad_edges": RAD_EDGES,
               "cam_edges": CAM_EDGES, "scenes": {}}
    for group, name in names:
        t0 = time.time()
        scene = built[name][0]
        trainer._load_points(scene)
        geo = scene.means[: len(scene.means) - scene.num_sky].to(device)      # all valid scene points
        view = trainer._eval_view(scene)
        scene.means = scene.feat = None
        coord, feat = view.means.to(device), view.feat.to(device)
        is_sky = feat[:, -1] > 0.5 if cfg.input.sky else torch.zeros(len(coord), dtype=torch.bool, device=device)
        res = {"group": group, "environment": scene.environment, "num_points": len(coord),
               "num_geo_points": len(geo), "by_step": {}}

        # Pixel geometry from the EDGS points: once per scene, shared by all checkpoints.
        views = []
        for batch in scene.eval_loader:
            for i in range(len(batch["image"])):
                c2w, K = batch["camtoworld"][i].to(device), batch["K"][i].to(device)
                gt = batch["image"][i].to(device).float() / 255.0
                h, w = gt.shape[:2]
                zb = zbuffer(geo, torch.linalg.inv(c2w), K, h, w, near)
                xw, cam_d = unproject(zb, K, c2w)
                views.append({"c2w": c2w, "K": K, "gt": gt, "xw": xw, "cam_d": cam_d,
                              "valid": torch.isfinite(zb).reshape(-1)})
        del geo

        for ckpt, step in zip(ckpts, steps):
            model.load_state_dict(ckpt["model"])
            model.eval()
            sh_degree = min(step // cfg.trainer.sh_degree_interval, cfg.head.sh_degree)
            with torch.no_grad(), trainer._autocast():
                point = Point(coord=coord, feat=feat, grid_size=grid, offset=torch.tensor([len(coord)], device=device))
                s = model(point, pos_radius=view.fixed_pos_radius)
            s = {k: v.float() for k, v in s.items()}
            r = float(view.fixed_pos_radius) if view.fixed_pos_radius is not None else float(model.pos_radius)
            splats = {"means": coord + s["offsets"] if "offsets" in s else coord, "quats": s["quats"],
                      "scales": torch.exp(s["scales"]), "opacities": torch.sigmoid(s["opacities"]),
                      "colors": torch.cat([s["sh0"], s["shN"]], dim=1)}

            # Per input point, by radial bin (sky points separately).
            prad = to_bins(coord.norm(dim=1) / r, RAD_EDGES, torch.ones(len(coord), dtype=torch.bool, device=device))
            pts = {}
            for tag, m in (("scene", ~is_sky), ("sky", is_sky)):
                if not m.any():
                    continue
                n = len(RAD_EDGES)
                cnt = torch.bincount(prad[m], minlength=n).double()
                op = torch.bincount(prad[m], weights=splats["opacities"][m].double(), minlength=n)
                sc = torch.bincount(prad[m], weights=splats["scales"][m].amax(1).double(), minlength=n)
                pts[tag] = {"count": cnt.tolist(), "opacity_mean": (op / cnt.clamp_min(1)).tolist(),
                            "scale_max_mean": (sc / cnt.clamp_min(1)).tolist()}

            acc = {"rad": new_acc(RAD_EDGES), "cam": new_acc(CAM_EDGES),
                   "rad_rendered": new_acc(RAD_EDGES), "cam_rendered": new_acc(CAM_EDGES)}
            img_psnr = []
            with torch.no_grad():
                for v in views:
                    h, w = v["gt"].shape[:2]
                    out, alpha, _ = rasterization(
                        **{k: splats[k] for k in ("means", "quats", "scales", "opacities", "colors")},
                        viewmats=torch.linalg.inv(v["c2w"])[None], Ks=v["K"][None], width=w, height=h,
                        sh_degree=sh_degree, near_plane=near, far_plane=far, render_mode="RGB+ED")
                    rgb = out[0, ..., :3].clamp(0, 1)
                    diff = rgb - v["gt"]
                    se = (diff ** 2).mean(-1).reshape(-1)
                    ae = diff.abs().mean(-1).reshape(-1)
                    img_psnr.append(float(-10 * torch.log10(se.mean().clamp_min(1e-12))))
                    accumulate(acc["rad"], to_bins(v["xw"].norm(dim=1) / r, RAD_EDGES, v["valid"]), se, ae)
                    accumulate(acc["cam"], to_bins(v["cam_d"] / r, CAM_EDGES, v["valid"]), se, ae)
                    # Same with the model's own expected depth (alpha > 0.5).
                    rd = out[0, ..., 3]
                    rvalid = (alpha[0, ..., 0] > 0.5).reshape(-1)
                    xw, cam_d = unproject(torch.where(rvalid.view(h, w), rd, torch.full_like(rd, float("inf"))),
                                          v["K"], v["c2w"])
                    accumulate(acc["rad_rendered"], to_bins(xw.norm(dim=1) / r, RAD_EDGES, rvalid), se, ae)
                    accumulate(acc["cam_rendered"], to_bins(cam_d / r, CAM_EDGES, rvalid), se, ae)
            res["pos_radius"] = r
            res["by_step"][str(step)] = {
                "image_psnr_mean": float(np.mean(img_psnr)), "points": pts,
                **{k: finish(a, RAD_EDGES if k.startswith("rad") else CAM_EDGES) for k, a in acc.items()}}
            rad = res["by_step"][str(step)]["rad"]
            print(f"[{group} {name[:8]} {scene.environment} step {step}] PSNR {np.mean(img_psnr):.3f}; r {r:.3f}; "
                  "radial PSNR " + " ".join(f"{b}:{p:.2f}({f * 100:.0f}%)" for b, p, f in
                                            zip(rad["bins"], rad["psnr"], rad["pixel_frac"]) if f > 0), flush=True)
            del s, splats
            torch.cuda.empty_cache()
        results["scenes"][name] = res
        scene.eval_view = None
        del views, coord, feat
        torch.cuda.empty_cache()
        print(f"  {name[:8]} done in {time.time() - t0:.0f} s", flush=True)
        with open(args.out, "w") as f:                  # partial results after every scene
            json.dump(results, f)

    # Summary: pooled over the scenes of each group (squared errors summed, then PSNR).
    print("\n=== pooled PSNR by radial distance |x| / r (EDGS z-buffer), pixel share in brackets ===")
    for group in args.groups:
        sc = [v for v in results["scenes"].values() if v["group"] == group]
        if not sc:
            continue
        labels = bin_labels(RAD_EDGES)
        print(f"\n{group} ({len(sc)} scenes)\n{'step':>7} " + " ".join(f"{b:>12}" for b in labels) + "   img-mean")
        for step in steps:
            se = np.sum([v["by_step"][str(step)]["rad"]["se"] for v in sc], 0)
            cnt = np.sum([v["by_step"][str(step)]["rad"]["count"] for v in sc], 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                psnr = -10 * np.log10(se / cnt)
            frac = cnt / cnt.sum()
            img = np.mean([v["by_step"][str(step)]["image_psnr_mean"] for v in sc])
            print(f"{step:>7} " + " ".join(f"{p:6.2f} ({f * 100:3.0f}%)" for p, f in zip(psnr, frac)) + f"   {img:.3f}")
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)
    print(f"-> {args.out}")


if __name__ == "__main__":
    sys.exit(main())
