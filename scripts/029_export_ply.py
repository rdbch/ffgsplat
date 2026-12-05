#!/usr/bin/env python3
"""Export the predicted Gaussians of DL3DV eval scenes as 3DGS PLYs (029, inference only).

    python scripts/029_export_ply.py --ckpts <run>/ckpts/step_*.pt --out_dir <dir> \
        [--groups eval_unseen eval_seen] [--scenes 07d9f972 ...] [key=value ...]

Per checkpoint (same run) and eval scene: the forward on the scene's fixed eval subset
(+ sky with `input.sky`), exactly as the trainer's eval, written to
`<out_dir>/<group>/<scene[:8]>/step_<step>.ply` in the standard 3DGS layout (x y z, nx ny nz,
f_dc_0-2, f_rest_* channel-major, opacity = logit, scale_0-2 = log, rot_0-3 = wxyz quaternion as
predicted), plus extra float properties:
    rad     |input point| / r (r = the PE radius the model used; the Fourier encoding wraps > 1)
    is_sky  1 for sky-sphere points
    offset  |predicted offset|
Coordinates are in the training frame (parser-normalized, scaled to target_radius);
`<out_dir>/<group>/<scene[:8]>/meta.json` has the 4x4 `colmap_to_frame` transform (apply its
inverse to get raw COLMAP coordinates), r, the eval cameras (camtoworld, K, size) and the run.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from core.trainer import Point
from core.trainer_dl3dv import DL3DVTrainConfig, TrainerDL3DV


def write_ply(path, cols):
    """cols: list of (name, [N] float32 array); binary little-endian PLY."""
    n = len(cols[0][1])
    header = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n
    header += "".join(f"property float {name}\n" for name, _ in cols) + "end_header\n"
    data = np.stack([np.asarray(c, dtype=np.float32) for _, c in cols], axis=1)
    tmp = path.with_suffix(".ply.tmp")
    with open(tmp, "wb") as f:
        f.write(header.encode())
        f.write(np.ascontiguousarray(data, dtype="<f4").tobytes())
    tmp.rename(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpts", nargs="+", required=True, help="checkpoints of one run")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--groups", nargs="+", default=["eval_unseen", "eval_seen"])
    ap.add_argument("--scenes", nargs="*", default=None, help="hash prefixes (default: all of the groups)")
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
    model, device, grid = trainer.model, trainer.device, cfg.trainer.point_grid_size
    steps = [c["step"] for c in ckpts]
    out_root = Path(args.out_dir)
    print(f"run {cfg.wandb.name}\nsteps {steps}; sky {cfg.input.sky}; {len(names)} scenes -> {out_root}", flush=True)

    for group, name in names:
        t0 = time.time()
        scene = built[name][0]
        view = trainer._eval_view(scene)                 # loads the points, keeps only the eval subset
        coord, feat = view.means.to(device), view.feat.to(device)
        is_sky = (feat[:, -1] > 0.5) if cfg.input.sky else torch.zeros(len(coord), dtype=torch.bool, device=device)
        out = out_root / group / name[:8]
        out.mkdir(parents=True, exist_ok=True)
        cams = [{"camtoworld": b["camtoworld"][i].tolist(), "K": b["K"][i].tolist(),
                 "width": int(b["image"].shape[2]), "height": int(b["image"].shape[1])}
                for b in scene.eval_loader for i in range(len(b["image"]))]
        meta = {"run": cfg.wandb.name, "ckpts": args.ckpts, "scene": name, "group": group,
                "environment": scene.environment, "num_points": len(coord), "num_sky": int(is_sky.sum()),
                "colmap_to_frame": np.asarray(scene.parser.transform).tolist(), "scene_scale": scene.scale,
                "frame": "parser-normalized, scaled to dl3dv.target_radius", "eval_cameras": cams, "steps": {}}
        for ckpt, step in zip(ckpts, steps):
            model.load_state_dict(ckpt["model"])
            model.eval()
            with torch.no_grad(), trainer._autocast():
                s = model(Point(coord=coord, feat=feat, grid_size=grid,
                                offset=torch.tensor([len(coord)], device=device)), pos_radius=view.fixed_pos_radius)
            s = {k: v.float() for k, v in s.items()}
            r = float(view.fixed_pos_radius) if view.fixed_pos_radius is not None else float(model.pos_radius)
            off = s["offsets"] if "offsets" in s else torch.zeros_like(coord)
            means = (coord + off).cpu().numpy()
            n = len(means)
            sh0 = s["sh0"].reshape(n, -1, 3)[:, 0].cpu().numpy()                     # [N, 3]
            shn = s["shN"].reshape(n, -1, 3).transpose(1, 2).reshape(n, -1).cpu().numpy()   # channel-major
            cols = [("x", means[:, 0]), ("y", means[:, 1]), ("z", means[:, 2])]
            cols += [(f"n{a}", np.zeros(n, np.float32)) for a in "xyz"]
            cols += [(f"f_dc_{i}", sh0[:, i]) for i in range(3)]
            cols += [(f"f_rest_{i}", shn[:, i]) for i in range(shn.shape[1])]
            cols += [("opacity", s["opacities"].reshape(-1).cpu().numpy())]
            cols += [(f"scale_{i}", s["scales"][:, i].cpu().numpy()) for i in range(3)]
            cols += [(f"rot_{i}", s["quats"][:, i].cpu().numpy()) for i in range(4)]
            cols += [("rad", (coord.norm(dim=1) / r).cpu().numpy()), ("is_sky", is_sky.float().cpu().numpy()),
                     ("offset", off.norm(dim=1).cpu().numpy())]
            write_ply(out / f"step_{step:06d}.ply", cols)
            meta["steps"][str(step)] = {"pos_radius": r, "ckpt": args.ckpts[steps.index(step)]}
            del s
            torch.cuda.empty_cache()
        with open(out / "meta.json", "w") as f:
            json.dump(meta, f, indent=1)
        scene.eval_view = None
        del coord, feat
        print(f"[{group} {name[:8]} {scene.environment}] {n} Gaussians x {len(steps)} steps in {time.time() - t0:.0f} s",
              flush=True)


if __name__ == "__main__":
    sys.exit(main())
