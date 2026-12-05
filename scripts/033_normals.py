#!/usr/bin/env python3
"""Per-point normals for `input.backbone_input=utonia` with `input.normals=pca` (033): for
every loaded DL3DV scene point, the smallest-eigenvalue direction of its 16 nearest
neighbours (training frame), flipped to face the nearest training camera centre. Sky rows get
zero normals (fake geometry; the sky flag goes to the image stream). CPU only (scipy cKDTree).

    python scripts/033_normals.py --out_dir <dir> [--config_from <ckpt>] [--scenes <hash prefixes>] [key=value ...]

The points are loaded exactly as the trainer does (`TrainerDL3DV._load_points`), so the
config must give the run's `input.*`, `trainer.point_grid_size` and `augment.*`, as for
scripts/032_knn_scale_ref.py. Writes `<out_dir>/<scene>/normals.npz` with `normal` (float16
[N, 3], one per row of the loaded points), `n`, `num_sky` and the points' checksum, which the
trainer checks on load. Also reports the angle between the mean camera up (-y) and +z: the
xyz input assumes a z-up training frame.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.trainer_dl3dv import DL3DVTrainConfig, TrainerDL3DV  # noqa: E402

K = 16
CHUNK = 500_000
# kd-tree query threads (-1 = all CPUs); set per process when several run in parallel.
WORKERS = int(os.environ.get("NORMALS_WORKERS", "-1"))


def pca_normals(xyz, cams):
    """Unit normals [N, 3] float32: smallest-eigenvalue eigenvector of each point's K-NN
    covariance, oriented towards the nearest camera centre."""
    tree = cKDTree(xyz)
    cam_tree = cKDTree(cams)
    out = np.empty((len(xyz), 3), np.float32)
    for a in range(0, len(xyz), CHUNK):
        p = xyz[a:a + CHUNK]
        _, idx = tree.query(p, k=K, workers=WORKERS)
        nb = xyz[idx]
        nb = nb - nb.mean(1, keepdims=True)
        cov = np.einsum("nki,nkj->nij", nb, nb) / K
        _, vec = np.linalg.eigh(cov)                       # ascending eigenvalues
        n = vec[:, :, 0]
        _, ci = cam_tree.query(p, k=1, workers=WORKERS)
        flip = ((cams[ci] - p) * n).sum(1) < 0
        n[flip] *= -1
        out[a:a + CHUNK] = n
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out_dir", required=True, help="may contain {scene}; default layout <out_dir>/<scene>/normals.npz")
    ap.add_argument("--scenes", nargs="*", default=None, help="hash prefixes (default: every scene of the split)")
    ap.add_argument("--config_from", default=None, help="checkpoint whose config to use (before the overrides)")
    ap.add_argument("--overwrite", action="store_true")
    args, overrides = ap.parse_known_args()

    base = []
    if args.config_from:
        base.append(torch.load(args.config_from, map_location="cpu", weights_only=False)["config"])
    cfg = OmegaConf.merge(OmegaConf.structured(DL3DVTrainConfig), *base, OmegaConf.from_dotlist(overrides))
    cfg.head.scale_ref = "none"        # load the points without extra columns
    cfg.input.scale_ref_feature = False
    cfg.input.backbone_input = "default"
    cfg.trainer.output_dir = "/tmp/unused"
    trainer = TrainerDL3DV(cfg)
    split = trainer.split
    names = sorted(set(split["train"]) | set(split["eval_seen"]) | set(split["eval_unseen"]))
    if args.scenes:
        names = [n for n in names if any(n.startswith(p) for p in args.scenes)]
    template = args.out_dir if "{scene}" in args.out_dir else str(Path(args.out_dir) / "{scene}")
    print(f"{len(names)} scenes -> {template}/normals.npz; grid {cfg.trainer.point_grid_size}, "
          f"mask {cfg.input.point_mask_dir}, sky {cfg.input.sky}", flush=True)

    summary = {}
    for i, name in enumerate(names):
        out = Path(template.format(scene=name))
        if (out / "normals.npz").exists() and not args.overwrite:
            print(f"[{i + 1}/{len(names)}] {name[:8]} exists, skipped", flush=True)
            continue
        t0 = time.time()
        scene = trainer._build_dl3dv_scene(name)[0]
        trainer._load_points(scene)
        means = scene.means.numpy().astype(np.float64)
        n, n_sky = len(means), scene.num_sky
        c2w = scene.parser.camtoworlds
        cams = c2w[scene.train_dataset.indices, :3, 3].astype(np.float64)
        normal = np.zeros((n, 3), np.float32)
        normal[: n - n_sky] = pca_normals(means[: n - n_sky], cams)
        up = -c2w[:, :3, 1].mean(0)
        up_deg = float(np.degrees(np.arccos(np.clip(up[2] / np.linalg.norm(up), -1, 1))))
        # Share of normals near vertical (|n_z| > 0.9): floors / tables / ceilings.
        vert = float((np.abs(normal[: n - n_sky, 2]) > 0.9).mean())
        out.mkdir(parents=True, exist_ok=True)
        tmp = out / "normals.tmp.npz"
        np.savez(tmp, normal=normal.astype(np.float16), n=n, num_sky=n_sky,
                 checksum=float(scene.means.double().sum()), k=K)
        tmp.rename(out / "normals.npz")
        summary[name] = {"n": n, "num_sky": n_sky, "camera_up_vs_z_deg": up_deg, "vertical_normal_frac": vert}
        (out / "summary.json").write_text(json.dumps(summary[name], indent=1))  # per scene (parallel runs)
        print(f"[{i + 1}/{len(names)}] {name[:8]} {scene.environment}: {n - n_sky:,} scene normals, "
              f"camera up {up_deg:.1f} deg from +z, {vert:.0%} near-vertical; {time.time() - t0:.0f} s", flush=True)
        del scene, means
    if summary and os.environ.get("NORMALS_NO_SUMMARY_MERGE") is None and len(names) > 1:
        # Shared summary (single-process runs only; parallel jobs merge the per-scene files).
        path = Path(template.format(scene="_summary"))
        path.mkdir(parents=True, exist_ok=True)
        old = json.loads((path / "summary.json").read_text()) if (path / "summary.json").exists() else {}
        (path / "summary.json").write_text(json.dumps({**old, **summary}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
