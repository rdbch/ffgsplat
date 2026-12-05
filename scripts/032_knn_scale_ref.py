#!/usr/bin/env python3
"""Per-point reference scales for `head.scale_ref="knn"` (032): the RMS distance of every
loaded DL3DV point to its 3 nearest neighbours in the scene's full cloud (scene points among
the scene points, sky-sphere points among the sky points), as `simple_trainer.py` initializes
its scales. CPU only (scipy cKDTree).

    python scripts/032_knn_scale_ref.py --out_dir <dir> [--config_from <ckpt>] [--scenes <hash prefixes>] [key=value ...]

The points are loaded exactly as the trainer does (`TrainerDL3DV._load_points`: EDGS dir,
point mask, outlier filter, sky), so the config must give the run's `input.*`,
`trainer.point_grid_size` and `augment.*` (the outlier filter depends on them): take it from
a checkpoint of a run with the same inputs (`--config_from`) and/or key=value overrides. Writes
`<out_dir>/<scene>/knn.npz` with `dist` (float32, one per row of the loaded points), `n`,
`num_sky` and a checksum of the points, which the trainer checks on load.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.trainer_dl3dv import DL3DVTrainConfig, TrainerDL3DV  # noqa: E402

K = 3


def knn_rms(points):
    """RMS distance of each point to its K nearest other points (float32)."""
    if len(points) <= K:
        return np.full(len(points), np.nan, np.float32)
    tree = cKDTree(points)
    d, _ = tree.query(points, k=K + 1, workers=-1)       # column 0 = the point itself
    return np.sqrt((d[:, 1:] ** 2).mean(1)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out_dir", required=True, help="may contain {scene}; default layout <out_dir>/<scene>/knn.npz")
    ap.add_argument("--scenes", nargs="*", default=None, help="hash prefixes (default: every scene of the split)")
    ap.add_argument("--config_from", default=None, help="checkpoint whose config to use (before the overrides)")
    ap.add_argument("--overwrite", action="store_true")
    args, overrides = ap.parse_known_args()

    base = []
    if args.config_from:
        base.append(torch.load(args.config_from, map_location="cpu", weights_only=False)["config"])
    cfg = OmegaConf.merge(OmegaConf.structured(DL3DVTrainConfig), *base, OmegaConf.from_dotlist(overrides))
    cfg.head.scale_ref = "none"        # load the points without the (not yet existing) column
    cfg.trainer.output_dir = "/tmp/unused"
    trainer = TrainerDL3DV(cfg)
    split = trainer.split
    names = sorted(set(split["train"]) | set(split["eval_seen"]) | set(split["eval_unseen"]))
    if args.scenes:
        names = [n for n in names if any(n.startswith(p) for p in args.scenes)]
    template = args.out_dir if "{scene}" in args.out_dir else str(Path(args.out_dir) / "{scene}")
    print(f"{len(names)} scenes -> {template}/knn.npz; grid {cfg.trainer.point_grid_size}, "
          f"mask {cfg.input.point_mask_dir}, sky {cfg.input.sky}", flush=True)

    summary = {}
    for i, name in enumerate(names):
        out = Path(template.format(scene=name))
        if (out / "knn.npz").exists() and not args.overwrite:
            print(f"[{i + 1}/{len(names)}] {name[:8]} exists, skipped", flush=True)
            continue
        t0 = time.time()
        scene = trainer._build_dl3dv_scene(name)[0]
        trainer._load_points(scene)
        means = scene.means.numpy().astype(np.float64)
        n, n_sky = len(means), scene.num_sky
        dist = np.empty(n, np.float32)
        dist[: n - n_sky] = knn_rms(means[: n - n_sky])
        if n_sky:
            dist[n - n_sky:] = knn_rms(means[n - n_sky:])
        out.mkdir(parents=True, exist_ok=True)
        tmp = out / "knn.tmp.npz"
        np.savez(tmp, dist=dist, n=n, num_sky=n_sky, checksum=float(scene.means.double().sum()), k=K)
        tmp.rename(out / "knn.npz")
        sc = dist[: n - n_sky]
        sub = np.log(max(n - n_sky, 1) / max(scene.num_points, 1)) / 3.0
        summary[name] = {"n": n, "num_sky": n_sky, "num_points": scene.num_points,
                         "scene_p50": float(np.median(sc)), "scene_p95": float(np.percentile(sc, 95)),
                         "forward_p50": float(np.median(sc) * np.exp(sub)),
                         "sky_p50": float(np.median(dist[n - n_sky:])) if n_sky else None}
        print(f"[{i + 1}/{len(names)}] {name[:8]} {scene.environment}: {n - n_sky:,} scene pts 3-NN RMS median "
              f"{summary[name]['scene_p50']:.4f} (p95 {summary[name]['scene_p95']:.4f}; x{np.exp(sub):.2f} for the "
              f"{scene.num_points:,}-point forward -> {summary[name]['forward_p50']:.4f}); {n_sky:,} sky "
              f"median {summary[name]['sky_p50'] or 0:.4f}; {time.time() - t0:.0f} s", flush=True)
        del scene, means
    if summary:
        path = Path(template.format(scene="_summary"))
        path.mkdir(parents=True, exist_ok=True)
        old = json.loads((path / "summary.json").read_text()) if (path / "summary.json").exists() else {}
        (path / "summary.json").write_text(json.dumps({**old, **summary}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
