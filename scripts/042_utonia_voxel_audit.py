"""Per-scene Utonia voxel audit of the DL3DV scene cache (why 041 / job 2451 ran out of memory).

Reads every scene of a scene cache (`<cache>/<scene>/{means.npy, meta.pkl}`, the exact points the
trainer feeds: parser normalization + `dl3dv.target_radius` + up alignment already applied), draws
one per-forward subset as the trainer does (`num_points` of the non-sky rows, uniform without
replacement), and computes:

- radius stats of all scene points (distance to the origin of the training frame): r50/r95/r99/
  r99.9/max, and the share of points beyond 2/3/5/10 x `--ref-radius` (3.56 = dl3dv.target_radius);
- Utonia's voxel count at every encoder stage: stage 0 = unique floor(xyz / grid) (as
  models/utonia_backbone.py), stage k = unique(grid0 >> k) (GridPooling, stride 2 per stage);
- a memory proxy sum_k voxels_k x channels_k x depth_k (stage widths / depths from the checkpoint
  config), i.e. what the trainable encoder keeps for backward, up to a constant;
- the same voxel counts / proxy if the points beyond R = c x ref_radius were dropped (c in --cuts).

-> <out>/scenes.jsonl (one line per scene), <out>/summary.json

    python scripts/042_utonia_voxel_audit.py --cache /projects/hpc/radub/experiments/scene_cache/2278e06c2e30
"""
import json
import os
import pickle
import time
from dataclasses import dataclass, field
from multiprocessing import Pool
from pathlib import Path
from typing import List, Optional

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import tyro


@dataclass
class Config:
    cache: Path = Path("/projects/hpc/radub/experiments/scene_cache/2278e06c2e30")
    """Scene cache root (one folder per scene)."""
    out: Path = Path("/projects/hpc/radub/experiments/utonia_voxel_audit")
    """Output folder."""
    split: Path = Path("data/splits/dl3dv_2k133.json")
    """Split of the run (train / eval_seen / eval_unseen membership)."""
    old_split: Optional[Path] = Path("data/splits/dl3dv_1k133.json")
    """Earlier split (040's): scenes in it are tagged old, the rest new."""
    grid: float = 0.04
    """Utonia stage-0 voxel (backbone.grid_size of 040 / 041)."""
    coord_scale: float = 1.0
    """backbone.coord_scale (fixed mode)."""
    ref_radius: float = 3.56
    """dl3dv.target_radius: the r95 of the COLMAP points after scaling."""
    cuts: List[float] = field(default_factory=lambda: [2.0, 3.0, 5.0, 10.0])
    """Radius cuts to simulate, in multiples of ref_radius."""
    utonia_ckpt: Path = Path("/projects/hpc/radub/.cache/utonia/ckpt/utonia.pth")
    """Checkpoint whose config gives the stage widths / depths (utonia.pth = base)."""
    workers: int = 0
    """Processes (0 = SLURM_CPUS_PER_TASK or os.cpu_count())."""
    seed: int = 0
    limit: int = 0
    """Only the first N scenes (debug)."""


def stage_config(path):
    try:
        import torch

        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = dict(ckpt["config"])
        return list(cfg["enc_channels"]), list(cfg["enc_depths"]), list(cfg.get("stride", [2, 2, 2, 2]))
    except Exception as e:  # fall back to the values printed by the 041 log (utonia base)
        print(f"could not read {path} ({e}); using [54,108,216,432,576] / [3,3,3,12,3]")
        return [54, 108, 216, 432, 576], [3, 3, 3, 12, 3], [2, 2, 2, 2]


def stage_voxels(xyz, grid, strides):
    """Voxels per encoder stage for points xyz [N, 3] (stage-0 grid `grid`, pooled by `strides`)."""
    if len(xyz) == 0:
        return [0] * (len(strides) + 1)
    g = np.floor(xyz / grid).astype(np.int64)
    g -= g.min(0)
    out = []
    shift = 0
    for s in [1] + list(strides):
        shift += int(np.log2(s))
        gs = g >> shift
        m = int(gs.max()) + 1
        key = (gs[:, 0] * m + gs[:, 1]) * m + gs[:, 2]
        out.append(int(np.unique(key).size))
    return out


def audit(args):
    name, cfg, chans, depths, strides = args
    d = cfg.cache / name
    try:
        with open(d / "meta.pkl", "rb") as f:
            meta = pickle.load(f)
        if not meta.get("with_points"):
            return dict(scene=name, error="no points in cache")
        fields = meta["fields"]
        means = np.load(d / "means.npy", mmap_mode="r")
        n_sky = int(fields.get("num_sky", 0))
        pts = np.asarray(means[: len(means) - n_sky], dtype=np.float32)
        num_points = int(fields["num_points"])
        r_all = np.linalg.norm(pts, axis=1)
        rng = np.random.default_rng(cfg.seed)
        idx = rng.choice(len(pts), size=min(num_points, len(pts)), replace=False)
        sub = pts[idx] * cfg.coord_scale * float(fields.get("utonia_scale", 1.0))
        r_sub = r_all[idx]
        vox = stage_voxels(sub, cfg.grid, strides)
        proxy = float(sum(v * c * k for v, c, k in zip(vox, chans, depths)))
        cuts = {}
        for c in cfg.cuts:
            keep = r_sub < c * cfg.ref_radius
            v = stage_voxels(sub[keep], cfg.grid, strides)
            cuts[f"{c:g}"] = dict(dropped=float(1 - keep.mean()), voxels=v,
                                  proxy=float(sum(a * b * k for a, b, k in zip(v, chans, depths))))
        q = np.percentile(r_all, [50, 95, 99, 99.9])
        return dict(
            scene=name, environment=meta.get("environment"), scale=float(fields.get("scale", 1.0)),
            num_scene_points=int(len(pts)), num_points=int(len(sub)), num_sky=n_sky,
            r50=float(q[0]), r95=float(q[1]), r99=float(q[2]), r999=float(q[3]), rmax=float(r_all.max()),
            beyond={f"{c:g}": float((r_all > c * cfg.ref_radius).mean()) for c in cfg.cuts},
            extent=[float(x) for x in (sub.max(0) - sub.min(0))],
            voxels=vox, proxy=proxy, cuts=cuts,
        )
    except Exception as e:
        return dict(scene=name, error=repr(e))


def main(cfg: Config):
    t0 = time.time()
    cfg.out.mkdir(parents=True, exist_ok=True)
    chans, depths, strides = stage_config(cfg.utonia_ckpt)
    print(f"Utonia stages: channels {chans}, depths {depths}, strides {strides}; grid {cfg.grid} "
          f"-> {[cfg.grid * 2**k for k in range(len(chans))]}")
    split = json.load(open(cfg.split))
    role = {n: r for r in ("train", "eval_seen", "eval_unseen") for n in split[r]}
    old = set()
    if cfg.old_split is not None and cfg.old_split.exists():
        o = json.load(open(cfg.old_split))
        old = set(o["train"]) | set(o["eval_seen"]) | set(o["eval_unseen"])
    names = sorted(n for n in os.listdir(cfg.cache) if not n.startswith(".") and (cfg.cache / n / "meta.pkl").exists())
    names = [n for n in names if n in role] + [n for n in names if n not in role]
    if cfg.limit:
        names = names[: cfg.limit]
    workers = cfg.workers or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))
    print(f"{len(names)} scenes, {workers} workers")
    rows = []
    with Pool(workers) as pool, open(cfg.out / "scenes.jsonl", "w") as f:
        for i, r in enumerate(pool.imap_unordered(audit, [(n, cfg, chans, depths, strides) for n in names], chunksize=4)):
            r["role"] = role.get(r["scene"], "not_in_split")
            r["old"] = r["scene"] in old
            rows.append(r)
            f.write(json.dumps(r) + "\n")
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(names)} ({time.time() - t0:.0f} s)", flush=True)

    ok = [r for r in rows if "error" not in r]
    errs = [r for r in rows if "error" in r]
    proxy = np.array([r["proxy"] for r in ok])
    med = float(np.median(proxy))

    def pct(a, ps=(50, 90, 99, 100)):
        return {str(p): float(np.percentile(a, p)) for p in ps}

    summary = dict(
        cache=str(cfg.cache), grid=cfg.grid, channels=chans, depths=depths, strides=strides,
        num_scenes=len(ok), errors=[(r["scene"], r["error"]) for r in errs],
        proxy_median=med,
        groups={},
        top=sorted(({k: r[k] for k in ("scene", "role", "old", "environment", "r95", "r99", "rmax", "voxels",
                                        "proxy", "beyond")} | {"proxy_x_median": r["proxy"] / med}
                    for r in ok), key=lambda r: -r["proxy"])[:40],
    )
    for gname, sel in (("all", ok), ("old", [r for r in ok if r["old"]]), ("new", [r for r in ok if not r["old"]]),
                       ("train", [r for r in ok if r["role"] == "train"])):
        if not sel:
            continue
        p = np.array([r["proxy"] for r in sel]) / med
        summary["groups"][gname] = dict(
            n=len(sel),
            proxy_x_median=pct(p),
            share_proxy_over={str(t): float((p > t).mean()) for t in (1.5, 2, 3, 4)},
            voxels_stage={str(k): pct([r["voxels"][k] for r in sel]) for k in range(len(chans))},
            r95=pct([r["r95"] for r in sel]), r99=pct([r["r99"] for r in sel]), rmax=pct([r["rmax"] for r in sel]),
            cuts={c: dict(proxy_x_median=pct(np.array([r["cuts"][c]["proxy"] for r in sel]) / med),
                          dropped=pct([r["cuts"][c]["dropped"] for r in sel]))
                  for c in sel[0]["cuts"]},
        )
    # How well does each quantity predict the proxy (Spearman, all scenes)?
    def rank(a):
        return np.argsort(np.argsort(a))
    preds = {"voxels_stage0": [r["voxels"][0] for r in ok], "voxels_stage3": [r["voxels"][3] for r in ok],
             "voxels_stage4": [r["voxels"][-1] for r in ok], "r99": [r["r99"] for r in ok],
             "rmax": [r["rmax"] for r in ok], f"beyond_{cfg.cuts[-1]:g}x": [r["beyond"][f"{cfg.cuts[-1]:g}"] for r in ok]}
    summary["spearman_vs_proxy"] = {k: float(np.corrcoef(rank(np.array(v)), rank(proxy))[0, 1]) for k, v in preds.items()}
    json.dump(summary, open(cfg.out / "summary.json", "w"), indent=1)
    print(json.dumps({k: summary[k] for k in ("num_scenes", "proxy_median", "spearman_vs_proxy")}, indent=1))
    for g, s in summary["groups"].items():
        print(g, "n", s["n"], "proxy/median", {k: round(v, 2) for k, v in s["proxy_x_median"].items()},
              "share >2x", round(s["share_proxy_over"]["2"], 4))
    print("top 10:")
    for r in summary["top"][:10]:
        print(f"  {r['scene'][:8]} {r['role']:<11} {'old' if r['old'] else 'new'} {r['environment']:<9} "
              f"proxy {r['proxy_x_median']:.2f}x  voxels {r['voxels']}  r95 {r['r95']:.1f} r99 {r['r99']:.1f} "
              f"rmax {r['rmax']:.0f}")
    print(f"errors: {len(errs)}; done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(tyro.cli(Config))
