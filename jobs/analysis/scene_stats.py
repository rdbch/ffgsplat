"""Per-scene stats of MCMC checkpoints (normalized space) for picking a shared
LitePT voxel size: extent, point spacing, voxel occupancy."""
import sys, numpy as np, torch
from scipy.spatial import cKDTree
W = "/projects/hpc/radub"
SCENES = ["bonsai", "counter", "kitchen", "room", "bicycle", "garden", "stump"]
SIZES = [0.0025, 0.005, 0.01, 0.02]
rng = np.random.default_rng(0)
print(f"{'scene':8s} {'N':>8s} {'r50':>6s} {'r90':>6s} {'r99':>6s} {'r99.9':>6s} {'nn50':>8s} {'nn90':>8s} {'scale50':>8s} | "
      + " | ".join(f"vox {s}: occ, pts/vox med/mean, %pts shared" for s in SIZES))
for sc in SCENES:
    ck = torch.load(f"{W}/experiments/mcmc_baselines/{sc}/ckpts/ckpt_29999_rank0.pt", map_location="cpu", weights_only=False)
    sp = ck["splats"]
    m = sp["means"].float().numpy()
    op = torch.sigmoid(sp["opacities"].float()).numpy()
    scale = torch.exp(sp["scales"].float()).max(-1).values.numpy()
    c = np.median(m, 0)
    r = np.linalg.norm(m - c, axis=1)
    keep = r < np.percentile(r, 99.9)
    mk = m[keep]
    sub = mk[rng.choice(len(mk), min(200000, len(mk)), replace=False)]
    d, _ = cKDTree(mk).query(sub, k=2)
    nn = d[:, 1]
    cols = []
    for s in SIZES:
        g = np.floor((mk - mk.min(0)) / s).astype(np.int64)
        _, cnt = np.unique(g, axis=0, return_counts=True)
        shared = cnt[cnt > 1].sum() / cnt.sum() * 100
        cols.append(f"{len(cnt)/1e3:7.0f}k {np.median(cnt):4.0f}/{cnt.mean():5.2f} {shared:5.1f}%")
    print(f"{sc:8s} {len(m):8d} {np.percentile(r,50):6.2f} {np.percentile(r,90):6.2f} {np.percentile(r,99):6.2f} {np.percentile(r,99.9):6.1f} "
          f"{np.median(nn):8.5f} {np.percentile(nn,90):8.5f} {np.median(scale):8.5f} | " + " | ".join(cols), flush=True)
    print(f"         opacity>0.005: {(op>0.005).mean()*100:.1f}%   extent(p1..p99 per axis): "
          + " ".join(f"{a:.2f}" for a in (np.percentile(mk,99,0)-np.percentile(mk,1,0))), flush=True)
import os
for sc in SCENES:
    d = f"{W}/datasets/mipnerf/{sc}/images"
    print(sc, "images:", len(os.listdir(d)))
