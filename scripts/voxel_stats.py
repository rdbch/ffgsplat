"""Voxel occupancy of the DL3DV EDGS points in the training frame (what LitePT's grid sees).

For one scene: the v2_trim EDGS points (all valid scene rows = "raw", and the rows kept by the DA3
check = "clean"), mapped into the DL3DV training frame exactly as core/trainer_dl3dv.py does
(parser normalization, then scaled so the COLMAP points' r95 = --target_radius). For each set, both
all points ("full") and one random per-forward subset of the trainer's budget ("fwd": 1M bounded /
1.25M unbounded, all if fewer; no frustum cull), and for grid sizes g = g_min x sqrt(2)^k:
    voxels, points per occupied voxel (mean / median / p90), share of points alone in their voxel,
    share of occupied voxels with no occupied neighbour in their 3 x 3 x 3 (what a SubMConv k=3 sees),
    and r95 of the set. Pooling by 2 from g to 2g reduces voxels by voxels(g) / voxels(2g).
Plus nearest-neighbour spacing (k = 1, 8, 16; pointops kNN on the GPU, 200k queries).
-> <out_dir>/<scene>.json

    python scripts/voxel_stats.py --scene 07d9f972
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.datasets.colmap import Parser, ParserConfig  # noqa: E402

W = "/projects/hpc/radub"


def read_ply_xyz(path):
    with open(path, "rb") as f:
        props, n = [], 0
        while (l := f.readline().decode().strip()) != "end_header":
            w = l.split()
            if w[0] == "element" and w[1] == "vertex":
                n = int(w[2])
            elif w[0] == "property":
                props.append((w[-1], {"float": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4"}[w[1]]))
        a = np.fromfile(f, dtype=np.dtype(props), count=n)
    return np.stack([a["x"], a["y"], a["z"]], 1).astype(np.float64)


OFFS = torch.tensor([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)])


def grid_stats(p, g):
    """p: (N, 3) cuda float64. Occupancy stats at voxel size g."""
    q = torch.floor((p - p.min(0).values) / g).long() + 1
    B = 1 << 21
    assert int(q.max()) < B - 1, "grid too fine for the 21-bit key"
    key = (q[:, 0] * B + q[:, 1]) * B + q[:, 2]
    uk, cnt = torch.unique(key, return_counts=True)  # sorted
    nv = len(uk)
    vq = torch.stack([uk // (B * B), (uk // B) % B, uk % B], 1)
    has_nb = torch.zeros(nv, dtype=torch.bool, device=p.device)
    for o in OFFS.to(p.device):
        nk = ((vq[:, 0] + o[0]) * B + (vq[:, 1] + o[1])) * B + (vq[:, 2] + o[2])
        i = torch.searchsorted(uk, nk).clamp(max=nv - 1)
        has_nb |= uk[i] == nk
    c = cnt.float()
    return {"g": g, "voxels": nv, "ppv_mean": float(len(p) / nv), "ppv_median": float(c.median()),
            "ppv_p90": float(torch.quantile(c[: 10_000_000], 0.9)) if nv > 1 else 1.0,
            "points_alone": float((cnt == 1).sum()) / len(p),
            "voxels_isolated": float((~has_nb).float().mean())}


def knn_spacing(p, nq=200_000):
    try:
        from pointops import knn_query
    except Exception as e:  # noqa: BLE001
        return {"error": f"pointops: {e}"}
    xyz = p.float().contiguous()
    g = torch.Generator(device="cpu").manual_seed(0)
    qi = torch.randperm(len(xyz), generator=g)[: min(nq, len(xyz))].to(xyz.device)
    new = xyz[qi].contiguous()
    off = torch.tensor([len(xyz)], device=xyz.device, dtype=torch.int32)
    noff = torch.tensor([len(new)], device=xyz.device, dtype=torch.int32)
    _, d = knn_query(17, xyz, off, new, noff)  # includes the point itself at distance 0
    d = d.float()
    return {f"nn{k}_median": float(d[:, k].median()) for k in (1, 8, 16)} | \
           {f"nn{k}_p90": float(torch.quantile(d[:, k], 0.9)) for k in (1, 8)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--root", default=f"{W}/datasets/dl3dv")
    ap.add_argument("--edgs_dir", default=f"{W}/experiments/edgs_feat_dl3dv_sky_cplx_v2_trim")
    ap.add_argument("--check_dir", default=f"{W}/experiments/edgs_da3_check_t08-16")
    ap.add_argument("--split", default=f"{W}/ffgsplat/data/splits/dl3dv_133.json")
    ap.add_argument("--out_dir", default=f"{W}/experiments/voxel_stats")
    ap.add_argument("--target_radius", type=float, default=3.56)
    ap.add_argument("--g_min", type=float, default=0.00125)
    ap.add_argument("--levels", type=int, default=19, help="g_min x sqrt(2)^k, k < levels (0.00125 .. 0.64)")
    a = ap.parse_args()
    tic = time.time()
    scene = os.path.basename(glob.glob(f"{a.edgs_dir}/{a.scene}*")[0])
    env = json.load(open(a.split))["environment"].get(scene, "bounded")
    budget = 1_000_000 if env == "bounded" else 1_250_000

    parser = Parser(ParserConfig(data_dir=f"{a.root}/{scene}/gaussian_splat", factor=4, normalize=True))
    scale = a.target_radius / float(np.percentile(np.linalg.norm(parser.points, axis=1), 95))
    T = np.diag([scale, scale, scale, 1.0]) @ parser.transform

    ed = f"{a.edgs_dir}/{scene}"
    z = np.load(f"{ed}/features.npz")
    sc = z["valid"] & ~z["is_sky"]
    keep = np.load(f"{a.check_dir}/{scene}/point_check.npz")["keep"] & sc
    xyz = read_ply_xyz(glob.glob(f"{ed}/point_cloud/*/point_cloud.ply")[0])
    xyz = xyz @ T[:3, :3].T + T[:3, 3]
    # the trainer drops far outliers (|x| beyond the 16-bit grid at 0.005 / augmentation); same here
    far = np.linalg.norm(xyz, axis=1) > 80
    rng = np.random.default_rng(0)
    out = {"scene": scene, "environment": env, "scale": scale, "budget": budget,
           "n_raw": int((sc & ~far).sum()), "n_clean": int((keep & ~far).sum()), "sets": {}}
    gs = [a.g_min * 2 ** (k / 2) for k in range(a.levels)]
    for name, m in (("raw", sc & ~far), ("clean", keep & ~far)):
        P = xyz[m]
        sub = P[np.sort(rng.choice(len(P), size=min(budget, len(P)), replace=False))]
        for tag, Q in (("full", P), ("fwd", sub)):
            p = torch.from_numpy(Q).cuda()
            r = np.linalg.norm(Q, axis=1)
            out["sets"][f"{name}_{tag}"] = {
                "n": len(Q), "r50": float(np.percentile(r, 50)), "r95": float(np.percentile(r, 95)),
                "grid": [grid_stats(p, g) for g in gs], "spacing": knn_spacing(p)}
            del p
            torch.cuda.empty_cache()
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(out, open(f"{a.out_dir}/{scene}.json", "w"))
    s = out["sets"]["clean_fwd"]
    g005 = next(x for x in s["grid"] if abs(x["g"] - 0.005) < 1e-6)
    print(f"{scene[:8]} {env} | clean {out['n_clean']:,} of {out['n_raw']:,} | fwd {s['n']:,}: at 0.005 "
          f"{g005['voxels']:,} voxels, {g005['ppv_mean']:.2f} pts/voxel, alone {100 * g005['points_alone']:.0f} %, "
          f"isolated voxels {100 * g005['voxels_isolated']:.0f} % | nn1 {s['spacing'].get('nn1_median', float('nan')):.4f} "
          f"nn8 {s['spacing'].get('nn8_median', float('nan')):.4f} | {time.time() - tic:.0f} s", flush=True)


if __name__ == "__main__":
    main()
