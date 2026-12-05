#!/usr/bin/env python3
"""
Re-extract the per-point RoMa features of an existing edgs_extract_ref.py output with a
different PCA basis (e.g. wider blocks), WITHOUT redoing the matching: every row keeps its
point, its reference view (`ref_cam`) and pixel (`ref_uv`); only `feat` is recomputed.

    python edgs_refeat_ref.py --src <old output dir> -o <new output dir> --pca_basis <basis.npz>

Feature settings (images, holdout, RoMa model / coarse resolution, --feat_native,
--dino_stride) are taken from the old features_meta.json, so the maps are the same ones
the old features were sampled from. Sanity check: the old basis is applied to the same
samples for a random subset of rows and compared with the stored `feat` (it must match up
to fp16 rounding; the job fails otherwise).

Output dir: features.npz (new `feat`, every other array copied), features_meta.json (old
meta with the new blocks / basis / variance and a "refeat" entry), and symlinks to the old
point_cloud/, cfg_args, cameras.json, input.ply (the points are the same; nothing else
row-aligned — point masks, kNN, normals — changes).
"""

import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
for _p in (REPO_ROOT,
           os.path.join(REPO_ROOT, "submodules", "gaussian-splatting"),
           os.path.join(REPO_ROOT, "submodules", "RoMa")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

from scene import Scene, GaussianModel  # noqa: E402
from romatch import roma_indoor, roma_outdoor  # noqa: E402
from source.data_utils import scene_cameras_train_test_split  # noqa: E402
from edgs_extract import BlockPCA, MultiScaleFeatureExtractor, build_dataset_args, cam_to_pil  # noqa: E402
from edgs_extract_ref import roma_resolutions, sha1  # noqa: E402

LINKS = ("point_cloud", "cfg_args", "cameras.json", "input.ply")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--src", required=True, help="existing edgs_extract_ref.py output dir")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--pca_basis", required=True, help="new basis (edgs_fit_pca.py)")
    p.add_argument("--check_rows", type=int, default=50000, help="rows compared against the stored feat")
    p.add_argument("--check_tol", type=float, default=0.02, help="max |old basis - stored| allowed")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    t0 = time.time()
    device = torch.device(args.device)
    out_npz = os.path.join(args.output, "features.npz")
    if os.path.exists(out_npz):
        raise SystemExit(f"{out_npz} exists, not overwriting")

    meta = json.load(open(os.path.join(args.src, "features_meta.json")))
    old = SimpleNamespace(**meta["args"])
    if not old.feat_native:
        raise SystemExit("only --feat_native extractions are supported")
    npz = np.load(os.path.join(args.src, "features.npz"))
    record = {k: npz[k] for k in npz.files}
    ref_cam, ref_uv, n = record["ref_cam"].astype(np.int64), record["ref_uv"], len(record["ref_cam"])
    print(f"{args.src}: {n} rows, {len(np.unique(ref_cam))} reference views; old basis {meta['pca_basis']}")

    # Cameras exactly as the extraction listed them (old.output only used as model_path).
    tmp_out = os.path.join(args.output, ".scene_tmp")
    old.output = tmp_out
    os.makedirs(tmp_out, exist_ok=True)
    dataset = build_dataset_args(old)
    scene = Scene(dataset, GaussianModel(old.sh_degree), shuffle=False)
    if old.holdout_test:
        scene_cameras_train_test_split(scene, verbose=False)
    cameras = scene.getTrainCameras()
    names = [c.image_name for c in cameras]
    if names != meta["camera_names"]:
        raise SystemExit("camera list differs from the extraction's camera_names")

    coarse, refine = roma_resolutions(old, cameras[0])
    roma_model = (roma_indoor if old.roma_model == "indoors" else roma_outdoor)(
        device=device, **({} if coarse is None else {"coarse_res": coarse}))
    roma_model.upsample_preds = False
    roma_model.symmetric = False
    roma_model.refine_res = refine
    pca_new = BlockPCA.load(args.pca_basis, device)
    pca_old = BlockPCA.load(meta["pca_basis"], device)
    strides = sorted(int(b[len("roma"):]) for b in set(pca_new.dims) | set(pca_old.dims))
    extractor = MultiScaleFeatureExtractor(roma_model, strides, device=device, cache_size=1,
                                           native=True, dino_stride=old.dino_stride)
    spans, dim = pca_new.layout()
    print(f"new basis {args.pca_basis}: {spans} -> {dim} dims")

    rng = np.random.default_rng(0)
    check = np.zeros(n, bool)
    check[rng.choice(n, min(args.check_rows, n), replace=False)] = True
    feat = np.zeros((n, dim), np.float16)
    diffs = []
    for j in tqdm(np.unique(ref_cam), desc="views"):
        rows = np.flatnonzero(ref_cam == j)
        with torch.no_grad():
            blocks = extractor.sample(int(j), cam_to_pil(cameras[j]), ref_uv[rows])
            feat[rows] = pca_new.project(blocks).cpu().numpy().astype(np.float16)
            c = check[rows]
            if c.any():
                sub = {k: v[torch.from_numpy(c).to(v.device)] for k, v in blocks.items()}
                again = pca_old.project(sub).cpu().numpy().astype(np.float16).astype(np.float32)
                diffs.append(np.abs(again - record["feat"][rows[c]].astype(np.float32)).max(1))
    diffs = np.concatenate(diffs)
    q = np.percentile(diffs, [50, 99, 100])
    print(f"old basis vs stored feat on {len(diffs)} rows: max |diff| median {q[0]:.2e}, p99 {q[1]:.2e}, max {q[2]:.2e}")
    if q[1] > args.check_tol:
        raise SystemExit(f"re-sampled features do not reproduce the stored ones (p99 {q[1]:.3g} > {args.check_tol})")

    record["feat"] = feat
    f32 = feat.astype(np.float32)
    meta.update(
        feature_dim=int(dim), blocks=spans,
        block_feature_std={b: float(f32[:, a:e].std()) for b, (a, e) in spans.items()},
        pca_basis=os.path.abspath(args.pca_basis), pca_basis_sha1=sha1(args.pca_basis),
        pca_explained_variance={b: float(v.sum()) for b, v in pca_new.explained.items()},
        refeat={"src": os.path.abspath(args.src), "old_pca_basis": meta["pca_basis"],
                "old_pca_basis_sha1": meta["pca_basis_sha1"],
                "check_rows": int(len(diffs)), "check_max_diff_p50_p99_max": [float(v) for v in q],
                "seconds": round(time.time() - t0, 1)})
    os.makedirs(args.output, exist_ok=True)
    for name in LINKS:
        src, dst = os.path.join(os.path.abspath(args.src), name), os.path.join(args.output, name)
        if os.path.exists(src) and not os.path.lexists(dst):
            os.symlink(src, dst)
    tmp = os.path.join(args.output, "features.tmp.npz")
    np.savez(tmp, **record)
    os.replace(tmp, out_npz)
    with open(os.path.join(args.output, "features_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    if os.path.isdir(tmp_out):
        import shutil
        shutil.rmtree(tmp_out)
    print(f"{n} rows x {dim} dims -> {out_npz} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
