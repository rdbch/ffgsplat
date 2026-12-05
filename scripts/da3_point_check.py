"""DA3 depth check of an existing EDGS extraction (no EDGS rerun) -> per-point flags + a clean PLY.

Per scene (DL3DV layout, <root>/<scene>/gaussian_splat with images_4, sparse, da3mono):
  1. Alignment (as koalags align_mono_depth.py): for every image, the COLMAP sparse points it observes
     are projected into it and z = a * d + b is fitted to the DA3 depth d at their pixels (least squares,
     refitted on the inliers |res| <= clip x median |res|, --iters times; < --min_points inliers or
     a <= 0: no fit). -> align.json
  2. Points: every scene row of <edgs_dir>/<scene>/features.npz (xyz from its point_cloud.ply) gets
     its depth in its reference camera (ref_cam) and the aligned DA3 depth at its reference pixel
     (ref_uv), at the nearest map pixel and over its 3 x 3 neighbourhood (DA3 blurs depth edges:
     a point counts as consistent if any of the 9 agrees within --tol). -> point_check.npz
       z_ref, da_align (centre pixel), rel (z_ref / da_align - 1), rel_best (smallest |rel| of the 3 x 3),
       da_rel (raw DA3 / the image's median raw DA3, scale free), and the flags behind (z_ref <= 0),
       no_fit (image without a fit, or fit rel_err > --align_skip: DA3 test skipped, row kept), far (da_rel > --far_rel, if set), inconsistent (|rel_best| > --tol),
       keep (valid scene row that passes everything; sky rows: keep = valid, untouched).
     All arrays have the length of features.npz (row-aligned), sky rows NaN / False.
  3. clean.ply: the kept scene points (xyz + rgb from the PLY's DC colour), for viewing.

    python scripts/da3_point_check.py --scene 07d9f972 [--tol 0.25] [--far_rel 0]
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import tifffile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.datasets.colmap import Parser, ParserConfig  # noqa: E402

C0 = 0.28209479177387814


def fit(d, z, iters, clip):
    inl = np.ones(len(d), bool)
    a = b = None
    for _ in range(iters):
        if inl.sum() < 3:
            break
        A = np.stack([d[inl], np.ones(inl.sum())], 1)
        a, b = np.linalg.lstsq(A, z[inl], rcond=None)[0]
        r = np.abs(a * d + b - z)
        inl = r <= clip * max(np.median(r[inl]), 1e-9)
    return a, b, inl


def read_ply(path):
    with open(path, "rb") as f:
        props, n = [], 0
        while (line := f.readline().decode().strip()) != "end_header":
            w = line.split()
            if w[0] == "element" and w[1] == "vertex":
                n = int(w[2])
            elif w[0] == "property":
                props.append((w[-1], {"float": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4"}[w[1]]))
        return np.fromfile(f, dtype=np.dtype(props), count=n)


def write_ply(path, xyz, rgb):
    a = np.empty(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    a["x"], a["y"], a["z"] = xyz.T
    a["red"], a["green"], a["blue"] = rgb.T
    with open(path, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(a)}\nproperty float x\nproperty float y\n"
                 "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
        a.tofile(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True, help="scene id (prefix ok)")
    ap.add_argument("--root", default="/projects/hpc/radub/datasets/dl3dv")
    ap.add_argument("--edgs_dir", default="/projects/hpc/radub/experiments/edgs_feat_dl3dv_sky_cplx_v2_trim")
    ap.add_argument("--out_dir", default="/projects/hpc/radub/experiments/edgs_da3_check")
    ap.add_argument("--depth_name", default="da3mono")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--clip", type=float, default=3.0)
    ap.add_argument("--min_points", type=int, default=50)
    ap.add_argument("--tol", type=float, default=0.25, help="max |z_ref / aligned DA3 - 1| (best of the 3 x 3), inside --ramp_r0")
    ap.add_argument("--tol_out", type=float, default=None, help="tol beyond --ramp_r1 (default: --tol); linear in between")
    ap.add_argument("--ramp_r0", type=float, default=0.5, help="radius (x sky radius, from the sky centre) where the ramp starts")
    ap.add_argument("--ramp_r1", type=float, default=0.75, help="radius where tol reaches --tol_out")
    ap.add_argument("--align_k", type=float, default=0.0,
                    help="per-image tol floor: tol_eff = max(tol(r), align_k x that image's fit rel_err); 0 = off")
    ap.add_argument("--align_skip", type=float, default=0.0,
                    help="images whose fit rel_err exceeds this get no DA3 test (their points are kept unless "
                         "behind the camera); 0 = off")
    ap.add_argument("--max_r", type=float, default=0.0, help="drop scene points beyond this radius (x sky radius); 0 = off")
    ap.add_argument("--far_rel", type=float, default=0.0, help="drop da_rel above this; 0 = off")
    ap.add_argument("--slim", action="store_true",
                    help="point_check.npz with `keep` only (what the trainer reads) and no clean.ply (DL3DV-1K/10K: ~5 MB "
                         "instead of ~170 MB per scene); summary.json unchanged")
    a = ap.parse_args()
    tic = time.time()

    scene = os.path.basename(glob.glob(f"{a.root}/{a.scene}*")[0])
    gs = f"{a.root}/{scene}/gaussian_splat"
    out = f"{a.out_dir}/{scene}"
    os.makedirs(out, exist_ok=True)
    parser = Parser(ParserConfig(data_dir=gs, factor=4, normalize=False))
    stem_of = lambda n: os.path.splitext(os.path.basename(n))[0]
    pidx = {stem_of(n): i for i, n in enumerate(parser.image_names)}

    # 1. per-image affine fit to the sparse points
    maps, fits, med_raw = {}, {}, {}
    for i, name in enumerate(parser.image_names):
        st = stem_of(name)
        dep = tifffile.imread(f"{gs}/{a.depth_name}/{st}.tif").astype(np.float32)
        maps[st] = dep
        med_raw[st] = float(np.median(dep))
        idx = parser.point_indices.get(name)
        if idx is None:
            continue
        K = parser.Ks_dict[parser.camera_ids[i]]
        W, H = parser.imsize_dict[parser.camera_ids[i]]
        w2c = np.linalg.inv(parser.camtoworlds[i])
        X = parser.points[idx] @ w2c[:3, :3].T + w2c[:3, 3]
        z = X[:, 2]
        u, v = X[:, 0] / z * K[0, 0] + K[0, 2], X[:, 1] / z * K[1, 1] + K[1, 2]
        ok = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        dh, dw = dep.shape
        d = dep[np.clip((v[ok] * dh / H).astype(int), 0, dh - 1), np.clip((u[ok] * dw / W).astype(int), 0, dw - 1)]
        z = z[ok]
        good = np.isfinite(d)
        d, z = d[good].astype(np.float64), z[good].astype(np.float64)
        if len(d) < 3:
            continue
        fa, fb, inl = fit(d, z, a.iters, a.clip)
        if fa is None or fa <= 0 or inl.sum() < a.min_points:
            continue
        fits[st] = {"a": float(fa), "b": float(fb), "n": int(inl.sum()),
                    "rel_err": float(np.median(np.abs(fa * d[inl] + fb - z[inl]) / z[inl]))}
    json.dump(fits, open(f"{out}/align.json", "w"), indent=1)
    rel_err = np.array([f["rel_err"] for f in fits.values()])
    print(f"{scene[:8]} | align: {len(fits)} / {len(parser.image_names)} images fitted, rel_err median "
          f"{np.median(rel_err):.4f} p90 {np.percentile(rel_err, 90):.4f}, inliers / image median "
          f"{int(np.median([f['n'] for f in fits.values()]))}", flush=True)

    # 2. the EDGS rows
    ed = f"{a.edgs_dir}/{scene}"
    meta = json.load(open(f"{ed}/features_meta.json"))
    z_npz = np.load(f"{ed}/features.npz")
    valid, ref_cam, ref_uv = z_npz["valid"], z_npz["ref_cam"].astype(np.int64), z_npz["ref_uv"].astype(np.float64)
    sky = z_npz["is_sky"] if "is_sky" in z_npz.files else np.zeros(len(valid), bool)
    ply = read_ply(glob.glob(f"{ed}/point_cloud/*/point_cloud.ply")[0])
    assert len(ply) == len(valid), (len(ply), len(valid))
    xyz = np.stack([ply["x"], ply["y"], ply["z"]], 1).astype(np.float64)
    names = [stem_of(n) for n in meta["camera_names"]]
    N = len(valid)
    z_ref, da_al, rel, rel_best, da_rel = (np.full(N, np.nan, np.float32) for _ in range(5))
    no_fit = np.zeros(N, bool)
    img_err = np.full(N, np.nan, np.float32)
    scene_rows = valid & ~sky
    align_px = []
    for c in np.unique(ref_cam[scene_rows]):
        st = names[c]
        rows = np.flatnonzero(scene_rows & (ref_cam == c))
        i = pidx[st]
        w2c = np.linalg.inv(parser.camtoworlds[i])
        X = xyz[rows] @ w2c[:3, :3].T + w2c[:3, 3]
        z_ref[rows] = X[:, 2]
        # sanity: our projection of the point vs its stored reference pixel
        K = parser.Ks_dict[parser.camera_ids[i]]
        W, H = parser.imsize_dict[parser.camera_ids[i]]
        with np.errstate(divide="ignore", invalid="ignore"):
            uvp = np.stack([(X[:, 0] / X[:, 2] * K[0, 0] + K[0, 2]) / W * 2 - 1,
                            (X[:, 1] / X[:, 2] * K[1, 1] + K[1, 2]) / H * 2 - 1], 1)
        align_px.append(np.linalg.norm((uvp - ref_uv[rows]) * 0.5 * np.array([W, H]), axis=1))
        dep = maps[st]
        dh, dw = dep.shape
        px = np.clip(np.round((ref_uv[rows, 0] + 1) / 2 * dw - 0.5).astype(int), 0, dw - 1)
        py = np.clip(np.round((ref_uv[rows, 1] + 1) / 2 * dh - 0.5).astype(int), 0, dh - 1)
        da_rel[rows] = dep[py, px] / med_raw[st]
        f = fits.get(st)
        if f is None or (a.align_skip > 0 and f["rel_err"] > a.align_skip):
            no_fit[rows] = True
            continue
        img_err[rows] = f["rel_err"]
        al = f["a"] * dep + f["b"]
        da_al[rows] = al[py, px]
        with np.errstate(divide="ignore", invalid="ignore"):
            rel[rows] = z_ref[rows] / da_al[rows] - 1
            best = np.full(len(rows), np.inf)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    r = z_ref[rows] / al[np.clip(py + dy, 0, dh - 1), np.clip(px + dx, 0, dw - 1)] - 1
                    best = np.where(np.abs(r) < np.abs(best), r, best)
        rel_best[rows] = best
    align_px = float(np.nanmedian(np.concatenate(align_px)))

    # tolerance by distance from the sky-sphere centre, in sky radii (as the da3_clean viewer)
    tol_out = a.tol if a.tol_out is None else a.tol_out
    r = np.linalg.norm(xyz - np.asarray(meta["sky"]["centre"]), axis=1) / meta["sky"]["radius"]
    t = np.clip((r - a.ramp_r0) / max(a.ramp_r1 - a.ramp_r0, 1e-9), 0, 1)
    tol_r = a.tol + (tol_out - a.tol) * t
    if a.align_k > 0:
        tol_r = np.maximum(tol_r, a.align_k * np.nan_to_num(img_err, nan=0.0))
    beyond = scene_rows & (r > a.max_r) if a.max_r > 0 else np.zeros(N, bool)
    behind = scene_rows & ~(z_ref > 0)
    far = scene_rows & (da_rel > a.far_rel) if a.far_rel > 0 else np.zeros(N, bool)
    inconsistent = scene_rows & ~no_fit & ~behind & ~(np.abs(rel_best) <= tol_r)
    # no_fit rows (no fit, or fit worse than --align_skip) skip the DA3 test but keep the other checks
    keep = np.where(sky, valid, scene_rows & ~behind & ~far & ~beyond & ~inconsistent)
    if a.slim:
        np.savez(f"{out}/point_check.npz", keep=keep)
    else:
        np.savez(f"{out}/point_check.npz", z_ref=z_ref, da_align=da_al, rel=rel, rel_best=rel_best, da_rel=da_rel,
                 r=r.astype(np.float32), img_align_err=img_err, tol_eff=tol_r.astype(np.float32), behind=behind, no_fit=no_fit, far=far, beyond=beyond, inconsistent=inconsistent, keep=keep)

    ns = int(scene_rows.sum())
    centre_only = scene_rows & ~no_fit & ~behind & ~(np.abs(rel) <= tol_r)
    ar = np.abs(rel_best[scene_rows & ~no_fit & ~behind])
    summary = {
        "scene": scene, "valid_scene_points": ns, "kept": int((keep & ~sky).sum()),
        "untested_kept": int((no_fit & scene_rows).sum()), "dropped": {"behind": int(behind.sum()), "far": int(far.sum()),
                    "beyond_max_r": int(beyond.sum()), "inconsistent": int(inconsistent.sum())},
        "inconsistent_centre_pixel_only": int(centre_only.sum()),
        "rel_best_abs": {"median": float(np.nanmedian(ar)), "p90": float(np.nanpercentile(ar, 90)),
                         "p99": float(np.nanpercentile(ar, 99))},
        "tol": a.tol, "tol_out": tol_out, "align_k": a.align_k, "align_skip": a.align_skip, "ramp_r": [a.ramp_r0, a.ramp_r1], "max_r": a.max_r, "far_rel": a.far_rel, "align_images": len(fits), "images": len(parser.image_names),
        "align_rel_err_median": float(np.median(rel_err)), "ref_uv_check_px": align_px,
        "seconds": round(time.time() - tic, 1),
    }
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
    print(f"{scene[:8]} | ref_uv check {align_px:.2f} px | {ns:,} valid scene points -> kept {summary['kept']:,} "
          f"({100 * summary['kept'] / ns:.2f} %) | dropped behind {behind.sum():,}, untested (no or poor fit, kept) {(no_fit & scene_rows).sum():,}, "
          f"far {far.sum():,}, inconsistent {inconsistent.sum():,} (centre pixel only would be {centre_only.sum():,}) | "
          f"|rel| median {summary['rel_best_abs']['median']:.3f} p90 {summary['rel_best_abs']['p90']:.3f}", flush=True)

    # 3. clean PLY for viewing
    if a.slim:
        print(f"{scene[:8]} | -> {out} (slim, {time.time() - tic:.0f} s)", flush=True)
        return
    k = keep & ~sky
    rgb = (np.clip(0.5 + C0 * np.stack([ply["f_dc_0"], ply["f_dc_1"], ply["f_dc_2"]], 1)[k], 0, 1) * 255).round().astype(np.uint8)
    write_ply(f"{out}/clean.ply", xyz[k].astype(np.float32), rgb)
    print(f"{scene[:8]} | -> {out} ({time.time() - tic:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
