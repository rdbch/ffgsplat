#!/usr/bin/env python3
"""DL3DV-1K scene (OPENCV) -> temporary undistorted copy in the benchmark layout (PINHOLE), so DA3,
delentropy, EDGS and da3_point_check.py run on it exactly as on the 133 benchmark scenes.

    <out>/<hash>/gaussian_splat/images_4/<name>.png   undistorted registered frames (cv2.remap INTER_LINEAR with
                                                       the JPEG package's maps = ffgsplat Parser's maps, full frame)
    <out>/<hash>/gaussian_splat/sparse/0/cameras.bin   one PINHOLE camera at the original size (3840x2160) with
                                                       K_full = package K x (orig / image size), so the Parser's
                                                       factor-4 intrinsics are the package's K exactly
    <out>/<hash>/gaussian_splat/sparse/0/{images,points3D}.bin   copied (poses / SfM points unchanged)

The frame equals the package's (cams.npz K, 960x540, no crop) and the Parser's on the raw scene with
ParserConfig.undistort_crop=False, so EDGS ref_uv / ref_cam line up with both.
    python export_undist.py --src <dl3dv_1k>/<hash> --pkg <dl3dv_1k_mm>/<hash> --out <root> [--workers 12]
"""
import argparse, json, shutil, struct
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

_M = None


def _init(m):
    global _M
    _M = m


def _work(a):
    src, dst = a
    img = cv2.imread(src, cv2.IMREAD_COLOR)
    und = cv2.remap(img, _M[0], _M[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    tmp = dst + ".tmp.png"
    assert cv2.imwrite(tmp, und, [cv2.IMWRITE_PNG_COMPRESSION, 1]), dst
    Path(tmp).rename(dst)


def write_pinhole(path, cam_id, w, h, fx, fy, cx, cy):
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<iiQQ", cam_id, 1, w, h))      # model 1 = PINHOLE
        f.write(struct.pack("<4d", fx, fy, cx, cy))


def read_camera_id(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        assert n == 1, f"{n} cameras"
        cid, model, w, h = struct.unpack("<iiQQ", f.read(24))
    return cid, model, w, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--pkg", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    h = a.src.name
    gs_in, gs = a.src / "gaussian_splat", a.out / h / "gaussian_splat"
    done = gs / "UNDIST_DONE"
    if done.exists():
        print(f"{h[:8]}: undistorted copy exists"); return
    c = np.load(a.pkg / "cams.npz")
    W, H = (int(v) for v in c["wh"])
    cw, ch = (int(v) for v in c["orig_wh"])
    K, Kd, D = c["K"], c["K_distorted"], c["dist"]
    names = [str(n) for n in c["names"]]
    cid, model, w0, h0 = read_camera_id(gs_in / "sparse/0/cameras.bin")
    assert (w0, h0) == (cw, ch), ((w0, h0), (cw, ch))
    (gs / "images_4").mkdir(parents=True, exist_ok=True)
    (gs / "sparse/0").mkdir(parents=True, exist_ok=True)

    # Parser: K_parser = K_file[:2] / 4 * (W / (cw // 4)) -> K_file = K * (cw // 4) / W * 4 per axis.
    sx, sy = (cw // 4) / W * 4, (ch // 4) / H * 4
    write_pinhole(gs / "sparse/0/cameras.bin", cid, cw, ch, K[0, 0] * sx, K[1, 1] * sy, K[0, 2] * sx, K[1, 2] * sy)
    for f in ("images.bin", "points3D.bin"):
        shutil.copyfile(gs_in / "sparse/0" / f, gs / "sparse/0" / f)

    if model == 1 or not np.any(D):
        raise SystemExit(f"{h[:8]}: camera model {model} without distortion; use the scene as it is")
    m1, m2 = cv2.initUndistortRectifyMap(Kd, D, None, K, (W, H), cv2.CV_32FC1)
    jobs = [(str(gs_in / "images_4" / n), str(gs / "images_4" / n)) for n in names
            if not (gs / "images_4" / n).exists()]
    with Pool(a.workers, initializer=_init, initargs=((m1, m2),)) as pool:
        pool.map(_work, jobs, chunksize=4)
    json.dump(dict(scene=h, n_frames=len(names), wh=[W, H], K=K.tolist(), orig_wh=[cw, ch]),
              open(gs / "undist.json", "w"), indent=1)
    done.touch()
    print(f"{h[:8]}: {len(names)} frames undistorted -> {gs}")


if __name__ == "__main__":
    main()
