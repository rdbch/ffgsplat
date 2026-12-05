#!/usr/bin/env python3
"""DL3DV scene -> undistorted JPEG blob + cameras (step 1 of the 1K/10K pipeline).

Input : <scene>/gaussian_splat/{images_4/*.png, sparse/0/{cameras,images}.bin}   (OPENCV, 3840x2160 intrinsics)
Output: <out>/<hash>/
          images_jpg.npy   uint8 (total_bytes,)  all JPEGs concatenated (np.load(mmap_mode="r"))
          jpg_offsets.npy  int64 (N+1,)          frame i = blob[off[i]:off[i+1]]
          cams.npz         names (N,), K (3,3) PINHOLE at 960x540, w2c (N,4,4) COLMAP world->cam, wh, orig_params
          meta.json        stats (sizes, timings, undistortion, JPEG quality check)
Frames = COLMAP-registered images that exist in images_4, sorted by name (same order as ffgsplat colmap.py).

    python convert_scene.py --scene_dir <...>/<hash> --out <root> [--quality 95] [--bench]
"""
import argparse, json, os, struct, time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

W, H = 960, 540  # overwritten per scene from the first image


def read_cameras(path):
    nparams = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8}
    cams = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            cid, model, w, h = struct.unpack("<iiQQ", f.read(24))
            cams[cid] = (model, w, h, struct.unpack(f"<{nparams[model]}d", f.read(8 * nparams[model])))
    return cams


def read_images(path):
    out = []
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            iid, qw, qx, qy, qz, tx, ty, tz, cid = struct.unpack("<i7di", f.read(64))
            name = b""
            while (c := f.read(1)) != b"\0":
                name += c
            npts = struct.unpack("<Q", f.read(8))[0]
            f.read(24 * npts)
            out.append((name.decode(), np.array([qw, qx, qy, qz]), np.array([tx, ty, tz]), cid))
    return out


def qvec2rot(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def centered_undistort_K(K, D, width, height):
    """Copy of ffgsplat data/datasets/colmap.py centered_undistort_K (keep identical; check_pkg.py
    compares the package K with the Parser's to 1e-6): full frame, cx = W / 2, cy = H / 2, smallest
    common focal with no black pixels, from getOptimalNewCameraMatrix(alpha 0, centerPrincipalPoint)."""
    newK, _ = cv2.getOptimalNewCameraMatrix(K, D, (width, height), 0, (width, height), centerPrincipalPoint=True)
    newK = np.array(newK, dtype=np.float64)
    newK[0, 2], newK[1, 2] = width / 2.0, height / 2.0
    for _ in range(200):
        m1, m2 = cv2.initUndistortRectifyMap(K, D, None, newK, (width, height), cv2.CV_32FC1)
        if (m1 >= 0).all() and (m1 <= width - 1).all() and (m2 >= 0).all() and (m2 <= height - 1).all():
            return newK
        newK[0, 0] *= 1.0005
        newK[1, 1] *= 1.0005
    raise RuntimeError("centered_undistort_K: no focal without black pixels")


_MAP = None
_SHAPE = None


def _init(m, shape):
    global _MAP, _SHAPE
    _MAP, _SHAPE = m, shape


def work(args):
    path, q = args
    t0 = time.perf_counter()
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    t1 = time.perf_counter()
    und = img if _MAP is None else cv2.remap(img, _MAP[0], _MAP[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    t2 = time.perf_counter()
    ok, buf = cv2.imencode(".jpg", und, [cv2.IMWRITE_JPEG_QUALITY, q])
    t3 = time.perf_counter()
    assert ok and img.shape == _SHAPE, (path, img.shape, _SHAPE)
    return buf.tobytes(), (t1 - t0, t2 - t1, t3 - t2), os.path.getsize(path)


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 10 * np.log10(255 ** 2 / mse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--factor", type=int, default=4, help="Parser data_factor (images_4)")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--skip_done", action="store_true", help="skip if <out>/<hash>/meta.json exists")
    a = ap.parse_args()
    T0 = time.perf_counter()
    sd = Path(a.scene_dir)
    gs = sd / "gaussian_splat"
    out = Path(a.out) / sd.name
    if a.skip_done and (out / "meta.json").exists():
        und = json.load(open(out / "meta.json")).get("undistort", {})
        if und.get("model") in (0, 1) or und.get("centered_principal_point"):
            print(f"{sd.name[:8]}: done, skipping")
            return
        print(f"{sd.name[:8]}: package without the centred K, rebuilding")
    out.mkdir(parents=True, exist_ok=True)

    cams = read_cameras(gs / "sparse/0/cameras.bin")
    assert len(cams) == 1, f"{len(cams)} cameras"
    model, cw, ch, p = next(iter(cams.values()))
    first = sorted((gs / "images_4").glob("*.png"))[0]
    global W, H
    H, W = cv2.imread(str(first)).shape[:2]
    # Intrinsics exactly as data/datasets/colmap.py Parser: K[:2] /= factor, size //= factor,
    # then per-axis rescale to the actual image size.
    if model == 1:      # PINHOLE (benchmark copy, already undistorted)
        fx, fy, cx, cy = p; D = None
    elif model == 0:    # SIMPLE_PINHOLE
        fx, cx, cy = p; fy = fx; D = None
    elif model == 4:    # OPENCV (DL3DV-10K raw)
        fx, fy, cx, cy, k1, k2, p1, p2 = p; D = np.array([k1, k2, p1, p2])
    else:
        raise ValueError(f"camera model {model} not supported")
    f = a.factor
    sw, sh = W / (cw // f), H / (ch // f)
    K = np.array([[fx / f * sw, 0, cx / f * sw], [0, fy / f * sh, cy / f * sh], [0, 0, 1.0]])

    und = {"model": int(model), "K": K.tolist()}
    if D is not None:
        # new K: full frame, centred principal point, no black pixels (= ffgsplat Parser with
        # undistort_crop=False); also report what K-unchanged / gsplat's crop K would do
        newK = centered_undistort_K(K, D, W, H)
        gsK, roi = cv2.getOptimalNewCameraMatrix(K, D, (W, H), 0, (W, H))
        m1, m2 = cv2.initUndistortRectifyMap(K, D, None, newK, (W, H), cv2.CV_32FC1)
        m1k, m2k = cv2.initUndistortRectifyMap(K, D, None, K, (W, H), cv2.CV_32FC1)
        gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        disp = np.hypot(m1k - gx, m2k - gy)
        ones = np.full((H, W), 255, np.uint8)
        und.update(newK=newK.tolist(), dist=D.tolist(), roi=list(map(int, roi)), centered_principal_point=True,
                   gsplat_crop_K=gsK.tolist(),
                   focal_change_pct=float(100 * (newK[0, 0] / K[0, 0] - 1)),
                   sameK_max_shift_px=float(disp.max()), sameK_mean_shift_px=float(disp.mean()),
                   sameK_black_frac=float((cv2.remap(ones, m1k, m2k, cv2.INTER_LINEAR) < 255).mean()),
                   newK_black_frac=float((cv2.remap(ones, m1, m2, cv2.INTER_LINEAR) < 255).mean()))
        maps = (m1, m2)
    else:
        newK, maps = K, None
        D = np.zeros(4)

    imgs = sorted(read_images(gs / "sparse/0/images.bin"), key=lambda r: r[0])
    have = {f.name for f in (gs / "images_4").glob("*.png")}
    reg = [r for r in imgs if Path(r[0]).name in have]
    names = [Path(r[0]).name for r in reg]
    n_missing = len(imgs) - len(reg)
    w2c = np.stack([np.block([[qvec2rot(q), t[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]) for _, q, t, _ in reg])

    T1 = time.perf_counter()
    with Pool(a.workers, initializer=_init, initargs=(maps, (H, W, 3))) as pool:
        res = pool.map(work, [(str(gs / "images_4" / n), a.quality) for n in names], chunksize=4)
    T2 = time.perf_counter()
    blobs = [r[0] for r in res]
    tim = np.array([r[1] for r in res])
    png_bytes = sum(r[2] for r in res)
    off = np.zeros(len(blobs) + 1, np.int64)
    off[1:] = np.cumsum([len(b) for b in blobs])
    blob = np.frombuffer(b"".join(blobs), np.uint8)
    np.save(out / "images_jpg.npy", blob)
    np.save(out / "jpg_offsets.npy", off)
    np.savez(out / "cams.npz", names=np.array(names), K=newK, K_distorted=K, dist=D, w2c=w2c,
             wh=np.array([W, H]), camera_model=int(model), orig_params=np.array(p), orig_wh=np.array([cw, ch]))
    T3 = time.perf_counter()

    # JPEG quality check on 20 evenly spaced frames (vs undistorted PNG), several qualities
    qcheck = {}
    sel = np.linspace(0, len(names) - 1, min(20, len(names))).astype(int)
    rd = lambda i: cv2.imread(str(gs / "images_4" / names[i]))
    ref = [rd(i) if maps is None else cv2.remap(rd(i), maps[0], maps[1], cv2.INTER_LINEAR) for i in sel]
    for q in (85, 90, 95, 98):
        sz, ps = [], []
        for r in ref:
            ok, b = cv2.imencode(".jpg", r, [cv2.IMWRITE_JPEG_QUALITY, q])
            sz.append(len(b))
            ps.append(psnr(r, cv2.imdecode(b, cv2.IMREAD_COLOR)))
        qcheck[q] = dict(kb_per_frame=float(np.mean(sz)) / 1e3, psnr_vs_png=float(np.mean(ps)), psnr_min=float(np.min(ps)))

    meta = dict(
        scene=sd.name, n_frames=len(names), n_colmap=len(imgs), quality=a.quality,
        png_mb=png_bytes / 1e6, jpg_mb=float(off[-1]) / 1e6, raw_uint8_mb=len(names) * W * H * 3 / 1e6,
        jpg_kb_per_frame=float(off[-1]) / len(names) / 1e3, ratio_png_over_jpg=png_bytes / float(off[-1]),
        wh=[W, H], n_png_missing=n_missing, undistort=und,
        timing_ms_per_frame_single_core=dict(png_read=1e3 * float(tim[:, 0].mean()), remap=1e3 * float(tim[:, 1].mean()),
                                             jpeg_encode=1e3 * float(tim[:, 2].mean())),
        timing_s=dict(setup=T1 - T0, convert_wall=T2 - T1, write=T3 - T2, workers=a.workers),
        jpeg_quality_check=qcheck,
    )
    if a.bench:
        meta["bench"] = bench(out, names)
    json.dump(meta, open(out / "meta.json", "w"), indent=1)
    if a.bench:
        print(json.dumps(meta, indent=1))
    else:
        print(f"{sd.name[:8]}: {len(names)} frames ({n_missing} missing), {meta['jpg_mb']:.1f} MB jpg, "
              f"{W}x{H}, model {model}, {time.perf_counter() - T0:.1f} s")


def bench(out, names):
    import torch, torchvision
    from torchvision.io import decode_jpeg
    r = {"torch": torch.__version__, "torchvision": torchvision.__version__}
    t0 = time.perf_counter()
    blob = np.load(out / "images_jpg.npy", mmap_mode="r")
    off = np.load(out / "jpg_offsets.npy")
    r["open_memmap_ms"] = 1e3 * (time.perf_counter() - t0)
    n = min(180, len(names))
    idx = np.random.default_rng(0).choice(len(names), n, replace=False)
    t0 = time.perf_counter()
    bufs = [np.array(blob[off[i]:off[i + 1]]) for i in idx]
    r["gather_bytes_ms"] = 1e3 * (time.perf_counter() - t0)
    r["n_views"] = n
    r["gather_mb"] = sum(len(b) for b in bufs) / 1e6
    t0 = time.perf_counter()
    cpu = [cv2.imdecode(b, cv2.IMREAD_COLOR) for b in bufs]
    r["cpu_cv2_decode_ms_per_frame"] = 1e3 * (time.perf_counter() - t0) / n
    tens = [torch.from_numpy(b) for b in bufs]
    t0 = time.perf_counter()
    for t in tens[:30]:
        decode_jpeg(t)
    r["cpu_torchvision_decode_ms_per_frame"] = 1e3 * (time.perf_counter() - t0) / 30
    if torch.cuda.is_available():
        r["gpu"] = torch.cuda.get_device_name()
        decode_jpeg(tens[:8], device="cuda")
        torch.cuda.synchronize()
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            g = decode_jpeg(tens, device="cuda")
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        r["gpu_decode_batch_ms"] = [1e3 * t for t in times]
        r["gpu_decode_ms_per_frame"] = 1e3 * min(times) / n
        # same 180 frames as raw uint8, pinned host -> GPU copy (what a raw memmap would cost per step)
        raw = torch.from_numpy(np.stack(cpu)).pin_memory()
        raw.cuda(); torch.cuda.synchronize()
        t0 = time.perf_counter()
        raw.cuda(); torch.cuda.synchronize()
        r["raw_h2d_ms"] = 1e3 * (time.perf_counter() - t0)
        r["raw_h2d_mb"] = raw.numel() / 1e6
        d = max(int((g[i].permute(1, 2, 0).cpu().numpy().astype(int) - cpu[i][..., ::-1].astype(int)).__abs__().max()) for i in range(5))
        r["gpu_vs_cv2_max_abs_diff"] = d
        r["gpu_mem_peak_mb"] = torch.cuda.max_memory_allocated() / 1e6
    return r


if __name__ == "__main__":
    main()
