#!/usr/bin/env python3
"""Check DL3DV JPEG packages (convert_scene.py output) against what ffgsplat's loaders expect.
Writes <pkg_root>/<hash>/check_{cpu,gpu}.json; exit code 1 if any scene fails.

CPU checks (--cpu):
  files      images_jpg.npy / jpg_offsets.npy / cams.npz / meta.json present; offsets start at 0,
             strictly increasing, end at the blob size; #frames = #names = #w2c
  jpeg       every frame starts FFD8 and ends FFD9, cv2-decodes to (H, W, 3) = cams.wh
  parser     ffgsplat data/datasets/colmap.py Parser(factor 4, normalize False): same frame names in
             the same order (= the trainer's view index), same world->camera poses, same
             undistorted K (getOptimalNewCameraMatrix alpha 0) -- the trainer indexes the package by
             parser image index; reports the Parser's undistortion ROI (it crops images to it)
  pixels     5 frames vs the PNG undistorted with the Parser's own maps (full frame, before its ROI
             crop): PSNR (JPEG q95 ~45 dB expected)
GPU check (--gpu):
  trainer    core/trainer.py Trainer._image_pkg (the trainer's own package reader, unchanged) +
             the same slicing and torchvision decode_jpeg(list, device=cuda) as Trainer._image_features,
             all frames in batches of 64; shape 3 x H x W uint8; max / mean |GPU - cv2| (RGB), fails on
             a decode / shape error or a mean > 3 levels (the max is reported only)

    python check_pkg.py --root <dl3dv_root> --pkg <pkg_root> --cpu --gpu <hash> [...]
    python check_pkg.py ... --list <file> --shard i --nshards n
"""
import argparse, json, os, sys, time, traceback
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

FFGS = "/projects/hpc/radub/ffgsplat"
sys.path.insert(0, FFGS)


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float(10 * np.log10(255 ** 2 / max(mse, 1e-12)))


def frames(blob, off):
    for i in range(len(off) - 1):
        yield i, np.asarray(blob[off[i]:off[i + 1]])


def check_cpu(root, pkg, h):
    from data.datasets.colmap import Parser, ParserConfig
    r, d = {"scene": h}, pkg / h
    errs = []
    for f in ("images_jpg.npy", "jpg_offsets.npy", "cams.npz", "meta.json"):
        if not (d / f).exists():
            errs.append(f"missing {f}")
    if errs:
        return {**r, "ok": False, "errors": errs}
    blob = np.load(d / "images_jpg.npy", mmap_mode="r")
    off = np.load(d / "jpg_offsets.npy")
    c = np.load(d / "cams.npz")
    names = [str(n) for n in c["names"]]
    W, H = (int(v) for v in c["wh"])
    n = len(off) - 1
    r.update(n_frames=n, mb=float(blob.size) / 1e6, wh=[W, H], camera_model=int(c["camera_model"]))
    if blob.dtype != np.uint8 or blob.ndim != 1:
        errs.append(f"blob dtype/ndim {blob.dtype}/{blob.ndim}")
    if off[0] != 0 or off[-1] != blob.size or not (np.diff(off) > 0).all():
        errs.append(f"offsets: first {off[0]}, last {off[-1]} vs blob {blob.size}, monotone {(np.diff(off) > 0).all()}")
    if not (n == len(names) == len(c["w2c"])):
        errs.append(f"counts: offsets {n}, names {len(names)}, w2c {len(c['w2c'])}")

    # every frame: markers + cv2 decode + shape
    t0 = time.perf_counter()
    bad = []
    for i, b in frames(blob, off):
        if not (b[0] == 0xFF and b[1] == 0xD8 and b[-2] == 0xFF and b[-1] == 0xD9):
            bad.append((i, "markers")); continue
        im = cv2.imdecode(b, cv2.IMREAD_COLOR)
        if im is None or im.shape != (H, W, 3):
            bad.append((i, None if im is None else list(im.shape)))
    r["cv2_decode_s"] = time.perf_counter() - t0
    if bad:
        errs.append(f"{len(bad)} frames fail cv2 decode/shape, e.g. {bad[:3]}")

    # vs ffgsplat's Parser
    p = Parser(ParserConfig(data_dir=str(root / h / "gaussian_splat"), factor=4, normalize=False))
    pn = [os.path.basename(x) for x in p.image_names]
    cid = p.camera_ids[0]
    r["n_parser"] = len(pn)
    if pn != names:
        diff = sorted(set(pn) ^ set(names))[:5]
        errs.append(f"names/order differ from Parser ({len(pn)} vs {n}), e.g. {diff}")
    else:
        dpose = float(np.abs(np.linalg.inv(p.camtoworlds) - c["w2c"]).max())
        r["max_dpose"] = dpose
        if dpose > 1e-6:
            errs.append(f"poses differ from Parser by {dpose:.2e}")
    dK = float(np.abs(p.Ks_dict[cid] - c["K"]).max())
    r["max_dK"] = dK
    if dK > 1e-6:
        errs.append(f"K differs from Parser's (undistorted) K by {dK:.2e}")
    r["pp_offset_px"] = [float(c["K"][0, 2] - W / 2), float(c["K"][1, 2] - H / 2)]
    if int(c["camera_model"]) == 4 and max(abs(v) for v in r["pp_offset_px"]) > 1e-6:
        errs.append(f"principal point not centred: {r['pp_offset_px']}")
    roi = p.roi_undist_dict.get(cid)
    r["parser_roi"] = None if roi is None else [int(v) for v in roi]
    r["parser_imsize"] = [int(v) for v in p.imsize_dict[cid]]
    if r["parser_imsize"] != [W, H]:
        errs.append(f"Parser image size {r['parser_imsize']} != package {[W, H]} (ParserConfig.undistort_crop?)")

    # pixels vs PNG undistorted with the Parser's maps
    if pn == names:
        ps = []
        for i in np.linspace(0, n - 1, min(5, n)).astype(int):
            png = cv2.imread(str(root / h / "gaussian_splat" / "images_4" / names[i]), cv2.IMREAD_COLOR)
            if cid in p.mapx_dict:
                png = cv2.remap(png, p.mapx_dict[cid], p.mapy_dict[cid], cv2.INTER_LINEAR)
            ps.append(psnr(cv2.imdecode(np.asarray(blob[off[i]:off[i + 1]]), cv2.IMREAD_COLOR), png))
        r["psnr_vs_parser_png"] = [round(v, 2) for v in ps]
        if min(ps) < 38:
            errs.append(f"PSNR vs Parser-undistorted PNG {min(ps):.1f} dB < 38")
    return {**r, "ok": not errs, "errors": errs}


def check_gpu(pkg, h):
    import torch
    from torchvision.io import decode_jpeg
    from core.trainer import Trainer
    r, errs = {"scene": h}, []
    # The trainer's own reader on a stand-in `self` (it only uses cfg.input.image_pkg_dir + __dict__).
    fake = SimpleNamespace(cfg=SimpleNamespace(input=SimpleNamespace(image_pkg_dir=str(pkg / "{scene}"))))
    blob, off = Trainer._image_pkg(fake, h)
    W, H = (int(v) for v in np.load(pkg / h / "cams.npz")["wh"])
    n = len(off) - 1
    dev = torch.device("cuda")
    maxd, sumd, t_dec = 0, 0.0, 0.0
    for s in range(0, n, 64):
        vlist = list(range(s, min(n, s + 64)))
        data = [torch.from_numpy(np.array(blob[off[v]:off[v + 1]])) for v in vlist]   # as Trainer._image_features
        torch.cuda.synchronize(); t0 = time.perf_counter()
        imgs = decode_jpeg(data, device=dev)
        torch.cuda.synchronize(); t_dec += time.perf_counter() - t0
        for v, im in zip(vlist, imgs):
            if im.dtype != torch.uint8 or tuple(im.shape) != (3, H, W):
                errs.append(f"frame {v}: {im.dtype} {tuple(im.shape)}"); continue
            ref = cv2.cvtColor(cv2.imdecode(np.asarray(blob[off[v]:off[v + 1]]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            dd = (im.permute(1, 2, 0).cpu().numpy().astype(np.int16) - ref).__abs__()
            maxd, sumd = max(maxd, int(dd.max())), sumd + float(dd.mean())
    r.update(n_frames=n, gpu_decode_ms_per_frame=1e3 * t_dec / max(n, 1), gpu_vs_cv2_max=maxd,
             gpu_vs_cv2_mean=sumd / max(n, 1))
    # nvjpeg and libjpeg differ in IDCT / chroma upsampling: isolated pixels at saturated colour edges
    # differ by up to ~75 levels (1K run), the mean stays < 2. Only a mean > 3 levels counts as a failure.
    if sumd / max(n, 1) > 3:
        errs.append(f"GPU vs cv2 decode: mean |diff| {sumd / max(n, 1):.2f} levels (> 3)")
    return {**r, "ok": not errs, "errors": errs[:5]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--pkg", required=True, type=Path)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--list"); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--skip_done", action="store_true")
    ap.add_argument("scenes", nargs="*")
    a = ap.parse_args()
    scenes = a.scenes or [l.strip() for l in open(a.list) if l.strip()]
    scenes = scenes[a.shard::a.nshards]
    nbad = 0
    for h in scenes:
        for kind, on in (("cpu", a.cpu), ("gpu", a.gpu)):
            if not on:
                continue
            out = a.pkg / h / f"check_{kind}.json"
            if (a.skip_done and out.exists() and json.load(open(out)).get("ok")
                    and out.stat().st_mtime > (a.pkg / h / "meta.json").stat().st_mtime):
                continue   # passed, and newer than the package
            t0 = time.perf_counter()
            try:
                r = check_cpu(a.root, a.pkg, h) if kind == "cpu" else check_gpu(a.pkg, h)
            except Exception as e:
                r = {"scene": h, "ok": False, "errors": [f"{type(e).__name__}: {e}"], "trace": traceback.format_exc()[-2000:]}
            r["seconds"] = time.perf_counter() - t0
            if (a.pkg / h).is_dir():
                json.dump(r, open(out, "w"), indent=1)
            nbad += not r["ok"]
            print(f"{kind} {h[:8]} {'OK ' if r['ok'] else 'BAD'} {r['seconds']:.1f}s "
                  + ("" if r["ok"] else "; ".join(r["errors"])), flush=True)
    print(f"done: {len(scenes)} scenes, {nbad} failed checks")
    sys.exit(1 if nbad else 0)


if __name__ == "__main__":
    main()
