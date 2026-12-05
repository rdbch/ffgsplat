"""Depth Anything 3 monocular depth (DA3MONO-LARGE) for the DL3DV scenes, as float32 TIFFs.

For every scene folder under --root with gaussian_splat/images_4, every image gets
<scene>/gaussian_splat/<out_name>/<image stem>.tif: DA3's relative depth (depth, not disparity;
arbitrary per-image scale), at DA3's processing resolution (longest side ~= --process_res, rounded
to the ViT patch); sample it with u * w / W, v * h / H. If the model returns a confidence, it goes
to <out_name>_conf/ (float16). Existing maps are skipped, so the job can be resumed.
Scale / offset per image: align_mono_depth.py (affine fit to the COLMAP sparse points).

    python scripts/da3_mono_depth_dl3dv.py --root $WORK/datasets/dl3dv [--scenes a b ...]
"""
import argparse
import glob
import os
import time

import numpy as np
import tifffile
import torch


def complete(path):
    """The map exists and holds its full float32 data (a killed writer leaves it short)."""
    if not os.path.exists(path):
        return False
    try:
        with tifffile.TiffFile(path) as t:
            h, w = t.pages[0].shape[:2]
        return os.path.getsize(path) >= h * w * 4
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--scenes", nargs="*", default=None, help="scene ids (prefixes ok); default all")
    ap.add_argument("--images", default="images_4")
    ap.add_argument("--out_name", default="da3mono")
    ap.add_argument("--model", default="depth-anything/DA3MONO-LARGE")
    ap.add_argument("--process_res", type=int, default=1008)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--claim_dir", default=None,
                    help="several jobs at once: each scene is claimed by an atomic mkdir here")
    a = ap.parse_args()

    from depth_anything_3.api import DepthAnything3

    scenes = sorted(d for d in os.listdir(a.root) if os.path.isdir(f"{a.root}/{d}/gaussian_splat/{a.images}"))
    if a.scenes:
        scenes = [s for s in scenes if any(s.startswith(p) for p in a.scenes)]
    model = DepthAnything3.from_pretrained(a.model).to("cuda").eval()
    print(f"{a.model} | {len(scenes)} scenes | res {a.process_res} | torch {torch.__version__}", flush=True)

    t_all = time.time()
    for si, sc in enumerate(scenes):
        base = f"{a.root}/{sc}/gaussian_splat"
        out, conf_out = f"{base}/{a.out_name}", f"{base}/{a.out_name}_conf"
        os.makedirs(out, exist_ok=True)
        paths = sorted(glob.glob(f"{base}/{a.images}/*.png") + glob.glob(f"{base}/{a.images}/*.jpg"))
        if a.claim_dir:
            os.makedirs(a.claim_dir, exist_ok=True)
            try:
                os.mkdir(f"{a.claim_dir}/{sc}")
            except FileExistsError:
                continue
        todo = [p for p in paths if not complete(f"{out}/{os.path.splitext(os.path.basename(p))[0]}.tif")]
        tic, meds, shape = time.time(), [], None
        for s in range(0, len(todo), a.batch):
            chunk = todo[s:s + a.batch]
            with torch.no_grad():
                pred = model.inference(chunk, process_res=a.process_res)
            for j, p in enumerate(chunk):
                stem = os.path.splitext(os.path.basename(p))[0]
                d = np.asarray(pred.depth[j], dtype=np.float32)
                shape = d.shape
                meds.append(float(np.median(d)))
                tmp = f"{out}/.{stem}.{os.getpid()}.tmp.tif"
                tifffile.imwrite(tmp, d)
                os.replace(tmp, f"{out}/{stem}.tif")  # atomic: no truncated map if a job dies
                if getattr(pred, "conf", None) is not None:
                    os.makedirs(conf_out, exist_ok=True)
                    tifffile.imwrite(f"{conf_out}/{stem}.tif", np.asarray(pred.conf[j], dtype=np.float16))
        n = len(todo)
        msg = (f"[{si + 1}/{len(scenes)}] {sc[:8]} | {n} new of {len(paths)} | "
               f"{(time.time() - tic) / max(n, 1):.3f} s/img")
        if n:
            msg += f" | map {shape[1]}x{shape[0]} | median depth {np.median(meds):.3g} (min {min(meds):.3g}, max {max(meds):.3g})"
        print(msg, flush=True)
    print(f"done in {(time.time() - t_all) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
