"""Check `data.image_source=pkg` against the PNG path, without training.

For one scene of each dataset: the colmap Dataset with `load_images=True` (PNG, undistorted
in the worker) vs `load_images=False` + `Trainer._batch_pixels` (package JPEG, nvjpeg on the
GPU). Same views (train + val), same K / camtoworld / size; reports PSNR and mean |diff| of
the decoded package frames against the PNG pixels, and the time per 32-view batch.
"""
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, "/projects/hpc/radub/ffgsplat")
from core.trainer import Trainer, _collate_camera_batch, batch_hw  # noqa: E402
from data.datasets.colmap import Dataset, DatasetConfig, Parser, ParserConfig  # noqa: E402

W = Path("/projects/hpc/radub/datasets")
CASES = [
    ("133", W / "dl3dv", W / "dl3dv_mm", "032dee9fb0a8bc1b90871dc5fe950080d0bcd3caf166447f44e60ca50ac04ec7"),
    ("1K", W / "dl3dv_1k", W / "dl3dv_1k_mm", "001dccbc1f78146a9f03861026613d8e73f39f372b545b26118e37a23c740d5f"),
]
dev = torch.device("cuda")
ok = True
for tag, root, pkg, h in CASES:
    parser = Parser(ParserConfig(data_dir=str(root / h / "gaussian_splat"), factor=4, normalize=True))
    fake = SimpleNamespace(device=dev, cfg=SimpleNamespace(input=SimpleNamespace(image_pkg_dir=str(pkg / "{scene}"))))
    fake._image_pkg = lambda n, f=fake: Trainer._image_pkg(f, n)
    scene = SimpleNamespace(name=h)
    for split in ("train", "val"):
        png = Dataset(parser, DatasetConfig(split=split))
        jpg = Dataset(parser, DatasetConfig(split=split, load_images=False))
        items = list(range(0, len(png), max(1, len(png) // 32)))[:32]
        t0 = time.time(); bp = _collate_camera_batch([png[i] for i in items]); t_png = time.time() - t0
        t0 = time.time(); bj = _collate_camera_batch([jpg[i] for i in items]); t_meta = time.time() - t0
        torch.cuda.synchronize(); t0 = time.time()
        pj = Trainer._batch_pixels(fake, bj, scene); torch.cuda.synchronize(); t_dec = time.time() - t0
        pp = Trainer._batch_pixels(fake, bp, scene)
        same_cam = torch.equal(bp["K"], bj["K"]) and torch.equal(bp["camtoworld"], bj["camtoworld"])
        same_hw = batch_hw(bp) == batch_hw(bj) == tuple(pj.shape[1:3])
        mse = ((pj - pp) ** 2).flatten(1).mean(1)
        psnr = (-10 * torch.log10(mse.clamp_min(1e-12))).cpu().numpy()
        mad = ((pj - pp).abs().mean() * 255).item()
        good = same_cam and same_hw and psnr.min() > 33 and mad < 3
        ok &= good
        print(f"[{tag} {h[:8]} {split}] {len(items)} views {tuple(pj.shape)}: K/c2w equal {same_cam}, "
              f"size equal {same_hw}; pkg vs PNG PSNR min {psnr.min():.1f} / mean {psnr.mean():.1f} dB, "
              f"mean |diff| {mad:.2f} levels; PNG loader {t_png:.2f} s, pkg meta {t_meta*1e3:.1f} ms + "
              f"GPU decode {t_dec*1e3:.0f} ms -> {'OK' if good else 'FAIL'}")
print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
