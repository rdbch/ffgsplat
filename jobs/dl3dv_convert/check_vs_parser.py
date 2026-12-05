#!/usr/bin/env python3
"""Check packaged scenes against ffgsplat's COLMAP Parser (factor 4, no normalization):
frame names / order, intrinsics, world->camera poses. Run inside the ffgs venv with the
gsplat_examples_extra PYTHONPATH, from $WORK/ffgsplat.

    python check_vs_parser.py <dl3dv_root> <pkg_root> <hash> [<hash> ...]
"""
import json, os, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/projects/hpc/radub/ffgsplat")
from data.datasets.colmap import Parser, ParserConfig  # noqa: E402

root, pkg = Path(sys.argv[1]), Path(sys.argv[2])
bad = 0
for h in sys.argv[3:]:
    c = np.load(pkg / h / "cams.npz")
    p = Parser(ParserConfig(data_dir=str(root / h / "gaussian_splat"), factor=4, normalize=False))
    pn = [os.path.basename(n) for n in p.image_names]
    names = list(c["names"])
    same_names = pn == names
    K = p.Ks_dict[p.camera_ids[0]]
    dK = float(np.abs(K - c["K"]).max()) if c["camera_model"] != 4 else float(np.abs(K - c["K_distorted"]).max())
    w2c_p = np.linalg.inv(p.camtoworlds) if same_names else None
    dpose = float(np.abs(w2c_p - c["w2c"]).max()) if same_names else float("nan")
    ok = same_names and dK < 1e-6 and dpose < 1e-6
    bad += not ok
    print(json.dumps(dict(scene=h[:8], ok=ok, n_parser=len(pn), n_pkg=len(names), same_names=same_names,
                          max_dK=dK, max_dpose=dpose, wh_parser=p.imsize_dict[p.camera_ids[0]],
                          wh_pkg=c["wh"].tolist())))
sys.exit(1 if bad else 0)
