#!/usr/bin/env python3
"""033: per scene, points per Utonia voxel of a forward's subset at the height-3 scale and at
scale 1, and the density-matched scale (backbone.coord_scale_mode=spacing) for several targets.
Loads the points as the trainer (031 config + dl3dv.align_up=camera_ground).
    python scripts/033_spacing_check.py --config_from <ckpt> --scenes <prefix> [key=value ...]"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
from omegaconf import OmegaConf
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.trainer_dl3dv import DL3DVTrainConfig, TrainerDL3DV, _points_per_voxel, _spacing_scale  # noqa

ap = argparse.ArgumentParser()
ap.add_argument("--config_from", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--scenes", nargs="+", required=True)
args, overrides = ap.parse_known_args()
cfg = OmegaConf.merge(OmegaConf.structured(DL3DVTrainConfig),
                      torch.load(args.config_from, map_location="cpu", weights_only=False)["config"],
                      OmegaConf.from_dotlist(overrides))
cfg.head.scale_ref = "none"; cfg.input.scale_ref_feature = False; cfg.input.backbone_input = "default"
cfg.trainer.output_dir = "/tmp/unused"
tr = TrainerDL3DV(cfg)
names = sorted(set(tr.split["train"]) | set(tr.split["eval_seen"]) | set(tr.split["eval_unseen"]))
for name in [n for n in names if any(n.startswith(p) for p in args.scenes)]:
    scene = tr._build_dl3dv_scene(name)[0]
    tr._load_points(scene)
    pts = scene.means[: len(scene.means) - scene.num_sky].numpy()
    sub = pts[np.random.default_rng(0).permutation(len(pts))[: scene.num_points]]
    z = pts[:, 2]; lo, hi = np.percentile(z, [1, 99]); s_h = 3.0 / (hi - lo)
    row = {"env": scene.environment, "height": float(hi - lo), "s_height": float(s_h),
           "ppv_s1": _points_per_voxel(sub, 0.01), "ppv_height": _points_per_voxel(sub, 0.01 / s_h)}
    for t in (1.2, 1.5, 2.0, 3.0):
        row[f"s_t{t}"] = _spacing_scale(sub, 1.0, t)[0]
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / f"{name}.json").write_text(json.dumps(row))
    print(name[:8], json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
