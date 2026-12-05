#!/usr/bin/env python3
"""Aggregate the DL3DV-1K package checks -> <pkg>/index.json (one entry per scene) + a printed report.
    python3 summarize_1k.py [<pkg_root>]
"""
import json, sys
from pathlib import Path

pkg = Path(sys.argv[1] if len(sys.argv) > 1 else "/projects/hpc/radub/datasets/dl3dv_1k_mm")
scenes = [l.strip() for l in open(pkg / "scenes_ok.txt") if l.strip()]
index, bad, missing = {}, [], {"pkg": [], "cpu": [], "gpu": []}
tot_frames = tot_mb = 0
gmax, rois, psnr_min = 0, {}, []
for h in scenes:
    d = pkg / h
    if not (d / "meta.json").exists():
        missing["pkg"].append(h); continue
    meta = json.load(open(d / "meta.json"))
    cpu = json.load(open(d / "check_cpu.json")) if (d / "check_cpu.json").exists() else None
    gpu = json.load(open(d / "check_gpu.json")) if (d / "check_gpu.json").exists() else None
    if gpu is not None and "gpu_vs_cv2_mean" in gpu:
        # re-judge with the final rule (check_pkg.py): decode / shape errors or mean |diff| > 3 levels
        gpu["errors"] = [e for e in gpu["errors"] if "differ by" not in e]
        if gpu["gpu_vs_cv2_mean"] > 3:
            gpu["errors"].append(f"mean |diff| {gpu['gpu_vs_cv2_mean']:.2f} > 3")
        gpu["ok"] = not gpu["errors"]
    if cpu is None: missing["cpu"].append(h)
    if gpu is None: missing["gpu"].append(h)
    ok = bool(cpu and cpu["ok"] and gpu and gpu["ok"])
    if (cpu and not cpu["ok"]) or (gpu and not gpu["ok"]):
        bad.append((h, (cpu or {}).get("errors"), (gpu or {}).get("errors")))
    index[h] = dict(ok=ok, n_frames=meta["n_frames"], n_colmap=meta["n_colmap"], jpg_mb=round(meta["jpg_mb"], 1),
                    wh=meta["wh"], parser_roi=(cpu or {}).get("parser_roi"),
                    psnr_vs_parser_png_min=min((cpu or {}).get("psnr_vs_parser_png") or [0]) or None,
                    gpu_vs_cv2_max=(gpu or {}).get("gpu_vs_cv2_max"))
    tot_frames += meta["n_frames"]; tot_mb += meta["jpg_mb"]
    if gpu: gmax = max(gmax, gpu["gpu_vs_cv2_max"])
    if cpu and cpu.get("parser_roi"): rois[str(cpu["parser_roi"])] = rois.get(str(cpu["parser_roi"]), 0) + 1
    if cpu and cpu.get("psnr_vs_parser_png"): psnr_min.append(min(cpu["psnr_vs_parser_png"]))
json.dump(dict(n_scenes=len(scenes), n_ok=sum(v["ok"] for v in index.values()), excluded={"7103edc1": "images_4 is 480x270", "48aaed5a": "COLMAP frames 385-394 have camera centres ~1e16"},
               scenes=index), open(pkg / "index.json", "w"), indent=1)
print(f"{len(scenes)} scenes listed, {len(index)} packaged, {sum(v['ok'] for v in index.values())} pass all checks")
print(f"frames {tot_frames}, JPEG {tot_mb / 1e3:.1f} GB")
print(f"missing: package {len(missing['pkg'])}, cpu check {len(missing['cpu'])}, gpu check {len(missing['gpu'])}")
print(f"PSNR vs Parser-undistorted PNG: worst scene {min(psnr_min):.1f} dB" if psnr_min else "")
gmeans = [v["gpu_vs_cv2_mean"] for v in (json.load(open(pkg / h / "check_gpu.json")) for h in index if (pkg / h / "check_gpu.json").exists()) if "gpu_vs_cv2_mean" in v]
if gmeans:
    print(f"GPU vs cv2 decode: mean |diff| median {sorted(gmeans)[len(gmeans) // 2]:.2f}, worst {max(gmeans):.2f} levels")
print(f"GPU vs cv2 decode: max single pixel {gmax} levels; Parser ROIs: {dict(sorted(rois.items(), key=lambda kv: -kv[1])[:5])}")
for h, ce, ge in bad[:30]:
    print("BAD", h[:8], ce, ge)
