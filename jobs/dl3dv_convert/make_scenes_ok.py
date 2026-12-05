#!/usr/bin/env python3
"""Usable scenes of a downloaded DL3DV batch -> <pkg dir>/scenes_ok.txt (input of convert_1k.slurm,
check_1k_gpu.slurm and the points jobs). Usable = DONE + status.json ok + every PNG 960x540 + no frame
without its PNG. Done by hand for DL3DV-1K (979 scenes: 7103edc1 was 480x270).

    python3 make_scenes_ok.py $WORK/datasets/dl3dv_2k $WORK/datasets/dl3dv_2k_mm
"""
import json
import sys
from pathlib import Path

src, pkg = Path(sys.argv[1]), Path(sys.argv[2])
ok, bad = [], []
for d in sorted(p for p in src.iterdir() if len(p.name) == 64):
    st = d / "status.json"
    if not (d / "DONE").exists() or not st.exists():
        bad.append((d.name, "not DONE"))
        continue
    s = json.load(open(st))
    why = [w for w, cond in (("status not ok", not s.get("ok")),
                             (f"png sizes {s.get('png_sizes')}", s.get("png_sizes") != [[960, 540]]),
                             (f"{s.get('frames_missing_png')} frames without png", s.get("frames_missing_png", 1) != 0))
           if cond]
    (bad.append((d.name, "; ".join(why))) if why else ok.append(d.name))
pkg.mkdir(parents=True, exist_ok=True)
out = pkg / "scenes_ok.txt"
if out.exists():
    sys.exit(f"{out} exists: not overwritten (remove it first)")
out.write_text("\n".join(ok) + "\n")
print(f"{len(ok)} usable -> {out}; {len(bad)} excluded")
for h, why in bad:
    print(f"  {h[:8]} {why}")
