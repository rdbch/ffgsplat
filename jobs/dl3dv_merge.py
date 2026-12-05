#!/usr/bin/env python3
"""Add a processed DL3DV batch to the merged training roots + a new split (done by hand for DL3DV-1K).

Usable scene = in <pkg>/scenes_ok.txt + edgs_<b>_slim/<h>/PIPELINE_DONE + edgs_<b>_da3_check_t08-16/<h>/
point_check.npz. For each, symlinks (skipped if already pointing there; error if pointing elsewhere):
  datasets/dl3dv_merged/<h>             -> datasets/dl3dv_<b>/<h>
  datasets/dl3dv_mm_merged/<h>          -> datasets/dl3dv_<b>_mm/<h>
  experiments/edgs_merged/<h>           -> experiments/edgs_<b>_slim/<h>
  experiments/da3_check_t08-16_merged/<h> -> experiments/edgs_<b>_da3_check_t08-16/<h>
Split: --base (e.g. dl3dv_1k133.json) + the usable scenes appended to "train" (environment / category
"unknown" -> unbounded point budget, like the 1K scenes); eval_seen / eval_unseen unchanged. Refuses to
overwrite an existing split. New links do not affect running jobs (they read only their split's scenes).

    python3 dl3dv_merge.py --batch 2k --base dl3dv_1k133 --out dl3dv_2k133 [--dry_run]
"""
import argparse
import json
import os
from pathlib import Path

W = Path("/projects/hpc/radub")
SPLITS = W / "ffgsplat/data/splits"

ap = argparse.ArgumentParser()
ap.add_argument("--batch", required=True)
ap.add_argument("--base", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--dry_run", action="store_true")
a = ap.parse_args()
b = a.batch
roots = {  # merged dir -> batch dir
    W / "datasets/dl3dv_merged": W / f"datasets/dl3dv_{b}",
    W / "datasets/dl3dv_mm_merged": W / f"datasets/dl3dv_{b}_mm",
    W / "experiments/edgs_merged": W / f"experiments/edgs_{b}_slim",
    W / "experiments/da3_check_t08-16_merged": W / f"experiments/edgs_{b}_da3_check_t08-16",
}
listed = [l.strip() for l in open(W / f"datasets/dl3dv_{b}_mm/scenes_ok.txt") if l.strip()]
usable = [h for h in listed
          if (W / f"experiments/edgs_{b}_slim/{h}/PIPELINE_DONE").exists()
          and (W / f"experiments/edgs_{b}_da3_check_t08-16/{h}/point_check.npz").exists()]
print(f"batch {b}: {len(listed)} in scenes_ok.txt, {len(usable)} with points + DA3 check; "
      f"missing: {[h[:8] for h in listed if h not in usable][:20]}")

base = json.load(open(SPLITS / f"{a.base}.json"))
out_path = SPLITS / f"{a.out}.json"
if out_path.exists():
    raise SystemExit(f"{out_path} exists: not overwritten")
known = set(base["environment"])
clash = [h for h in usable if h in known]
if clash:
    raise SystemExit(f"{len(clash)} scenes already in {a.base}: {clash[:3]}")

made = skipped = 0
for h in usable:
    for mdir, bdir in roots.items():
        link, target = mdir / h, bdir / h
        if not target.exists():
            raise SystemExit(f"missing target {target}")
        if link.is_symlink() or link.exists():
            if os.readlink(link) != str(target):
                raise SystemExit(f"{link} points to {os.readlink(link)}, not {target}")
            skipped += 1
            continue
        if not a.dry_run:
            link.symlink_to(target)
        made += 1
print(f"links: {made} {'to make (dry run)' if a.dry_run else 'made'}, {skipped} already there")

split = dict(base)
split["train"] = list(base["train"]) + sorted(usable)
split["environment"] = {**base["environment"], **{h: "unknown" for h in usable}}
split["category"] = {**base["category"], **{h: "unknown" for h in usable}}
split["note"] = (base["note"] + f" + DL3DV-{b.upper()} {len(usable)} train scenes (environment unknown -> "
                 f"unbounded point budget; jobs/dl3dv_merge.py).")
print(f"split {a.out}: train {len(split['train'])} (base {len(base['train'])}), eval_seen "
      f"{len(split['eval_seen'])}, eval_unseen {len(split['eval_unseen'])}, scenes {len(split['environment'])}")
if not a.dry_run:
    json.dump(split, open(out_path, "w"), indent=1)
    print(f"wrote {out_path}")
