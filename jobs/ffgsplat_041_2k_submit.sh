#!/bin/bash
# 041 on DL3DV-1K + 2K: the 041 model and recipe (jobs/ffgsplat_041_submit.sh: attention neck without conv,
# 1.29 M, Utonia-base x 0.3, plain image encoder + geo_xattn, PERC_LAMBDA=0.5, MUON_EXTEND=1), trained on the
# split data/splits/dl3dv_2k133.json = 2077 train scenes (120 benchmark + 979 DL3DV-1K + 978 DL3DV-2K), eval
# on the same 10 eval_seen + 13 eval_unseen scenes. Only the data changes against the 1K run.
#
# BEFORE the first run (each needs the data of the 978 new scenes; both skip scenes that are done):
#   1. normals + kNN scales:  FULL1K=1 SPLIT_NAME=dl3dv_2k133 sbatch --time=24:00:00 jobs/prep_036_nosky.slurm
#   2. scene cache: built for the missing scenes at the first start of the run (a few minutes), or beforehand
#      with scripts/035_build_scene_cache.py. The cache key does not depend on the split (2278e06c2e30).
# This script refuses to submit while step 1 is incomplete (CHECK=0 skips the test).
#
#   bash jobs/ffgsplat_041_2k_submit.sh         # the run: 2 x H200, 4 scenes per update, 20k steps
#   DRY=1 bash jobs/ffgsplat_041_2k_submit.sh   # print the run name and settings, submit nothing
# Same switches as jobs/ffgsplat_041_submit.sh (NECK_*, ROT_PARAM, OFFSET_SIGMA, TAG, ...), plus
# NUM_STEPS (20000: 80k scene samples = ~38 visits per scene; the 1K run has ~73), EVAL_EVERY, SAVE_EVERY,
# NGPUS, GRAD_ACCUM, CPUS, MEM (384G: ~145 GiB of points are memory-mapped, shared by the ranks).
set -euo pipefail
WORK=/projects/hpc/radub
export SPLIT_NAME=${SPLIT_NAME:-dl3dv_2k133}
SPLIT=$WORK/ffgsplat/data/splits/$SPLIT_NAME.json
[ -f "$SPLIT" ] || { echo "missing split $SPLIT (python3 jobs/dl3dv_merge.py --batch 2k --base dl3dv_1k133 --out dl3dv_2k133)"; exit 1; }
if [ "${CHECK:-1}" = 1 ]; then
    python3 - "$SPLIT" <<'PY' || { [ "${DRY:-0}" = 1 ] && echo "(DRY=1: continuing anyway)" || exit 1; }
import json, os, sys
W = "/projects/hpc/radub/experiments"
s = json.load(open(sys.argv[1]))
scenes = s["train"] + s["eval_seen"] + s["eval_unseen"]
miss = {d: [h for h in scenes if not os.path.isdir(f"{W}/{d}/{h}")]
        for d in ("normals_036_nosky", "knn_scale_ref_036_nosky", "scene_cache/2278e06c2e30")}
print(f"{sys.argv[1].split('/')[-1]}: train {len(s['train'])}, eval_seen {len(s['eval_seen'])}, eval_unseen {len(s['eval_unseen'])}; "
      + ", ".join(f"missing {d}: {len(v)}" for d, v in miss.items()))
if miss["normals_036_nosky"] or miss["knn_scale_ref_036_nosky"]:
    print("NOT READY: run  FULL1K=1 SPLIT_NAME=dl3dv_2k133 sbatch --time=24:00:00 jobs/prep_036_nosky.slurm  first")
    sys.exit(1)
PY
fi
export MEM=${MEM:-384G}
exec bash $WORK/jobs/ffgsplat_041_submit.sh "$@"
