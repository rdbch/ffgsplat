#!/bin/bash
# DL3DV points run (process_scene.sh per scene: undistort -> DA3 -> delentropy -> EDGS slim -> DA3 check)
# over a scene list: several process_scenes.slurm jobs sharing one claim dir, then (1K only, VERIFY=1)
# normals + trainer loader check + report over all scenes (pilot_verify.slurm, afterany).
#   bash submit_all.sh                                   # DL3DV-1K as run on 2026-11-25 (6x 1g, 4x 2g, 2x 3g)
#   BATCH=2k SLICES="h200:2 2g.35gb:4 1g.18gb:4" DEP=afterany:<convert job> bash submit_all.sh
# BATCH=<b> reads datasets/dl3dv_<b>{,_mm}, writes experiments/edgs_<b>_slim + edgs_<b>_da3_check_t08-16
# (claims in edgs_<b>_slim/_claims) and skips the 1K-only verify step (prep_036_nosky.slurm checks the
# points through the trainer's loader instead). SLICES: <gres>:<count>, "h200" = a full GPU.
set -e
W=/projects/hpc/radub; D=$W/jobs/dl3dv1k_points
BATCH=${BATCH:-1k}
export SRC=$W/datasets/dl3dv_$BATCH PKG=$W/datasets/dl3dv_${BATCH}_mm
export EDGS_OUT=$W/experiments/edgs_${BATCH}_slim CHK=$W/experiments/edgs_${BATCH}_da3_check_t08-16
CLAIM_DIR=$EDGS_OUT/_claims
if [ "$BATCH" = 1k ]; then LIST=$W/experiments/dl3dv1k_all_scenes.txt; else LIST=$W/experiments/dl3dv${BATCH}_all_scenes.txt; fi
cp $PKG/scenes_ok.txt $LIST
echo "$(wc -l < $LIST) scenes: $SRC -> $EDGS_OUT, claims $CLAIM_DIR"
ids=()
for spec in ${SLICES:-1g.18gb:6 2g.35gb:4 3g.71gb:2}; do
  g=${spec%:*}; n=${spec#*:}
  if [ "$g" = h200 ]; then gres=nvidia_h200; else gres=nvidia_h200_$g; fi
  for i in $(seq $n); do
    ids+=($(sbatch --parsable ${DEP:+--dependency=$DEP} --job-name=dl3dv${BATCH}_points --gres=gpu:$gres:1 \
            $D/process_scenes.slurm $LIST $CLAIM_DIR))
  done
done
echo "points jobs: ${ids[*]}"
if [ "${VERIFY:-$([ "$BATCH" = 1k ] && echo 1 || echo 0)}" = 1 ]; then
  dep=$(IFS=:; echo "${ids[*]}")
  v=$(sbatch --parsable --time=24:00:00 --job-name=dl3dv1k_normals_all --dependency=afterany:$dep $D/pilot_verify.slurm $LIST)
  echo "normals + loader check + report: $v"
fi
