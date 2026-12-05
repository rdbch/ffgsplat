#!/bin/bash
#SBATCH --job-name=svb
#SBATCH --partition=main
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%A_%a.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%A_%a.err
# One stage of ffgsplat/scripts/analysis/skip_vs_backbone.py (CMD=weights|forward|grads|aggregate).
# GPU, array and dependencies are set by jobs/analysis/skip_vs_backbone_submit.sh.
#   forward: array task i of n -> --shard i/n (scenes round-robin, all STEPS per scene)
#   grads:   array task i      -> the i-th of STEPS
set -uo pipefail
export WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
VENV=$WORK/.venvs/ffgs
EXTRA=$WORK/.venvs/gsplat_examples_extra
REPO=$WORK/ffgsplat
: "${CMD:?CMD=weights|forward|grads|aggregate}" "${RUN:?}" "${OUT:?}"
STEPS=${STEPS:-"004999 014999 029999 059999 099999 149999 199999"}
EXTRA_ARGS=${EXTRA_ARGS:-}
ARGS="$CMD --run_dir $RUN --out $OUT"
case $CMD in
  forward) ARGS="$ARGS --steps $STEPS --shard ${SLURM_ARRAY_TASK_ID:-0}/${SLURM_ARRAY_TASK_COUNT:-1}" ;;
  grads)   S=($STEPS); ARGS="$ARGS --steps ${S[${SLURM_ARRAY_TASK_ID:-0}]}" ;;
  worker)  ARGS="$ARGS --steps $STEPS" ;;   # work queue: claims scenes / grad steps from $OUT/claims
esac
NV=""; [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && NV=--nv
echo "Job ${SLURM_JOB_ID} (array ${SLURM_ARRAY_JOB_ID:-}_${SLURM_ARRAY_TASK_ID:-}) on $(hostname) at $(date); GPU ${CUDA_VISIBLE_DEVICES:-none}"
echo "python scripts/analysis/skip_vs_backbone.py $ARGS $EXTRA_ARGS"
apptainer exec $NV --bind /projects/hpc/radub "$IMAGE" bash -c "
    source $VENV/bin/activate
    export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export PYTHONPATH=.:$EXTRA\${PYTHONPATH:+:\$PYTHONPATH}
    cd $REPO
    python scripts/analysis/skip_vs_backbone.py $ARGS $EXTRA_ARGS
"
rc=$?
echo "exit $rc at $(date)"
exit $rc
