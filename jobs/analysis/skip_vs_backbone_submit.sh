#!/bin/bash
# Skip-vs-backbone analysis of a finished run (default 031 / job 1765) as a work queue over every GPU size.
# Units: 23 scenes (eval forward + ablations, all 7 checkpoints each) + 7 grad checkpoints (4 eval_seen
# scenes x 16 views, train mode). Each worker claims the next free unit ($OUT/claims, atomic mkdir), so
# faster GPUs take more; workers with >= 40 GiB (3g, full) take the grad units first; a worker that starts after
# the queue is empty exits at once.
#   weights    1 CPU job (all 40 checkpoints)
#   workers    W_1G x 1g.18gb, W_2G x 2g.35gb, W_3G x 3g.71gb, W_FULL x full H200 (one array per size)
#   aggregate  1 CPU job, afterany on everything
#
#   bash jobs/analysis/skip_vs_backbone_submit.sh                  # full
#   SMOKE=1 bash jobs/analysis/skip_vs_backbone_submit.sh          # 1 checkpoint, 2 scenes (1g) + 1 grad scene (2g)
# Resubmitting after a crash: rm -r $OUT/claims first (finished units are skipped through their outputs).
set -euo pipefail
WORK=/projects/hpc/radub
SL=$WORK/jobs/analysis/skip_vs_backbone.slurm
export RUN=${RUN:-results/031_full_clean-t08-16_v2trim_sigmasky_grid0.01_off3vox_cluster32_opreg0.001_wu0.01_dl3dv120_edgs1000k-1250k_acc2x4_lr5.5e-4_muonmoonlight_200000}
export OUT=${OUT:-$WORK/experiments/skip_vs_backbone/031}
W_1G=${W_1G:-8} W_2G=${W_2G:-4} W_3G=${W_3G:-4} W_FULL=${W_FULL:-4}

if [ -n "${SMOKE:-}" ]; then
    export OUT=$OUT/smoke
    j1=$(STEPS="199999" EXTRA_ARGS="--scenes ${SMOKE_SCENES:-032dee9f 07d9f972}" CMD=forward \
         sbatch --parsable --job-name=svb_fwd_smoke --gres=gpu:nvidia_h200_1g.18gb:1 --time=02:00:00 $SL)
    j2=$(STEPS="199999" EXTRA_ARGS="--grad_scenes 1" CMD=grads \
         sbatch --parsable --job-name=svb_grad_smoke --gres=gpu:nvidia_h200_2g.35gb:1 --time=02:00:00 $SL)
    echo "smoke: forward $j1 (1g), grads $j2 (2g) -> $OUT"
    exit 0
fi

mkdir -p $OUT
if [ -d $OUT/claims ]; then echo "$OUT/claims exists (earlier run?): remove it first"; exit 1; fi
deps=$(CMD=weights sbatch --parsable --job-name=svb_weights --time=02:00:00 $SL)
for spec in "nvidia_h200_1g.18gb $W_1G" "nvidia_h200_2g.35gb $W_2G" "nvidia_h200_3g.71gb $W_3G" "nvidia_h200 $W_FULL"; do
    set -- $spec
    [ "$2" -gt 0 ] || continue
    j=$(CMD=worker sbatch --parsable --job-name=svb_worker --gres=gpu:$1:1 --array=0-$(($2 - 1)) $SL)
    echo "workers $1 x$2: $j"
    # 3g slices are often all taken by other users' multi-day jobs: those workers help if they start,
    # but the aggregate doesn't wait for them (scancel them once the queue is empty).
    [ "$1" = nvidia_h200_3g.71gb ] || deps="$deps:$j"
done
ja=$(CMD=aggregate sbatch --parsable --job-name=svb_agg --time=01:00:00 --dependency=afterany:$deps $SL)
echo "weights + workers: $deps; aggregate $ja -> $OUT"
