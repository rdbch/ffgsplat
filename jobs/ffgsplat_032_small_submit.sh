#!/bin/bash
# 032 small-split screens on one 3g.71gb slice each: train on the split's 10 eval_seen scenes
# (5 bounded / 5 unbounded; eval_seen = them, eval_unseen = the 13), 20k steps. Same recipe as
# jobs/ffgsplat_032_submit.sh (031 + changes) except the scale of the run:
#   1 slice, grad accum 2 x 32 cluster views = 64 views / update (= 1016's), LR 4e-4 (1016's at
#   64 views; 031 uses 5.5e-4 at 256), eval every 2000.
#
#   VARIANT=base bash jobs/ffgsplat_032_small_submit.sh   # A: 031's recipe
#   VARIANT=knn  bash jobs/ffgsplat_032_small_submit.sh   # C: + kNN scale residual + spacing input + init opacity 0.25
#   (extra sbatch flags, e.g. a dependency, via SBATCH_EXTRA="--dependency=afterok:<job>")
set -euo pipefail
WORK=/projects/hpc/radub
NUM_STEPS=${NUM_STEPS:-20000}
VARIANT=${VARIANT:?VARIANT=base or knn}

# ---- 031 settings (jobs/ffgsplat_031_submit.sh changes 1-9) ----
EDGS_DIR=$WORK/experiments/edgs_feat_dl3dv_sky_cplx_v2_trim/{scene}
SIGMA_FROM=sky
POINT_MASK_DIR=$WORK/experiments/edgs_da3_check_t08-16/{scene}
POINT_GRID_SIZE=0.01
MAX_OFFSET_VOXELS=3
VIEW_SAMPLING=cluster
VIEWS=32
GRAD_ACCUM=2
LR=4e-4
OPACITY_REG=0.001
WARMUP_PCT=0.01
EVAL_EVERY=${EVAL_EVERY:-2000}
MAX_OFFSET=$(awk "BEGIN {print $MAX_OFFSET_VOXELS * $POINT_GRID_SIZE}")

# ---- 032 changes (jobs/ffgsplat_032_submit.sh 10, 10b, 11) ----
EXTRA=()
case $VARIANT in
    base) VTAG=base ;;
    knn)
        INIT_OPACITY=${INIT_OPACITY:-0.25}
        VTAG=knnin_g1_opa${INIT_OPACITY}
        EXTRA=(head.scale_ref=knn "dl3dv.scale_ref_dir=$WORK/experiments/knn_scale_ref_032/{scene}" head.scale_gain=1.0
               input.scale_ref_feature=true head.init_opacity=$INIT_OPACITY) ;;
    *) echo "unknown VARIANT $VARIANT"; exit 1 ;;
esac

NAME=032s_${VTAG}_clean-t08-16_grid${POINT_GRID_SIZE}_off${MAX_OFFSET_VOXELS}vox_${VIEW_SAMPLING}${VIEWS}_dl3dv10seen_acc${GRAD_ACCUM}x1_lr${LR}_${NUM_STEPS}

cd $WORK/ffgsplat
TRAIN_ON=eval_seen EVAL_UNSEEN_LIMIT=null NUM_STEPS=$NUM_STEPS EVAL_EVERY=$EVAL_EVERY GRAD_ACCUM=$GRAD_ACCUM \
VIEW_SAMPLING=$VIEW_SAMPLING LR=$LR POINTS_BOUNDED=1000000 POINTS_UNBOUNDED=1250000 RESUME=${RESUME:-} \
sbatch --job-name=ffgs_032s_$VARIANT --gres=gpu:nvidia_h200_3g.71gb:1 --cpus-per-task=12 --mem=128G --time=3-00:00:00 \
    ${SBATCH_EXTRA:-} \
    $WORK/jobs/ffgsplat_022.slurm \
    trainer.cuda_memory_fraction=0.95 trainer.save_every=5000 data.train_batch_size=$VIEWS \
    "input.edgs_dir=$EDGS_DIR" input.sigma_from=$SIGMA_FROM "input.point_mask_dir=$POINT_MASK_DIR" \
    trainer.point_grid_size=$POINT_GRID_SIZE head.max_offset=$MAX_OFFSET \
    trainer.opacity_reg=$OPACITY_REG optimizer.warmup_pct=$WARMUP_PCT \
    "${EXTRA[@]}" \
    trainer.output_dir=results/$NAME wandb.name=$NAME
