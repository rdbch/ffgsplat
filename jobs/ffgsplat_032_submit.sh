#!/bin/bash
# 032 = 031 (job 1747 / 1765, wandb btbdet71) + per-point kNN reference scales (+ init opacity 0.25),
# changes 10-11 below. Needs the kNN distances first (once, CPU, ~30 min):
#   sbatch jobs/knn_scale_ref_032.slurm
# 031's header, kept for reference:
# 031: the "clean points" line. Base = 1016 (022 full: narrow LitePT, sky sphere + sigma PE,
# skip + colour residual, kNN views, culling, fp32, 120 train scenes, 1M / 1.25M points + all sky,
# 2 x full H200 x grad accum 4 x 8 views = 64 views per update, LR 4e-4, eval every 2000 on the
# 10 eval_seen + 13 eval_unseen). This file is the living config: every new change goes into the
# CHANGES block below (one line each, with its reason), the run name gets a tag, and the research
# log gets an entry. Keep the 1016 settings outside the block untouched.
#
#   bash jobs/ffgsplat_032_submit.sh                    # 200k steps (NUM_STEPS to change)
#   NUM_STEPS=20000 bash jobs/ffgsplat_032_submit.sh    # 20k screen (unseen ranking is set by 20k)
#   RESUME=<ckpt path> bash jobs/ffgsplat_032_submit.sh
set -euo pipefail
WORK=/projects/hpc/radub
NUM_STEPS=${NUM_STEPS:-200000}

# ============================== CHANGES vs 1016 ==============================
# 1. v2_trim EDGS extraction (native-res VGG, DINO stride 7) - the cleaning masks are row-aligned to it.
EDGS_DIR=$WORK/experiments/edgs_feat_dl3dv_sky_cplx_v2_trim/{scene}
# 2. PE mu / sigma from the stored (trimmed) sky sphere, as 025-027.
SIGMA_FROM=sky
# 3. Clean points: strict DA3 depth check (scripts/da3_point_check.py: tol 0.08 inside r 0.5 of the
#    sky sphere -> 0.16 at r 0.75, behind-camera points dropped); 12 scenes end below 1.25M points
#    and simply use all they have.
POINT_MASK_DIR=$WORK/experiments/edgs_da3_check_t08-16/{scene}
# 4. Base voxel 0.005 -> 0.01: at 0.005 a forward has 1.15 points / voxel, 77 % of points alone,
#    35 % isolated voxels, first pools only x1.4 / x1.8 (experiments/voxel_stats, 133 scenes);
#    0.01 ~ the median 8-NN spacing (0.0116), ~2 points / voxel.
POINT_GRID_SIZE=0.01
# 5. Offsets 1.5 -> 3 voxels (= 0.03 absolute, 4x 1016's 0.0075): room to fill the gaps the
#    cleaning leaves. Watch offset_sat_frac; > ~5 % means the points want more (cap 4 voxels).
MAX_OFFSET_VOXELS=3
# 6. Views: kNN (anchor + 7 nearest, one neighbourhood per forward) -> "cluster": the scene's training
#    cameras k-means'd by viewpoint (centre + look point) into 32 clusters, one random view from each
#    per forward = 32 views covering the whole scene (core/trainer.py view_clusters). Memory test
#    (jobs 1742-1745, 1 H200, 4 scenes, full points): 32 views fp32 = 32 GB / 39 reserved, 1.78 s per
#    2 forwards; culling then keeps ~100 % of the points (kNN: 56-88 %).
VIEW_SAMPLING=cluster
VIEWS=32
# 7. 4 x full H200, grad accum 1 -> 4 x 32 = 128 views per update (1016: 2 x 4 x 8 = 64); fp32
#    (bf16 still untested on its own; not needed for memory now: 1016 used ~100 GB / GPU).
NGPUS=4   # job RAM: node caps one job at 1 TiB (MaxMemPerNode); 1747 (44 workers / rank) ~600 GiB peak, 1765 (12 / rank) ~400 GiB -> 800G
# CPUs: 64 (-> 12 loader workers / rank); job 1747 with 192 CPUs used only ~12 cores, GPU-bound at 75-100 %
#   (loaders ~2 CPU-s / scene sample, 8 samples / 2.1 s step -> ~8 cores needed; 48 workers = ~6x headroom)
GRAD_ACCUM=1
# 7b. (2026-11-17, replaces 7's accum) grad accum 2 -> 4 GPUs x 2 micro-batches = 8 scenes per update
#     (= 1016's scene count; each micro-batch is one scene), x 32 views = 256 views per update.
#     ~2 s / step -> 200k steps ~ 4.6 days + evals (7-day limit).
GRAD_ACCUM=2
# 7c. LR 4e-4 -> 5.5e-4: same scene count as 1016 but 4x the views per scene; sqrt scaling on views
#     (x1.41 for 2x) rounded down since views of one scene are correlated. Loss = mean over all views
#     of the update (per-view / num_views, 1 / accum, all-reduce / world size); Muon + AdamW share it.
LR=5.5e-4
# 8. Opacity regularizer 0.01 -> 0.001 (0.001 x mean opacity, once per forward).
OPACITY_REG=0.001
# 9. LR warmup 5 % -> 1 % of the steps = 2k steps at 200k (5 % was 10k; 1016: 3k of 60k).
#    OneCycle: linear 0.1 x LR -> LR, then cosine to 0.01 x LR at the last step.
WARMUP_PCT=0.01
# 10. (032, 2026-11-19) Per-point reference scale: head.scale_ref=knn. 031 at 70k (viewers/infer_031):
#     median max-axis scale 0.0110 vs init 0.0100 - still at its constant init, while the scenes'
#     point spacing spans ~18x (8-NN median 0.002-0.036). Now log-scale = residual on each point's
#     3-NN RMS distance in the full clean cloud x (N_full / N_forward)^(1/3) (sky among sky),
#     precomputed by scripts/032_knn_scale_ref.py; every Gaussian starts at its neighbour spacing,
#     as simple_trainer's init.
SCALE_REF=knn
SCALE_REF_DIR=$WORK/experiments/knn_scale_ref_032/{scene}
SCALE_GAIN=1.0      # x10 ~ vanilla's scales/means LR ratio; left at 1 so 10 is tested on its own
# 10b. (032) The same reference scale also as a network input: log(s_ref / grid) as one more channel
#      (before the sky flag, through the feature MLP), so the network sees the local point spacing.
SCALE_REF_FEATURE=true
# 11. (032) Init opacity 0.1 -> 0.25: 031 mean opacity stayed at ~0.1 (= init) for 70k steps with 45 %
#     below 0.05; the sigmoid slope is 2.1x larger at 0.25 and the scale gradient ~ opacity.
INIT_OPACITY=0.25
# (next changes go here)
# =============================================================================
EVAL_EVERY=${EVAL_EVERY:-4000}

MAX_OFFSET=$(awk "BEGIN {print $MAX_OFFSET_VOXELS * $POINT_GRID_SIZE}")
TAG="clean-t08-16_v2trim_sigmasky_grid${POINT_GRID_SIZE}_off${MAX_OFFSET_VOXELS}vox_${VIEW_SAMPLING}${VIEWS}_opreg${OPACITY_REG}_wu${WARMUP_PCT}_scale${SCALE_REF}g${SCALE_GAIN}in${SCALE_REF_FEATURE}_opa${INIT_OPACITY}"
NAME=032_full_${TAG}_dl3dv120_edgs1000k-1250k_acc${GRAD_ACCUM}x${NGPUS}_lr${LR}_muonmoonlight_${NUM_STEPS}

cd $WORK/ffgsplat
TRAIN_ON=train EVAL_UNSEEN_LIMIT=null NUM_STEPS=$NUM_STEPS EVAL_EVERY=$EVAL_EVERY GRAD_ACCUM=$GRAD_ACCUM \
VIEW_SAMPLING=$VIEW_SAMPLING LR=$LR POINTS_BOUNDED=1000000 POINTS_UNBOUNDED=1250000 RESUME=${RESUME:-} REQUIRE_FULL_GPU=1 \
sbatch --job-name=ffgs_032 --gres=gpu:nvidia_h200:$NGPUS --cpus-per-task=64 --mem=800G --time=7-00:00:00 \
    $WORK/jobs/ffgsplat_022.slurm \
    trainer.cuda_memory_fraction=0.9 trainer.save_every=5000 data.train_batch_size=$VIEWS \
    "input.edgs_dir=$EDGS_DIR" input.sigma_from=$SIGMA_FROM "input.point_mask_dir=$POINT_MASK_DIR" \
    trainer.point_grid_size=$POINT_GRID_SIZE head.max_offset=$MAX_OFFSET \
    trainer.opacity_reg=$OPACITY_REG optimizer.warmup_pct=$WARMUP_PCT \
    head.scale_ref=$SCALE_REF "dl3dv.scale_ref_dir=$SCALE_REF_DIR" head.scale_gain=$SCALE_GAIN \
    head.init_opacity=$INIT_OPACITY input.scale_ref_feature=$SCALE_REF_FEATURE \
    trainer.output_dir=results/$NAME wandb.name=$NAME
