#!/bin/bash
# 036 balanced: the "per-parameter-type" line. Base = 034f (job 2083): bal384 model (live DINOv3
# ConvNeXt-T stages 1-2 image stream 293 -> 512 -> 512 -> 384; Utonia-tiny hypercolumn 256 + skip 128;
# head MLP 768 -> 512; both encoders at LR x 0.1, frozen 1000 steps; PCA normals, camera_ground up),
# 031's data (120 train scenes, clean points t08-16, grid 0.01, 32 cluster views, 1M / 1.25M points),
# 4 x full H200 x grad accum 2 = 8 scenes per update, LR 5.5e-4, opacity reg 0.001, warmup 1 %, 60k
# steps, eval every 4000 on the 10 eval_seen + 13 eval_unseen. This file is the living config of the
# line: every new change goes into the CHANGES block below (one entry each, with its reason), the run
# name gets a tag, and the research log gets an entry. Keep the 034f settings outside the block untouched.
#
# BEFORE the first run: sbatch jobs/prep_036_nosky.slurm   (normals + kNN scales without the sky rows)
#
#   bash jobs/ffgsplat_036_bal_submit.sh                                   # 120 scenes, 60k steps
#   SMALL=1 bash jobs/ffgsplat_036_bal_submit.sh                           # 10-scene screen (see below)
#   SMALL=1 SLICE=1 bash jobs/ffgsplat_036_bal_submit.sh                   # the same on one 3g.71gb slice
#   FULL1K=1 bash jobs/ffgsplat_036_bal_submit.sh                          # DL3DV-1K + benchmark: 1099 train scenes
#   NUM_STEPS=30 EVAL_EVERY=30 ABLATION_EVERY=0 TAG=smoke TIME=2:00:00 bash jobs/ffgsplat_036_bal_submit.sh
set -euo pipefail
WORK=/projects/hpc/radub
# SMALL=1: the 10-scene screen with job 2077's recipe (034s bal384, the model 034f was scaled up from):
# train on the 10 eval_seen scenes, eval on them + the 13 unseen, 20k steps, eval every 2000, 2 full
# H200 x 1 scene = 2 scenes per update, LR 4e-4 (2077: 16 h, 41 GB / GPU). Compare with 2077
# (logs/ffgs_034s_bal384_2077.out). SLICE=1: one 3g.71gb slice x grad accum 2 instead (same update,
# roughly 3x slower). Only the 23 eval scenes need the prep job: SMALL=1 sbatch jobs/prep_036_nosky.slurm
SMALL=${SMALL:-0}
SLICE=${SLICE:-0}
# FULL1K=1: 034k's data (jobs/ffgsplat_034k_submit.sh): the 120 benchmark train scenes + the 979 DL3DV-1K
# scenes = 1099 train scenes, eval on the same 10 eval_seen + 13 eval_unseen; merged symlink roots,
# split data/splits/dl3dv_1k133.json, scene cache (built at the first start for this config's key,
# ~90 GB, then read back in seconds). 034f's update otherwise (4 x H200 x accum 2, LR 5.5e-4, 60k).
# Prep for all 1112 scenes first: FULL1K=1 sbatch jobs/prep_036_nosky.slurm
FULL1K=${FULL1K:-0}
# BENCH120=1 (run 037): the 120 benchmark train scenes (dl3dv_133.json, eval on the same 10 + 13) read
# through FULL1K's merged roots and its scene cache (same points, cache key ada5d707379f: loads in
# seconds). SLICE=1: one 3g.71gb slice x grad accum 2 = 2 scenes per update, LR 4e-4 (2272's slice
# recipe). The other 120-scene runs (019-034f) used 60k steps at 8 scenes per update.
BENCH120=${BENCH120:-0}
TRAIN_ON_036=train; SCENES_TAG=dl3dv120; JOB_TAG=036bal; GRES=nvidia_h200; FULL=1
if [ "$BENCH120" = 1 ]; then
    if [ "$SMALL" = 1 ] || [ "$FULL1K" = 1 ]; then echo "BENCH120=1 excludes SMALL=1 / FULL1K=1"; exit 1; fi
    JOB_TAG=037
    if [ "$SLICE" = 1 ]; then
        GRES=nvidia_h200_3g.71gb; FULL=0
        : ${NGPUS:=1} ${GRAD_ACCUM:=2} ${LR:=4e-4} ${CPUS:=12} ${MEM:=128G}
        # NGPUS=2 GRAD_ACCUM=1: the same 2 scenes per update on two slices (gloo: NCCL cannot span MIG slices)
        if [ "$NGPUS" -gt 1 ]; then SLICE_ARGS=(trainer.dist_backend=gloo); fi
    fi
fi
if [ "$FULL1K" = 1 ]; then
    if [ "$SMALL" = 1 ]; then echo "FULL1K=1 and SMALL=1 exclude each other"; exit 1; fi
    # SPLIT_NAME=dl3dv_2k133: more DL3DV batches merged in (jobs/dl3dv_merge.py); default dl3dv_1k133.
    SPLIT_NAME=${SPLIT_NAME:-dl3dv_1k133}; SCENES_TAG=${SPLIT_NAME//_/}; JOB_TAG=036k
    if [ "$SLICE" = 1 ]; then   # smoke on 3g.71gb slices: FULL1K=1 SLICE=1 (2 slices; gloo, NCCL cannot span MIG slices)
        GRES=nvidia_h200_3g.71gb; FULL=0; SLICE_ARGS=(trainer.dist_backend=gloo)
        : ${NGPUS:=2} ${GRAD_ACCUM:=2} ${CPUS:=32} ${MEM:=256G}
    fi
    : ${MEM:=512G}     # 034k smoke (job 2239, cache): 25 GiB on one rank; points shared through the page cache
fi
if [ "$SMALL" = 1 ]; then
    TRAIN_ON_036=eval_seen; SCENES_TAG=dl3dv10seen; JOB_TAG=036s
    : ${NUM_STEPS:=20000} ${EVAL_EVERY:=2000} ${ABLATION_EVERY:=10000} ${LR:=4e-4} ${TIME:=3-00:00:00}
    if [ "$SLICE" = 1 ]; then
        GRES=nvidia_h200_3g.71gb; FULL=0
        : ${NGPUS:=1} ${GRAD_ACCUM:=2} ${CPUS:=12} ${MEM:=128G}
    else
        : ${NGPUS:=2} ${GRAD_ACCUM:=1} ${CPUS:=24} ${MEM:=256G}
    fi
elif [ "$SLICE" = 1 ] && [ "$FULL1K" != 1 ] && [ "$BENCH120" != 1 ]; then
    echo "SLICE=1 needs SMALL=1, FULL1K=1 or BENCH120=1"; exit 1
fi
NUM_STEPS=${NUM_STEPS:-60000}
EVAL_EVERY=${EVAL_EVERY:-4000}
ABLATION_EVERY=${ABLATION_EVERY:-20000}
IMG_LR_MULT=${IMG_LR_MULT:-0.1}
IMG_FREEZE=${IMG_FREEZE:-1000}
IMG_CHUNK=${IMG_CHUNK:-32}
NGPUS=${NGPUS:-4}
GRAD_ACCUM=${GRAD_ACCUM:-2}
LR=${LR:-5.5e-4}
CPUS=${CPUS:-64}
MEM=${MEM:-256G}

# ---- 031 data settings (= 034f) ----
EDGS_DIR=$WORK/experiments/edgs_feat_dl3dv_sky_cplx_v2_trim/{scene}
POINT_MASK_DIR=$WORK/experiments/edgs_da3_check_t08-16/{scene}
IMAGE_PKG_DIR=$WORK/datasets/dl3dv_mm/{scene}
DATA_ARGS=()
if [ "$FULL1K" = 1 ]; then
    EDGS_DIR=$WORK/experiments/edgs_merged/{scene}
    POINT_MASK_DIR=$WORK/experiments/da3_check_t08-16_merged/{scene}
    IMAGE_PKG_DIR=$WORK/datasets/dl3dv_mm_merged/{scene}
    DATA_ARGS=(dl3dv.root=$WORK/datasets/dl3dv_merged dl3dv.split_file=data/splits/$SPLIT_NAME.json
               dl3dv.cache_dir=${CACHE_DIR:-$WORK/experiments/scene_cache})
fi
if [ "$BENCH120" = 1 ]; then   # FULL1K's roots + cache, the benchmark split
    EDGS_DIR=$WORK/experiments/edgs_merged/{scene}
    POINT_MASK_DIR=$WORK/experiments/da3_check_t08-16_merged/{scene}
    IMAGE_PKG_DIR=$WORK/datasets/dl3dv_mm_merged/{scene}
    DATA_ARGS=(dl3dv.root=$WORK/datasets/dl3dv_merged dl3dv.split_file=data/splits/dl3dv_133.json
               dl3dv.cache_dir=${CACHE_DIR:-$WORK/experiments/scene_cache})
fi
POINT_GRID_SIZE=0.01
MAX_OFFSET=$(awk "BEGIN {print 3 * $POINT_GRID_SIZE}")
VIEWS=${VIEWS:-32}   # target views per scene per micro-batch (smoke tests on small slices: fewer)

# ============================== CHANGES vs 034f ==============================
# Why (research log 2026-11-27): 034f's unseen PSNR is best at its first checkpoint (19.4 -> 19.2 at
# 40k) while seen gains 1.5 dB; optimising the Gaussians directly lifts unseen to 25.5 dB, so the
# network, not the points, is the limit. All 56 GS outputs came from one Linear at one LR.
# 1. Split head: one output Linear per parameter type (scales, quats, opacities, sh0, shN) + the
#    offset head, same init, each its own optimizer group.
HEAD_SPLIT=true
# 2. LR multiplier per group, 3DGS-like ratios tempered for a network head (3DGS vs sh0: scales x2,
#    quats x0.4, opacity x20, shN x0.05). shN at 0.25 (not 0.05) and opacity at 3 (not 20) by decision;
#    offsets x2 so the points can use the wider bound of 5.
HEAD_LR_SCALES=${HEAD_LR_SCALES:-2}
HEAD_LR_QUATS=${HEAD_LR_QUATS:-0.5}
HEAD_LR_OPACITIES=${HEAD_LR_OPACITIES:-3}
HEAD_LR_SH0=${HEAD_LR_SH0:-1}
HEAD_LR_SHN=${HEAD_LR_SHN:-0.25}
HEAD_LR_OFFSETS=${HEAD_LR_OFFSETS:-2}
# 3. shN's gradient into the shared features is scaled down to sh0's norm whenever it is larger:
#    the 45 view-dependent channels never drive the shared features harder than base colour.
SHN_TRUNK_CAP=true
# 4. Grad clip 1.0 per optimizer group instead of globally (a spike in one group no longer shrinks
#    every group's step; 034f's global norm is ~0.4, so the clip only acts on spikes).
GRAD_CLIP_PER_GROUP=true
# 5. Offset bound: 3 voxels everywhere -> max(3 voxels, 8 % of the distance to the point's reference
#    camera). Lets the model correct the geometry: triangulation error grows with depth, and the same
#    weight update now moves far points further (the network's version of 3DGS's scene-scaled
#    position LR). 8 % = the DA3 filter's inner tolerance. 034f used 0.4 voxel of its 3 on average.
OFFSET_BOUND_FRAC=${OFFSET_BOUND_FRAC:-0.08}
# 6. Initial opacity 0.1 -> 0.25 (032: no effect on LitePT, opacity settles at ~0.12; kept by decision).
INIT_OPACITY_036=${INIT_OPACITY_036:-0.25}
# 7. kNN scale reference + the spacing as an input (032's options; 032: -0.14 dB unseen on LitePT,
#    kept by decision). With Utonia the spacing input goes to the image stream.
SCALE_REF=knn
SCALE_REF_FEATURE=true
SCALE_REF_DIR=$WORK/experiments/knn_scale_ref_036_nosky/{scene}
# 8. Weight decay 0.005 on the weights of head_mlp / image_mlp, the two layers that moved most between
#    10k and 40k in 034f (55 % / 52 % of their norm; weight decay was 1e-9). ~8 % shrink over the run.
FUSION_WD=${FUSION_WD:-0.005}
# 9. No sky box: the sky sphere's points are not loaded (input.sky=false), so no sky flag channel
#    and no sky Gaussians. Normals and kNN scales are remade for the points without the sky rows
#    (the loader checks them against the points): jobs/prep_036_nosky.slurm. Eval renders over black,
#    so sky pixels now count as error: PSNR on unbounded scenes is NOT comparable with 034f's.
SKY=false
NORMALS_DIR=$WORK/experiments/normals_036_nosky/{scene}
# 10. Utonia's token grid 0.01 -> 0.04 at unchanged coordinate scale (stages 0.04 ... 0.64). Medians
#     over the 133 scenes: 142k voxels at stage 1 (601k at 0.01; ~7 points per voxel), stage 4 (the
#     6-block stage) 3.4 attention patches instead of 52, stage 5 under one patch = global attention
#     (15 patches at 0.01: the deepest stage never saw the whole scene). trainer.point_grid_size stays
#     0.01 (offset floor, spacing input, normals / kNN files). UTONIA_GRID=0.01 for the comparison run.
UTONIA_GRID=${UTONIA_GRID:-0.04}
# 11. VGG-19 perceptual loss as ReSplat trains with (models/perceptual_loss.py; ReSplat: L1 1.0 +
#     perceptual 0.5, no SSIM). Added on top of our 0.8 L1 + 0.2 SSIM. OFF (0) until tried:
#     PERC_LAMBDA=0.5 turns it on, PERC_HALF=true computes it at half resolution. Untested.
PERC_LAMBDA=${PERC_LAMBDA:-0}
PERC_HALF=${PERC_HALF:-false}
PERC_BF16=${PERC_BF16:-false}   # PERC_BF16=true: the VGG in bf16 (the loss itself in fp32)
# (next changes go here)
# =============================================================================

# Pretrained encoders' LR multipliers (x LR after unfreezing): UTO_LR_MULT (Utonia, default 0.1) and
# IMG_LR_MULT (ConvNeXt, default 0.1); a non-default pair adds _elr<uto>-<img> to the run name.
UTO_LR_MULT=${UTO_LR_MULT:-0.1}
# Point backbone size: UTONIA=tiny (default) | small | base (checkpoints utonia_tiny / utonia_small / utonia).
UTONIA=${UTONIA:-tiny}
case $UTONIA in tiny|small) UTONIA_NAME=utonia_$UTONIA ;; base) UTONIA_NAME=utonia ;; *) echo "UTONIA must be tiny, small or base"; exit 1 ;; esac
# ---- 033s fz1000 base (Utonia-tiny, PCA normals, camera_ground up, fixed scale) ----
EXTRA=(input.backbone_input=utonia input.pos_encoding=none
       head.fusion_norm=true "model.dec_channels=[96,72,144,252]" trainer.stream_ablation_every=$ABLATION_EVERY
       input.normals=pca "dl3dv.normals_dir=$NORMALS_DIR"
       backbone.name=$UTONIA_NAME backbone.coord_scale=1.0 backbone.lr_mult=$UTO_LR_MULT backbone.freeze_steps=${UTO_FREEZE:-1000}
       backbone.pretrained=true backbone.encoder_optim=muon backbone.coord_scale_mode=fixed
       backbone.target_height=3.0 dl3dv.align_up=camera_ground)
# ---- 034 image stream (live ConvNeXt) ----
EXTRA+=("input.features=[rgb]" input.image_source=convnext "input.image_pkg_dir=$IMAGE_PKG_DIR"
        input.image_encoder_lr_mult=$IMG_LR_MULT input.image_encoder_freeze_steps=$IMG_FREEZE
        trainer.render_views_per_call=${RENDER_PER_CALL:-1} input.image_encoder_every=${IMG_EVERY:-1}
        input.image_encoder_chunk=$IMG_CHUNK)
# ---- bal384 widths (= job 2077) ----
EXTRA+=(input.image_stream_dim=512 input.image_stream_layers=3 input.image_stream_out=384
        backbone.out_channels=256 head.skip_dim=128 head.hidden_dim=512)
# ---- the CHANGES block as options ----
EXTRA+=(head.split=$HEAD_SPLIT head.shn_trunk_cap=$SHN_TRUNK_CAP optimizer.grad_clip_per_group=$GRAD_CLIP_PER_GROUP
        optimizer.head_lr_mult.scales=$HEAD_LR_SCALES optimizer.head_lr_mult.quats=$HEAD_LR_QUATS
        optimizer.head_lr_mult.opacities=$HEAD_LR_OPACITIES optimizer.head_lr_mult.sh0=$HEAD_LR_SH0
        optimizer.head_lr_mult.shN=$HEAD_LR_SHN optimizer.head_lr_mult.offsets=$HEAD_LR_OFFSETS
        head.offset_bound_frac=$OFFSET_BOUND_FRAC head.init_opacity=$INIT_OPACITY_036
        head.scale_ref=$SCALE_REF "dl3dv.scale_ref_dir=$SCALE_REF_DIR" input.scale_ref_feature=$SCALE_REF_FEATURE
        optimizer.fusion_weight_decay=$FUSION_WD backbone.grid_size=$UTONIA_GRID)

TAG_036="lr-s${HEAD_LR_SCALES}q${HEAD_LR_QUATS}o${HEAD_LR_OPACITIES}shN${HEAD_LR_SHN}off${HEAD_LR_OFFSETS}_shNcap_offb${OFFSET_BOUND_FRAC}_opa${INIT_OPACITY_036}_knn_fwd${FUSION_WD}_nosky_ug${UTONIA_GRID}"
if [ "$UTO_LR_MULT" != 0.1 ] || [ "$IMG_LR_MULT" != 0.1 ]; then TAG_036="${TAG_036}_elr${UTO_LR_MULT}-${IMG_LR_MULT}"; fi
# 12 (037) image-level augmentation, off unless AUG_IMG is set: AUG_IMG=A (global photometric on
#     the point RGB, reference views and targets alike + per-view exposure jitter) or AUG_IMG=B
#     (A + reference-view blur / noise / small cutout (0.5-3 % of the view per box) / JPEG);
#     data/image_augment.py PRESETS. No rotation / roll / zoom (user, 2026-11-29).
# 13 (038) full-resolution level of the image stream, off unless FULLRES=1: a small stride-1 conv
#     stem on the reference view (FULLRES_DEPTH conv3x3, FULLRES_CH channels; no decoder, no
#     upsampling), sampled at the point's exact pixel, per-point LayerNorm with gain 0 at init
#     (FULLRES_NORM=false: raw, last conv zero-init), concatenated after stages 1-2
#     (+FULLRES_CH channels per point). Checks / cost: scripts/038_test_fullres.py.
FULLRES=${FULLRES:-0}
if [ "$FULLRES" = 1 ]; then
    EXTRA+=(input.image_encoder_fullres=true input.image_encoder_fullres_ch=${FULLRES_CH:-32}
            input.image_encoder_fullres_depth=${FULLRES_DEPTH:-2} input.image_encoder_fullres_norm=${FULLRES_NORM:-true})
    TAG_036="${TAG_036}_fullres${FULLRES_CH:-32}"
    [ "${FULLRES_DEPTH:-2}" != 2 ] && TAG_036="${TAG_036}d${FULLRES_DEPTH}"
    [ "${FULLRES_NORM:-true}" = false ] && TAG_036="${TAG_036}raw"
fi
AUG_IMG=${AUG_IMG:-}
if [ -n "$AUG_IMG" ]; then
    EXTRA+=(augment_image.enabled=true augment_image.preset=$AUG_IMG)
    TAG_036="${TAG_036}_aug${AUG_IMG}"
fi
# 14 (039) Muon on every weight it can take, off unless MUON_EXTEND=1: + the Utonia hypercolumn
#     projections, the image MLP's first layer, Utonia's sparse-conv kernels (CPE, flattened), ConvNeXt's
#     pointwise Linears + stage-2 downsampling conv, the full-resolution stem's hidden conv (optimizer.
#     muon_extend; input layers, GS head outputs, depthwise convs, norms / biases stay on AdamW; the
#     pretrained parts keep lr x 0.1). Checks: scripts/039_test_muon_extend.py.
if [ "${MUON_EXTEND:-0}" = 1 ]; then
    EXTRA+=(optimizer.muon_extend=true)
    TAG_036="${TAG_036}_muonX"
fi
# (038) debug monitors on log steps (trainer.log_debug_grads): fullres/* = stem gradient / gain / image-MLP
# column norms per input level; lossgrad/* = l1 / ssim / perceptual gradients on the render. Every
# LOG_DEBUG_EVERY steps (50; a multiple of 5, the log interval). LOG_DEBUG=false: off.
EXTRA+=(trainer.log_debug_grads=${LOG_DEBUG:-true} trainer.log_debug_every=${LOG_DEBUG_EVERY:-50})
if [ "$PERC_LAMBDA" != 0 ]; then
    EXTRA+=(trainer.perceptual_lambda=$PERC_LAMBDA trainer.perceptual_half_res=$PERC_HALF
            trainer.perceptual_bf16=$PERC_BF16)
    TAG_036="${TAG_036}_perc${PERC_LAMBDA}"
    [ "$PERC_HALF" = true ] && TAG_036="${TAG_036}h"
    [ "$PERC_BF16" = true ] && TAG_036="${TAG_036}bf16"
fi
# JOB_TAG_OVERRIDE=037: run-name / job-name prefix instead of the mode's default (036bal / 036k / 036s / 037).
JOB_TAG=${JOB_TAG_OVERRIDE:-$JOB_TAG}
NAME=${JOB_TAG}_${TAG_036}_cnxt_uto_${UTONIA}_bal384_${SCENES_TAG}_acc${GRAD_ACCUM}x${NGPUS}_lr${LR}_${NUM_STEPS}${TAG:+_$TAG}

GRES=${GRES_OVERRIDE:-$GRES}   # e.g. GRES_OVERRIDE=nvidia_h200_2g.35gb for a smoke test when the 3g slices are busy
cd $WORK/ffgsplat
echo "$NAME"
echo "gres $GRES:$NGPUS, accum $GRAD_ACCUM, LR $LR, $NUM_STEPS steps, eval every $EVAL_EVERY, train on $TRAIN_ON_036, mem $MEM"
echo "points $EDGS_DIR; data args: ${DATA_ARGS[*]:-(benchmark root, dl3dv_133.json)}"
if [ "${DRY:-0}" = 1 ]; then echo "(DRY=1: not submitted)"; exit 0; fi
SKY=$SKY TRAIN_ON=$TRAIN_ON_036 EVAL_UNSEEN_LIMIT=null NUM_STEPS=$NUM_STEPS EVAL_EVERY=$EVAL_EVERY GRAD_ACCUM=$GRAD_ACCUM \
VIEW_SAMPLING=cluster LR=$LR POINTS_BOUNDED=1000000 POINTS_UNBOUNDED=1250000 RESUME=${RESUME:-} REQUIRE_FULL_GPU=$FULL \
sbatch --job-name=ffgs_${JOB_TAG}${TAG:+_$TAG} --gres=gpu:$GRES:$NGPUS --cpus-per-task=$CPUS --mem=$MEM \
    --time=${TIME:-7-00:00:00} ${SBATCH_EXTRA:-} \
    $WORK/jobs/ffgsplat_022.slurm \
    trainer.cuda_memory_fraction=0.95 trainer.save_every=${SAVE_EVERY:-5000} data.train_batch_size=$VIEWS \
    "input.edgs_dir=$EDGS_DIR" input.sigma_from=sky "input.point_mask_dir=$POINT_MASK_DIR" \
    trainer.point_grid_size=$POINT_GRID_SIZE head.max_offset=$MAX_OFFSET \
    trainer.opacity_reg=0.001 optimizer.warmup_pct=0.01 \
    "${EXTRA[@]}" ${DATA_ARGS[@]+"${DATA_ARGS[@]}"} ${SLICE_ARGS[@]+"${SLICE_ARGS[@]}"} \
    trainer.output_dir=results/$NAME wandb.name=$NAME "$@"
