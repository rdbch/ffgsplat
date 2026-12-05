#!/bin/bash
# 034 small-split screen: 033s fz1000 (Utonia-tiny, PCA normals, camera_ground up, fixed scale,
# encoder LR x0.1 frozen 1000 steps; 10 eval_seen scenes, 20k steps, acc 2, 32 cluster views,
# LR 4e-4, one 3g.71gb slice) with the image stream computed live instead of the stored EDGS
# RoMa/DINO blocks:
#   - input.features=[rgb] (no 104-d EDGS features loaded);
#   - input.image_source=convnext: each point's EDGS reference view (JPEG package,
#     $WORK/datasets/dl3dv_mm) -> DINOv3 ConvNeXt-T stages 1-2 (pretrained, distilled) ->
#     [RGB | LN(stride-4, 96) | LN(stride-8, 192)] at ref_uv + 'no view' flag
#     (reference view = a target of the step -> zeros, no target-pixel leak);
#     ConvNeXt on AdamW at LR x IMG_LR_MULT (0.1), frozen for IMG_FREEZE (1000) steps;
#   - image stream MLP 1 (sky) + 292 -> 128 -> 128, rest as 033.
#   bash jobs/ffgsplat_034_small_submit.sh
#   NUM_STEPS=30 EVAL_EVERY=30 ABLATION_EVERY=0 TAG=smoke bash jobs/ffgsplat_034_small_submit.sh   # smoke test
#   GPUS=1: one full H200 instead of the slice.
#   WIDE=1: image stream 293 -> 1024 x 3, Utonia hypercolumn -> 192, skip 9 -> 128, head MLP 1344 -> 512.
#   BAL=1: balanced wide: image 293 -> 512 -> 512 -> 384, geometry Utonia 256 + skip 128 = 384, head 768 -> 512.
set -euo pipefail
WORK=/projects/hpc/radub
NUM_STEPS=${NUM_STEPS:-20000}
ABLATION_EVERY=${ABLATION_EVERY:-10000}
IMG_LR_MULT=${IMG_LR_MULT:-0.1}
IMG_FREEZE=${IMG_FREEZE:-1000}
IMG_CHUNK=${IMG_CHUNK:-16}

# ---- 031 settings ----
EDGS_DIR=$WORK/experiments/edgs_feat_dl3dv_sky_cplx_v2_trim/{scene}
POINT_MASK_DIR=$WORK/experiments/edgs_da3_check_t08-16/{scene}
POINT_GRID_SIZE=0.01
MAX_OFFSET=$(awk "BEGIN {print 3 * $POINT_GRID_SIZE}")
VIEWS=32
GPUS=${GPUS:-0}
GRAD_ACCUM=${GRAD_ACCUM:-2}
LR=${LR:-4e-4}
if [ "$GPUS" -gt 0 ]; then
    GRES=nvidia_h200:$GPUS; CPUS=$((12 * GPUS)); MEM=$((128 * GPUS))G; NGPU_TAG=$GPUS; FULL=1
else
    GRES=nvidia_h200_3g.71gb:1; CPUS=12; MEM=128G; NGPU_TAG=1; FULL=0
fi
EVAL_EVERY=${EVAL_EVERY:-2000}

# ---- 033s fz1000 (u1, utonia_tiny, fixed scale 1.0, camera_ground) ----
EXTRA=(input.backbone_input=utonia input.pos_encoding=none input.image_stream_dim=128 input.image_stream_layers=2
       head.fusion_norm=true "model.dec_channels=[96,72,144,252]" trainer.stream_ablation_every=$ABLATION_EVERY
       input.normals=pca "dl3dv.normals_dir=$WORK/experiments/normals_033_up/{scene}"
       backbone.name=utonia_tiny backbone.coord_scale=1.0 backbone.lr_mult=0.1 backbone.freeze_steps=1000
       backbone.pretrained=true backbone.out_channels=96 backbone.encoder_optim=muon backbone.coord_scale_mode=fixed
       backbone.target_height=3.0 dl3dv.align_up=camera_ground)
# ---- 034 ----
EXTRA+=("input.features=[rgb]" input.image_source=convnext "input.image_pkg_dir=$WORK/datasets/dl3dv_mm/{scene}"
        input.image_encoder_lr_mult=$IMG_LR_MULT input.image_encoder_freeze_steps=$IMG_FREEZE
        input.image_encoder_chunk=$IMG_CHUNK)

if [ "${WIDE:-0}" = 1 ]; then
    EXTRA+=(input.image_stream_dim=1024 input.image_stream_layers=3 backbone.out_channels=192 head.skip_dim=128 head.hidden_dim=512)
    TAG=wide${TAG:+_$TAG}
fi

if [ "${BAL:-0}" = 1 ]; then
    EXTRA+=(input.image_stream_dim=512 input.image_stream_layers=3 input.image_stream_out=384
            backbone.out_channels=256 head.skip_dim=128 head.hidden_dim=512)
    TAG=bal384${TAG:+_$TAG}
fi

NAME=034s_cnxt_s12_lr${IMG_LR_MULT}fz${IMG_FREEZE}_uto_tiny_u1_upcg_dl3dv10seen_acc${GRAD_ACCUM}x${NGPU_TAG}_lr${LR}_${NUM_STEPS}${TAG:+_$TAG}

cd $WORK/ffgsplat
TRAIN_ON=eval_seen EVAL_UNSEEN_LIMIT=null NUM_STEPS=$NUM_STEPS EVAL_EVERY=$EVAL_EVERY GRAD_ACCUM=$GRAD_ACCUM \
VIEW_SAMPLING=cluster LR=$LR POINTS_BOUNDED=1000000 POINTS_UNBOUNDED=1250000 RESUME=${RESUME:-} REQUIRE_FULL_GPU=$FULL \
sbatch --job-name=ffgs_034s${TAG:+_$TAG} --gres=gpu:$GRES --cpus-per-task=$CPUS --mem=$MEM --time=${TIME:-3-00:00:00} \
    ${SBATCH_EXTRA:-} \
    $WORK/jobs/ffgsplat_022.slurm \
    trainer.cuda_memory_fraction=0.95 trainer.save_every=${SAVE_EVERY:-5000} data.train_batch_size=$VIEWS \
    "input.edgs_dir=$EDGS_DIR" input.sigma_from=sky "input.point_mask_dir=$POINT_MASK_DIR" \
    trainer.point_grid_size=$POINT_GRID_SIZE head.max_offset=$MAX_OFFSET \
    trainer.opacity_reg=0.001 optimizer.warmup_pct=0.01 \
    "${EXTRA[@]}" \
    trainer.output_dir=results/$NAME wandb.name=$NAME
