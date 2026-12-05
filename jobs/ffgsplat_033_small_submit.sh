#!/bin/bash
# 033 small-split screens on one 3g.71gb slice each (same scale as the 032 screens: train on the
# split's 10 eval_seen scenes, eval on them + the 13 unseen, 20k steps, grad accum 2 x 32 cluster
# views, LR 4e-4). Base = run A of 032 (031's recipe) plus 033's two-stream model:
#   - input.backbone_input=utonia: LitePT gets only [xyz | rgb | normal] (9 ch, Utonia's stem
#     input; xyz = coords centred in x / y, floor at z = 0), no PE, no image features;
#   - the RoMa blocks + sky flag go through their own MLP (105 -> 128 -> 128) = image stream;
#   - point stream = LitePT's last decoder stage widened 72 -> 96 + the 64-ch input skip = 160;
#   - both LayerNorm-ed, concatenated (288) -> head MLP 128 -> GS head / offsets;
#   - eval with each stream zeroed every 10k steps (trainer.stream_ablation_every).
# BACKBONE=litept (default) | utonia | utonia_small | utonia_tiny: the point stream's backbone. Utonia =
#   the pretrained encoder (models/utonia_backbone.py; voxel-mean input at 0.01 x COORD_SCALE, hypercolumn
#   decoder -> 96, + the 64-ch skip = 160), encoder at LR x LR_MULT (default 0.1), frozen for the first
#   FREEZE_STEPS (default 1000); ENC_OPTIM=muon (default: hidden Linears on Muon, stem / norms / convs on
#   AdamW) | adamw (whole encoder on AdamW); PRETRAINED=false = same architecture from scratch.
#
# Utonia's input recipe for image-lifted point clouds (its video demo), on by default with Utonia:
#   ALIGN_UP=camera_ground (dl3dv.align_up: scene rotated so camera up / ground plane = +z; none = old
#   PCA frame), COORD_SCALE_MODE=height (each scene scaled so its height is 3 Utonia units; fixed = x
#   COORD_SCALE only; spacing = density-matched, PPV points per Utonia voxel, default 1.5). u1 then uses the normals of that frame (jobs/normals_033_up.slurm).
#
#   VARIANT=u0 bash jobs/ffgsplat_033_small_submit.sh   # normals = zeros
#   VARIANT=u1 bash jobs/ffgsplat_033_small_submit.sh   # PCA normals (jobs/normals_033_up.slurm first;
#                                                        # normals_033.slurm with ALIGN_UP=none)
# GPUS=N (default 0 = one 3g.71gb slice): N full H200s instead (DDP, REQUIRE_FULL_GPU=1), 8 CPUs and
#   64G per GPU (1 GPU run = ~37 GB RSS with 8 loader workers; DDP: 4 workers per rank, the loaders
#   need ~2 cores per rank at ~1 s / step); GRAD_ACCUM is then per GPU (scenes per update = GPUS x
#   GRAD_ACCUM). LR / GRAD_ACCUM / TIME override the defaults below.
#   (extra sbatch flags, e.g. a dependency, via SBATCH_EXTRA="--dependency=afterok:<job>";
#    NUM_STEPS=50 EVAL_EVERY=50 ABLATION_EVERY=50 for a smoke test)
set -euo pipefail
WORK=/projects/hpc/radub
NUM_STEPS=${NUM_STEPS:-20000}
VARIANT=${VARIANT:?VARIANT=u0 or u1}
ABLATION_EVERY=${ABLATION_EVERY:-10000}
BACKBONE=${BACKBONE:-litept}
COORD_SCALE=${COORD_SCALE:-1.0}
LR_MULT=${LR_MULT:-0.1}
FREEZE_STEPS=${FREEZE_STEPS:-1000}
PRETRAINED=${PRETRAINED:-true}
ENC_OPTIM=${ENC_OPTIM:-muon}
if [ "$BACKBONE" != litept ]; then ALIGN_DEFAULT=camera_ground; SCALE_MODE_DEFAULT=height; else ALIGN_DEFAULT=none; SCALE_MODE_DEFAULT=fixed; fi
ALIGN_UP=${ALIGN_UP:-$ALIGN_DEFAULT}
COORD_SCALE_MODE=${COORD_SCALE_MODE:-$SCALE_MODE_DEFAULT}

# ---- 031 settings (jobs/ffgsplat_031_submit.sh changes 1-9) ----
EDGS_DIR=$WORK/experiments/edgs_feat_dl3dv_sky_cplx_v2_trim/{scene}
SIGMA_FROM=sky
POINT_MASK_DIR=$WORK/experiments/edgs_da3_check_t08-16/{scene}
POINT_GRID_SIZE=0.01
MAX_OFFSET_VOXELS=3
VIEW_SAMPLING=cluster
VIEWS=32
GPUS=${GPUS:-0}
GRAD_ACCUM=${GRAD_ACCUM:-2}
LR=${LR:-4e-4}
if [ "$GPUS" -gt 0 ]; then
    GRES=nvidia_h200:$GPUS; CPUS=$((8 * GPUS)); MEM=$((64 * GPUS))G; NGPU_TAG=$GPUS; FULL=1
else
    GRES=nvidia_h200_3g.71gb:1; CPUS=12; MEM=128G; NGPU_TAG=1; FULL=0
fi
OPACITY_REG=0.001
WARMUP_PCT=0.01
EVAL_EVERY=${EVAL_EVERY:-2000}
MAX_OFFSET=$(awk "BEGIN {print $MAX_OFFSET_VOXELS * $POINT_GRID_SIZE}")

# ---- 033 changes ----
EXTRA=(input.backbone_input=utonia input.pos_encoding=none input.image_stream_dim=128 input.image_stream_layers=2
       head.fusion_norm=true "model.dec_channels=[96,72,144,252]" trainer.stream_ablation_every=$ABLATION_EVERY)
case $VARIANT in
    u0) VTAG=u0_nzero; EXTRA+=(input.normals=zeros) ;;
    u1) VTAG=u1_npca
        if [ "$ALIGN_UP" = none ]; then NDIR=normals_033; elif [ "$ALIGN_UP" = camera_ground ]; then NDIR=normals_033_up
        else echo "no normals for ALIGN_UP=$ALIGN_UP"; exit 1; fi
        EXTRA+=(input.normals=pca "dl3dv.normals_dir=$WORK/experiments/$NDIR/{scene}") ;;
    *) echo "unknown VARIANT $VARIANT"; exit 1 ;;
esac
BTAG=lpt
if [ "$BACKBONE" != litept ]; then
    EXTRA+=(backbone.name=$BACKBONE backbone.coord_scale=$COORD_SCALE backbone.lr_mult=$LR_MULT
            backbone.freeze_steps=$FREEZE_STEPS backbone.pretrained=$PRETRAINED backbone.out_channels=96
            backbone.encoder_optim=$ENC_OPTIM backbone.coord_scale_mode=$COORD_SCALE_MODE backbone.target_height=3.0
            backbone.target_points_per_voxel=${PPV:-1.5})
    STAG=s${COORD_SCALE}; [ "$COORD_SCALE_MODE" = height ] && STAG=h3
    [ "$COORD_SCALE_MODE" = spacing ] && STAG=ppv${PPV:-1.5}
    BTAG=${BACKBONE/utonia/uto}${STAG}lr${LR_MULT}fz${FREEZE_STEPS}_${ENC_OPTIM}
    [ "$PRETRAINED" = true ] || BTAG=${BTAG}_scratch
fi
EXTRA+=(dl3dv.align_up=$ALIGN_UP)
[ "$ALIGN_UP" = none ] || BTAG=${BTAG}_up${ALIGN_UP/camera_ground/cg}

NAME=033s_${VTAG}_${BTAG}_img128pt160_clean-t08-16_grid${POINT_GRID_SIZE}_off${MAX_OFFSET_VOXELS}vox_${VIEW_SAMPLING}${VIEWS}_dl3dv10seen_acc${GRAD_ACCUM}x${NGPU_TAG}_lr${LR}_${NUM_STEPS}

cd $WORK/ffgsplat
TRAIN_ON=eval_seen EVAL_UNSEEN_LIMIT=null NUM_STEPS=$NUM_STEPS EVAL_EVERY=$EVAL_EVERY GRAD_ACCUM=$GRAD_ACCUM \
VIEW_SAMPLING=$VIEW_SAMPLING LR=$LR POINTS_BOUNDED=1000000 POINTS_UNBOUNDED=1250000 RESUME=${RESUME:-} REQUIRE_FULL_GPU=$FULL \
sbatch --job-name=ffgs_033s_$VARIANT --gres=gpu:$GRES --cpus-per-task=$CPUS --mem=$MEM --time=${TIME:-3-00:00:00} \
    ${SBATCH_EXTRA:-} \
    $WORK/jobs/ffgsplat_022.slurm \
    trainer.cuda_memory_fraction=0.95 trainer.save_every=${SAVE_EVERY:-5000} data.train_batch_size=$VIEWS \
    "input.edgs_dir=$EDGS_DIR" input.sigma_from=$SIGMA_FROM "input.point_mask_dir=$POINT_MASK_DIR" \
    trainer.point_grid_size=$POINT_GRID_SIZE head.max_offset=$MAX_OFFSET \
    trainer.opacity_reg=$OPACITY_REG optimizer.warmup_pct=$WARMUP_PCT \
    "${EXTRA[@]}" \
    trainer.output_dir=results/$NAME wandb.name=$NAME
