#!/bin/bash
# 034f on DL3DV-1K + the 120 benchmark train scenes (1099 train, eval = the same 10 seen / 13 unseen):
# copy of ffgsplat_034_full_submit.sh (= job 2083) with only the data changed: merged symlink roots
# (datasets/dl3dv_merged, dl3dv_mm_merged, experiments/edgs_merged, da3_check_t08-16_merged,
# normals_up_merged) and split data/splits/dl3dv_1k133.json. Original header:
# 034 full: the balanced ConvNeXt model of job 2077 (034s bal384), trained from scratch on the
# 120 train scenes with 031's data setup.
#   model (= 2077): image stream (live DINOv3 ConvNeXt-T stages 1-2 on each point's EDGS reference
#     view, JPEG packages $WORK/datasets/dl3dv_mm) 293 -> 512 -> 512 -> 384; geometry Utonia-tiny
#     hypercolumn 256 + skip 128 = 384; head MLP 768 -> 512. ConvNeXt and Utonia at LR x 0.1,
#     both frozen for the first 1000 steps. PCA normals, camera_ground up, fixed scale 1.0.
#   data (= 031): TRAIN_ON=train (120 scenes), eval 10 eval_seen + 13 eval_unseen, clean points
#     t08-16, grid 0.01, offsets 3 vox, 32 cluster views, opacity reg 0.001, warmup 1 %.
#   update: 4 x full H200 x grad accum 2 = 8 scenes per update (= 031), LR 5.5e-4 (= 031).
#
#   bash jobs/ffgsplat_034k_submit.sh                                        # 60k steps, 4 x H200
#   smoke on a 3g slice: NGPUS=1 GRAD_ACCUM=1 GRES=nvidia_h200_3g.71gb:1 REQUIRE_FULL_GPU=0 CPUS=16 MEM=400G NUM_STEPS=30 EVAL_EVERY=30 ABLATION_EVERY=0 TAG=smoke TIME=4:00:00 bash jobs/ffgsplat_034k_submit.sh
set -euo pipefail
WORK=/projects/hpc/radub
NUM_STEPS=${NUM_STEPS:-60000}
EVAL_EVERY=${EVAL_EVERY:-4000}
ABLATION_EVERY=${ABLATION_EVERY:-20000}
IMG_LR_MULT=${IMG_LR_MULT:-0.1}
IMG_FREEZE=${IMG_FREEZE:-1000}
IMG_CHUNK=${IMG_CHUNK:-32}   # = 2077
NGPUS=${NGPUS:-4}
GRAD_ACCUM=${GRAD_ACCUM:-2}
LR=${LR:-5.5e-4}
CPUS=${CPUS:-64}     # wrapper: CPUS / NGPUS - 4 = 12 loader workers per rank (as 031)
MEM=${MEM:-1000G}    # TBD from the 1K smoke (2083 with 120 scenes: 115 GiB peak)
GRES=${GRES:-nvidia_h200:$NGPUS}

# ---- 031 data settings ----
EDGS_DIR=$WORK/experiments/edgs_merged/{scene}
POINT_MASK_DIR=$WORK/experiments/da3_check_t08-16_merged/{scene}
POINT_GRID_SIZE=0.01
MAX_OFFSET=$(awk "BEGIN {print 3 * $POINT_GRID_SIZE}")
VIEWS=32

# ---- 033s fz1000 base (Utonia-tiny, PCA normals, camera_ground up, fixed scale) ----
EXTRA=(input.backbone_input=utonia input.pos_encoding=none
       head.fusion_norm=true "model.dec_channels=[96,72,144,252]" trainer.stream_ablation_every=$ABLATION_EVERY
       input.normals=pca "dl3dv.normals_dir=$WORK/experiments/normals_up_merged/{scene}"
       backbone.name=utonia_tiny backbone.coord_scale=1.0 backbone.lr_mult=0.1 backbone.freeze_steps=1000
       backbone.pretrained=true backbone.encoder_optim=muon backbone.coord_scale_mode=fixed
       backbone.target_height=3.0 dl3dv.align_up=camera_ground)
# ---- 034 image stream (live ConvNeXt) ----
EXTRA+=("input.features=[rgb]" input.image_source=convnext "input.image_pkg_dir=$WORK/datasets/dl3dv_mm_merged/{scene}"
        input.image_encoder_lr_mult=$IMG_LR_MULT input.image_encoder_freeze_steps=$IMG_FREEZE
        input.image_encoder_chunk=$IMG_CHUNK)
# ---- bal384 widths (= job 2077) ----
EXTRA+=(input.image_stream_dim=512 input.image_stream_layers=3 input.image_stream_out=384
        backbone.out_channels=256 head.skip_dim=128 head.hidden_dim=512)

NAME=034k_cnxt_s12_lr${IMG_LR_MULT}fz${IMG_FREEZE}_uto_tiny_u1_upcg_bal384_dl3dv1k133_acc${GRAD_ACCUM}x${NGPUS}_lr${LR}_${NUM_STEPS}${TAG:+_$TAG}

cd $WORK/ffgsplat
TRAIN_ON=train EVAL_UNSEEN_LIMIT=null NUM_STEPS=$NUM_STEPS EVAL_EVERY=$EVAL_EVERY GRAD_ACCUM=$GRAD_ACCUM \
VIEW_SAMPLING=cluster LR=$LR POINTS_BOUNDED=1000000 POINTS_UNBOUNDED=1250000 RESUME=${RESUME:-} REQUIRE_FULL_GPU=${REQUIRE_FULL_GPU:-1} \
sbatch --job-name=ffgs_034k${TAG:+_$TAG} --gres=gpu:$GRES --cpus-per-task=$CPUS --mem=$MEM \
    --time=${TIME:-7-00:00:00} ${SBATCH_EXTRA:-} \
    $WORK/jobs/ffgsplat_022.slurm \
    trainer.cuda_memory_fraction=0.95 trainer.save_every=${SAVE_EVERY:-5000} data.train_batch_size=$VIEWS \
    "input.edgs_dir=$EDGS_DIR" input.sigma_from=sky "input.point_mask_dir=$POINT_MASK_DIR" \
    trainer.point_grid_size=$POINT_GRID_SIZE head.max_offset=$MAX_OFFSET \
    trainer.opacity_reg=0.001 optimizer.warmup_pct=0.01 \
    "${EXTRA[@]}" \
    dl3dv.root=$WORK/datasets/dl3dv_merged dl3dv.split_file=data/splits/dl3dv_1k133.json \
    dl3dv.cache_dir=${CACHE_DIR:-$WORK/experiments/scene_cache} \
    trainer.output_dir=results/$NAME wandb.name=$NAME
