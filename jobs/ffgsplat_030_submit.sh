#!/bin/bash
# 030: 028 + head.sky_sh0_only=true. The sky points keep only their view-independent colour
# (sh0): their shN is zeroed after the head, in training and eval, so it is neither rendered
# nor given a gradient. Scene points are unchanged. Everything else as 028 (wide model, bf16,
# 1016's input, 120 train scenes, 1M / 1.25M points + all sky per forward, 2 x full H200 x
# grad accum 4 x 8 views, LR 4e-4, 60k steps, eval every 2000 on 10 eval_seen + 13 eval_unseen).
# As the 028 resume: REQUIRE_FULL_GPU=1 (abort on MIG slices) and --no-requeue (a node failure
# must not restart from step 0). A resume needs RESUME=<ckpt path>.
#   bash jobs/ffgsplat_030_submit.sh
set -euo pipefail
WORK=/projects/hpc/radub
NAME=030_skysh0_wide_enc64-504_dec1x128_mlp128_skip128_edgsv1_sigmapoints_bf16_dl3dv120_edgs1000k-1250k_v8_acc4x2_lr4e-4_muonmoonlight_60000

cd $WORK/ffgsplat
REQUIRE_FULL_GPU=1 TRAIN_ON=train EVAL_UNSEEN_LIMIT=null NUM_STEPS=60000 EVAL_EVERY=2000 GRAD_ACCUM=4 \
POINTS_BOUNDED=1000000 POINTS_UNBOUNDED=1250000 RESUME=${RESUME:-} \
sbatch --job-name=ffgs_030_skysh0 --gres=gpu:nvidia_h200:2 --cpus-per-task=96 --mem=700G --time=72:00:00 \
    --no-requeue --open-mode=append \
    $WORK/jobs/ffgsplat_022.slurm \
    trainer.cuda_memory_fraction=0.9 trainer.amp=bf16 \
    input.edgs_dir=$WORK/experiments/edgs_feat_dl3dv_sky_cplx/{scene} input.sigma_from=points \
    input.feature_mlp_dim=128 \
    'model.enc_channels=[64,128,192,384,504]' 'model.enc_num_head=[4,8,12,16,21]' \
    'model.dec_depths=[1,1,1,1]' 'model.dec_channels=[128,128,192,384]' 'model.dec_num_head=[4,4,8,16]' \
    head.skip_dim=128 head.hidden_dim=128 head.sky_sh0_only=true \
    trainer.output_dir=results/$NAME wandb.name=$NAME
