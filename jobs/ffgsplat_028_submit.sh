#!/bin/bash
# 028: 027 (wide model, bf16) with 1016's input: the old EDGS features (edgs_feat_dl3dv_sky_cplx,
# DINO stride 14 at 560x560) and sigma from the points (no trim, no input.sigma_from=sky).
# 028 vs 1016 = width + bf16 only; 028 vs 027 = v2_trim features + sky sigma only.
# Rest as 027 / 1016: 120 train scenes, 1M / 1.25M points + all sky per forward, 2 x full H200
# x grad accum 4 x 8 views = 64 views per update, LR 4e-4, 60k steps, eval every 2000 on the 10
# eval_seen + all 13 eval_unseen. One job; a resume needs RESUME=<ckpt path>
# (RESUME=latest looks in the 022 script's own output dir, not trainer.output_dir).
#   bash jobs/ffgsplat_028_submit.sh
set -euo pipefail
WORK=/projects/hpc/radub
NAME=028_full_wide_enc64-504_dec1x128_mlp128_skip128_edgsv1_sigmapoints_bf16_dl3dv120_edgs1000k-1250k_v8_acc4x2_lr4e-4_muonmoonlight_60000

cd $WORK/ffgsplat
TRAIN_ON=train EVAL_UNSEEN_LIMIT=null NUM_STEPS=60000 EVAL_EVERY=2000 GRAD_ACCUM=4 \
POINTS_BOUNDED=1000000 POINTS_UNBOUNDED=1250000 RESUME=${RESUME:-} \
sbatch --job-name=ffgs_028_full --gres=gpu:nvidia_h200:2 --cpus-per-task=96 --mem=700G --time=72:00:00 \
    $WORK/jobs/ffgsplat_022.slurm \
    trainer.cuda_memory_fraction=0.9 trainer.amp=bf16 \
    input.edgs_dir=$WORK/experiments/edgs_feat_dl3dv_sky_cplx/{scene} input.sigma_from=points \
    input.feature_mlp_dim=128 \
    'model.enc_channels=[64,128,192,384,504]' 'model.enc_num_head=[4,8,12,16,21]' \
    'model.dec_depths=[1,1,1,1]' 'model.dec_channels=[128,128,192,384]' 'model.dec_num_head=[4,4,8,16]' \
    head.skip_dim=128 head.hidden_dim=128 \
    trainer.output_dir=results/$NAME wandb.name=$NAME
