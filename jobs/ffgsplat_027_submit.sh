#!/bin/bash
# 027: the 026 wide model (v2_trim features, sigma from the sky sphere, enc 64-504, decoder
# 1 conv block per stage) on the full DL3DV train split (120 scenes) with bf16 autocast, in the
# 022 full-run setup (1016): 1M / 1.25M points + all sky per forward, 2 x full H200 x grad
# accum 4 x 8 views = 64 views per update, LR 4e-4, 60k steps, eval every 2000 on the 10
# eval_seen + all 13 eval_unseen. Memory check (job 1352, bf16, 1 GPU): 72 GB allocated /
# 76 GB reserved, ~2.5 s/step. One job (expected ~45 h); a resume needs RESUME=<ckpt path>
# (RESUME=latest looks in the 022 script's own output dir, not trainer.output_dir).
#   bash jobs/ffgsplat_027_submit.sh
set -euo pipefail
WORK=/projects/hpc/radub
NAME=027_full_wide_enc64-504_dec1x128_mlp128_skip128_edgsv2trim_sigmasky_bf16_dl3dv120_edgs1000k-1250k_v8_acc4x2_lr4e-4_muonmoonlight_60000

cd $WORK/ffgsplat
TRAIN_ON=train EVAL_UNSEEN_LIMIT=null NUM_STEPS=60000 EVAL_EVERY=2000 GRAD_ACCUM=4 \
POINTS_BOUNDED=1000000 POINTS_UNBOUNDED=1250000 RESUME=${RESUME:-} \
sbatch --job-name=ffgs_027_full --gres=gpu:nvidia_h200:2 --cpus-per-task=96 --mem=700G --time=72:00:00 \
    $WORK/jobs/ffgsplat_022.slurm \
    trainer.cuda_memory_fraction=0.9 trainer.amp=bf16 \
    input.edgs_dir=$WORK/experiments/edgs_feat_dl3dv_sky_cplx_v2_trim/{scene} input.sigma_from=sky \
    input.feature_mlp_dim=128 \
    'model.enc_channels=[64,128,192,384,504]' 'model.enc_num_head=[4,8,12,16,21]' \
    'model.dec_depths=[1,1,1,1]' 'model.dec_channels=[128,128,192,384]' 'model.dec_num_head=[4,4,8,16]' \
    head.skip_dim=128 head.hidden_dim=128 \
    trainer.output_dir=results/$NAME wandb.name=$NAME
