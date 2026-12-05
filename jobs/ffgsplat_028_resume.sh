#!/bin/bash
# 028 resume: continue attempt 1 (job 1410, W&B nlmg3ej9) from its last surviving checkpoint
# step_009999 (attempt 1 reached ~10.8k before a node failure; the requeue restarted from 0 and
# was killed at ~3k). Same args as ffgsplat_028_submit.sh; trainer.resume restores model,
# optimizer, LR schedule, RNG and the wandb run id. Differences from the submit script:
#   - explicit RESUME path (RESUME=latest would look in the 022 script's default output dir)
#   - --no-requeue: a node failure must not silently restart the run from step 0 again
#   - --open-mode=append: never truncate an existing log
#   bash jobs/ffgsplat_028_resume.sh
set -euo pipefail
WORK=/projects/hpc/radub
NAME=028_full_wide_enc64-504_dec1x128_mlp128_skip128_edgsv1_sigmapoints_bf16_dl3dv120_edgs1000k-1250k_v8_acc4x2_lr4e-4_muonmoonlight_60000
CKPT=$WORK/ffgsplat/results/$NAME/ckpts/step_009999.pt
[ -f "$CKPT" ] || { echo "missing $CKPT"; exit 1; }

cd $WORK/ffgsplat
REQUIRE_FULL_GPU=1 TRAIN_ON=train EVAL_UNSEEN_LIMIT=null NUM_STEPS=60000 EVAL_EVERY=2000 GRAD_ACCUM=4 \
POINTS_BOUNDED=1000000 POINTS_UNBOUNDED=1250000 RESUME=$CKPT \
sbatch --job-name=ffgs_028_resume --gres=gpu:nvidia_h200:2 --cpus-per-task=96 --mem=700G --time=72:00:00 \
    --no-requeue --open-mode=append \
    $WORK/jobs/ffgsplat_022.slurm \
    trainer.cuda_memory_fraction=0.9 trainer.amp=bf16 \
    input.edgs_dir=$WORK/experiments/edgs_feat_dl3dv_sky_cplx/{scene} input.sigma_from=points \
    input.feature_mlp_dim=128 \
    'model.enc_channels=[64,128,192,384,504]' 'model.enc_num_head=[4,8,12,16,21]' \
    'model.dec_depths=[1,1,1,1]' 'model.dec_channels=[128,128,192,384]' 'model.dec_num_head=[4,4,8,16]' \
    head.skip_dim=128 head.hidden_dim=128 \
    trainer.output_dir=results/$NAME wandb.name=$NAME
