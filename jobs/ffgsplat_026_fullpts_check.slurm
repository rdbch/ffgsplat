#!/bin/bash
#SBATCH --job-name=ffgs_026_fullpts_check
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=01:30:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Does the 026 wide model fit a full H200 at the full-run point counts (1016: 1M bounded /
# 1.25M unbounded per forward + all sky)? bf16 autocast first, then fp32 for comparison
# (may OOM). TRAIN_ON=train with the real 60k-step LR schedule, 4 lazily loaded training
# scenes, grad accum 4 (1 GPU); trainer.memory_snapshot_steps=40 stops after 40 optimizer
# steps (160 forwards). Read mem_gib / mem_reserved_gib / step_time / loss from the log.
export WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
VENV=$WORK/.venvs/ffgs
EXTRA=$WORK/.venvs/gsplat_examples_extra
REPO=$WORK/ffgsplat
echo "Job $SLURM_JOB_ID on $(hostname) at $(date), commit $(git -C $REPO rev-parse --short HEAD) (+ working tree)"

apptainer exec --nv --bind /projects/hpc/radub "$IMAGE" bash -c "
    source $VENV/bin/activate
    export PYTHONUNBUFFERED=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export PYTHONPATH=$EXTRA\${PYTHONPATH:+:\$PYTHONPATH}
    cd $REPO
    nvidia-smi -L
    for AMP in bf16 none; do
        TAG=\$( [ \$AMP = none ] && echo fp32 || echo bf16 )
        echo \"==== \$TAG\"
        rm -rf results/026_fullpts_check_\$TAG
        LAZY=true TRAIN_ON=train EVAL_UNSEEN_LIMIT=1 POINTS_BOUNDED=1000000 POINTS_UNBOUNDED=1250000 NUM_STEPS=60000 \
        bash scripts/022_train_dl3dv_sky.sh \
            wandb.mode=disabled trainer.output_dir=results/026_fullpts_check_\$TAG \
            trainer.save_every=100000 trainer.eval_every=100000 \
            trainer.amp=\$AMP trainer.memory_snapshot_steps=40 \
            data.train_num_workers=8 dl3dv.load_threads=4 \
            input.edgs_dir=$WORK/experiments/edgs_feat_dl3dv_sky_cplx_v2_trim/{scene} input.sigma_from=sky \
            input.feature_mlp_dim=128 \
            'model.enc_channels=[64,128,192,384,504]' 'model.enc_num_head=[4,8,12,16,21]' \
            'model.dec_depths=[1,1,1,1]' 'model.dec_channels=[128,128,192,384]' 'model.dec_num_head=[4,4,8,16]' \
            head.skip_dim=128 head.hidden_dim=128 || echo \"\$TAG run failed\"
    done
"
echo "Finished at $(date) with exit code $?"
