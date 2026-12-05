#!/bin/bash
#SBATCH --job-name=ffgs_026_profile
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_3g.71gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Memory profile of the 026 wide model, fp32 vs bf16 autocast (trainer.amp), with few points
# (POINTS per forward, default 150k + all sky) so it fits a 3g.71gb slice: 4 lazily loaded
# training scenes, trainer.memory_snapshot_steps=6 (allocations recorded from the first step,
# then dump + stop, no eval), then jobs/tests/analyze_memory_snapshot.py on each snapshot.
# Outputs results/026_profile_{fp32,bf16}/memory_snapshot_rank0.pickle (pytorch.org/memory_viz).
export WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
VENV=$WORK/.venvs/ffgs
EXTRA=$WORK/.venvs/gsplat_examples_extra
REPO=$WORK/ffgsplat
POINTS=${POINTS:-150000}
echo "Job $SLURM_JOB_ID on $(hostname) at $(date), POINTS=$POINTS, commit $(git -C $REPO rev-parse --short HEAD) (+ working tree)"

apptainer exec --nv --bind /projects/hpc/radub "$IMAGE" bash -c "
    source $VENV/bin/activate
    export PYTHONUNBUFFERED=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export PYTHONPATH=$EXTRA\${PYTHONPATH:+:\$PYTHONPATH}
    cd $REPO
    nvidia-smi -L
    for AMP in none bf16; do
        TAG=\$( [ \$AMP = none ] && echo fp32 || echo bf16 )
        echo \"==== \$TAG\"
        rm -rf results/026_profile_\$TAG
        LAZY=true POINTS_BOUNDED=$POINTS POINTS_UNBOUNDED=$POINTS NUM_STEPS=1000 \
        bash scripts/022_train_dl3dv_sky.sh \
            wandb.mode=disabled trainer.output_dir=results/026_profile_\$TAG \
            trainer.save_every=100000 trainer.eval_every=100000 \
            trainer.amp=\$AMP trainer.memory_snapshot_steps=6 \
            data.train_num_workers=8 dl3dv.load_threads=4 \
            input.edgs_dir=$WORK/experiments/edgs_feat_dl3dv_sky_cplx_v2_trim/{scene} input.sigma_from=sky \
            input.feature_mlp_dim=128 \
            'model.enc_channels=[64,128,192,384,504]' 'model.enc_num_head=[4,8,12,16,21]' \
            'model.dec_depths=[1,1,1,1]' 'model.dec_channels=[128,128,192,384]' 'model.dec_num_head=[4,4,8,16]' \
            head.skip_dim=128 head.hidden_dim=128 || echo \"\$TAG run failed\"
        f=results/026_profile_\$TAG/memory_snapshot_rank0.pickle
        [ -e \$f ] && python $WORK/jobs/tests/analyze_memory_snapshot.py \$f --top 30
    done
"
echo "Finished at $(date) with exit code $?"
