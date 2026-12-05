#!/bin/bash
#SBATCH --job-name=ffgs_022_smoke
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_3g.71gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Smoke test for 022 (DL3DV + sky sphere), same config as ffgsplat_022.slurm:
#   1. scripts/022_check_sky.py on the 13 scenes (10 eval_seen + the first 3 eval_unseen):
#      sky points removed by the outlier filter, sky extent vs the voxel-grid limit,
#      PE radius (|mu| + 4 sigma vs r95), max |p| of the sky, the sky flag channel.
#      Stops here if a check fails.
#   2. 100 training steps (wandb off, eval of every scene at the last step,
#      results/022_smoke): memory / speed with the sky points on the 3g slice.
#   sbatch ffgsplat_022_smoke.slurm             (SKY / POS_RADIUS as in ffgsplat_022.slurm)

export WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
VENV=$WORK/.venvs/ffgs
EXTRA=$WORK/.venvs/gsplat_examples_extra
REPO=$WORK/ffgsplat
NUM_WORKERS=$(( SLURM_CPUS_PER_TASK - 4 ))
echo "Job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname) at $(date), GPU: $CUDA_VISIBLE_DEVICES"
echo "Repo commit: $(git -C $REPO rev-parse --short HEAD); SKY=${SKY:-true} POS_RADIUS=${POS_RADIUS:-sigma}"

apptainer exec --nv --bind /projects/hpc/radub "$IMAGE" bash -c "
    source $VENV/bin/activate
    export PYTHONUNBUFFERED=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export PYTHONPATH=$EXTRA\${PYTHONPATH:+:\$PYTHONPATH}
    cd $REPO
    nvidia-smi -L
    echo '==== 1. input check'
    CHECK_ONLY=true bash scripts/022_train_dl3dv_sky.sh dl3dv.load_threads=1 || exit 1
    echo '==== 2. 100 training steps'
    NUM_STEPS=100 EVAL_EVERY=100 bash scripts/022_train_dl3dv_sky.sh \
        wandb.mode=disabled trainer.output_dir=results/022_smoke trainer.save_every=100000 \
        data.train_num_workers=$NUM_WORKERS dl3dv.load_threads=8 trainer.log_train_steps=1
"
rc=$?
echo "Finished at $(date) with exit code $rc"
exit $rc
