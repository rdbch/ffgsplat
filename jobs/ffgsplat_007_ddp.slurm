#!/bin/bash
#SBATCH --job-name=ffgs_007_ddp
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_3g.71gb:4
#SBATCH --time=24:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Multi-scene DDP: runs ffgsplat's scripts/007_train_multiscene_indoor.sh
# (one model on bonsai/counter/kitchen/room) with one torchrun rank per 3g
# slice; each rank renders 8 views of a random scene every step. All settings
# (LR/NUM_STEPS via env, run name) are in the 007 script; extra `key=value`
# args to sbatch override them, e.g.:
#   sbatch ffgsplat_007_ddp.slurm optimizer.lr=1e-2 trainer.num_steps=7500

export WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
VENV=$WORK/.venvs/ffgs
EXTRA=$WORK/.venvs/gsplat_examples_extra   # pycolmap fork (SceneManager), used by data/datasets/colmap.py
REPO=$WORK/ffgsplat

if [ -z "${WANDB_MODE:-}" ]; then
    if [ -n "${WANDB_API_KEY:-}" ] || grep -qs api.wandb.ai ~/.netrc; then WANDB_MODE=online; else WANDB_MODE=offline; fi
fi
echo "wandb mode: $WANDB_MODE"

NGPUS=$(awk -F, '{print NF}' <<< "$CUDA_VISIBLE_DEVICES")
echo "Job $SLURM_JOB_ID on $(hostname) at $(date), $NGPUS GPUs: $CUDA_VISIBLE_DEVICES"
echo "Repo commit: $(git -C $REPO rev-parse --short HEAD)"

apptainer exec --nv --bind /projects/hpc/radub "$IMAGE" bash -c "
    source $VENV/bin/activate
    export PYTHONPATH=$EXTRA\${PYTHONPATH:+:\$PYTHONPATH}
    export ALL_GPUS=$CUDA_VISIBLE_DEVICES OMP_NUM_THREADS=1
    cd $REPO
    nvidia-smi -L
    torchrun --standalone --nproc_per_node=$NGPUS --no-python \
        bash $WORK/jobs/ddp_rank.sh \
        bash scripts/007_train_multiscene_indoor.sh wandb.mode=$WANDB_MODE $*
"
echo "Finished at $(date) with exit code $?"
