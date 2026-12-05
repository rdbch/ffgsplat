#!/bin/bash
#SBATCH --job-name=ffgs_010_indoor
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_3g.71gb:2
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Runs ffgsplat's scripts/010_train_indoor_edgs_gradaccum.sh (the four indoor
# scenes, EDGS points + RoMa features, gradient accumulation) data-parallel: one
# torchrun rank per 3g slice (as ffgsplat_006_ddp.slurm), each accumulating
# GRAD_ACCUM micro-batches of TRAIN_BATCH_SIZE views of a random scene, so one
# update sees NGPUS x GRAD_ACCUM x TRAIN_BATCH_SIZE views (2 x 4 x 8 = 64).
# 3g, not 2g: one micro-batch of a 1M-point scene peaks at ~45 GB (009).
# --mem: every rank keeps all four scenes' points + features in RAM (the 8G
# default is too tight for two ranks).
#
# The script reads FEATURES / MAX_POINTS / TRAIN_BATCH_SIZE / GRAD_ACCUM / LR /
# NUM_STEPS / ... from the environment (sbatch, apptainer and torchrun pass it
# through); the run name gets _ddp<NGPUS>. Extra `key=value` args to sbatch are
# forwarded as OmegaConf overrides, e.g.:
#   sbatch ffgsplat_010.slurm
#   LR=4e-3 sbatch ffgsplat_010.slurm
#   sbatch ffgsplat_010.slurm trainer.dist_backend=gloo   # fallback (NCCL tested OK on MIG)

export WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
VENV=$WORK/.venvs/ffgs
EXTRA=$WORK/.venvs/gsplat_examples_extra   # pycolmap fork (SceneManager), used by data/datasets/colmap.py
REPO=$WORK/ffgsplat

# Log online when a wandb key is available (~/.netrc or WANDB_API_KEY), else
# offline (upload later with $WORK/jobs/wandb_sync.sh). WANDB_MODE=... overrides.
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
        bash scripts/010_train_indoor_edgs_gradaccum.sh \
            wandb.mode=$WANDB_MODE \
            $*
"
echo "Finished at $(date) with exit code $?"
