#!/bin/bash
#SBATCH --job-name=ffgs_011_all7
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Runs ffgsplat's scripts/011_train_all7_edgs_gradaccum.sh (all seven Mip-NeRF 360
# scenes, EDGS points + RoMa features, gradient accumulation 4 x 8 views) on one
# full H200 (48 h limit) inside the ffgsplat image + ffgs venv. --mem: all seven
# scenes' points + features are kept in RAM.
# The script reads FEATURES / MAX_POINTS / OUTDOOR_MAX_POINTS / GRAD_ACCUM / LR /
# NUM_STEPS / ... from the environment (sbatch and apptainer pass it through), e.g.:
#   NUM_STEPS=30000 sbatch ffgsplat_011.slurm
# Extra `key=value` args to sbatch are forwarded as OmegaConf overrides, e.g.:
#   sbatch ffgsplat_011.slurm trainer.num_steps=300 trainer.eval_every=100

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

echo "Job $SLURM_JOB_ID on $(hostname) at $(date), GPU: $CUDA_VISIBLE_DEVICES"
echo "Repo commit: $(git -C $REPO rev-parse --short HEAD)"

apptainer exec --nv --bind /projects/hpc/radub "$IMAGE" bash -c "
    source $VENV/bin/activate
    export PYTHONPATH=$EXTRA\${PYTHONPATH:+:\$PYTHONPATH}
    cd $REPO
    nvidia-smi -L
    bash scripts/011_train_all7_edgs_gradaccum.sh wandb.mode=$WANDB_MODE $*
"
echo "Finished at $(date) with exit code $?"
