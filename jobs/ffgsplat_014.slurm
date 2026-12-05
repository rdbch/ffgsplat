#!/bin/bash
#SBATCH --job-name=ffgs_014_all7_muon
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=100:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Runs ffgsplat's scripts/014_train_all7_edgs_muon.sh (011 with Muon and gradient
# accumulation 8 x 8 views = 64 per update, LR 4e-3, 30k steps: all seven Mip-NeRF
# 360 scenes, EDGS points + RoMa features) on one full H200 inside the ffgsplat
# image + ffgs venv. ~2x 011's 29 h; 100 h limit to be safe. If it stops early,
# resume with RESUME=latest sbatch ffgsplat_014.slurm. --mem: all seven scenes'
# points + features are kept in RAM.
# The script reads OPTIMIZER / LR / MUON_LR / GRAD_ACCUM / NUM_STEPS / RESUME / ...
# from the environment (sbatch and apptainer pass it through), e.g.:
#   OPTIMIZER=adamw sbatch ffgsplat_014.slurm
# Extra `key=value` args to sbatch are forwarded as OmegaConf overrides, e.g.:
#   sbatch ffgsplat_014.slurm trainer.num_steps=300 trainer.eval_every=100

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
    bash scripts/014_train_all7_edgs_muon.sh wandb.mode=$WANDB_MODE $*
"
echo "Finished at $(date) with exit code $?"
