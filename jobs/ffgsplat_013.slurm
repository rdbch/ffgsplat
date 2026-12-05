#!/bin/bash
#SBATCH --job-name=ffgs_013_indoor_muon
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_3g.71gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=60:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Runs ffgsplat's scripts/013_train_indoor_edgs_muon.sh (010 with the Muon optimizer:
# four indoor scenes, EDGS points + RoMa features, 10k steps) on ONE 3g slice, with
# GRAD_ACCUM=8 micro-batches of 8 views = 64 views per update (as 010's 2 GPUs x 4).
# ~2x 010's step time on one slice (~30-35 h, within the 60 h limit); if it
# stops early, resume with RESUME=latest sbatch ffgsplat_013.slurm (same run and
# wandb id from the newest checkpoint, saved every 500 steps).
# --mem: the process keeps all four scenes' points + features in RAM.
# The script reads OPTIMIZER / LR / MUON_LR / GRAD_ACCUM / NUM_STEPS / RESUME / ...
# from the environment (sbatch and apptainer pass it through), e.g.:
#   MUON_LR=8e-3 sbatch ffgsplat_013.slurm
# Extra `key=value` args to sbatch are forwarded as OmegaConf overrides, e.g.:
#   sbatch ffgsplat_013.slurm trainer.num_steps=300 trainer.eval_every=100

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
    bash scripts/013_train_indoor_edgs_muon.sh wandb.mode=$WANDB_MODE $*
"
echo "Finished at $(date) with exit code $?"
