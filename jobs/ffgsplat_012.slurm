#!/bin/bash
#SBATCH --job-name=ffgs_012_muon
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_3g.71gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Runs ffgsplat's scripts/012_train_edgs_muon.sh (009 bonsai EDGS + RoMa, 20k steps,
# with the Muon optimizer) inside the ffgsplat image + ffgs venv.
# The script reads OPTIMIZER / LR / MUON_LR / MUON_UPDATE_SCALE / FEATURES / NUM_STEPS
# / ... from the environment (sbatch and apptainer pass it through), e.g.:
#   MUON_LR=0.02 MUON_UPDATE_SCALE=none sbatch ffgsplat_012.slurm
# Extra `key=value` args to sbatch are forwarded as OmegaConf overrides, e.g.:
#   sbatch ffgsplat_012.slurm trainer.num_steps=300 trainer.eval_every=100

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
    bash scripts/012_train_edgs_muon.sh wandb.mode=$WANDB_MODE $*
"
echo "Finished at $(date) with exit code $?"
