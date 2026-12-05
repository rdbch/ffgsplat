#!/bin/bash
#SBATCH --job-name=ffgs_008
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_3g.71gb:1
#SBATCH --time=24:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Single-GPU multi-scene run: ffgsplat's scripts/008_train_multiscene_indoor_tailreg.sh
# (007 + tail-only scale penalty instead of the mean-scale one). Settings come from the
# environment (exported by sbatch), the run name / output dir follow them:
#   LR=6e-3 NUM_STEPS=40000 sbatch ffgsplat_008.slurm
#   LR=6e-3 NUM_STEPS=40000 RESUME=latest sbatch --dependency=afterany:<jobid> ffgsplat_008.slurm
# RESUME=latest continues from the run's newest checkpoint (a no-op if it
# already finished). Extra `key=value` args are OmegaConf overrides.

export WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
VENV=$WORK/.venvs/ffgs
EXTRA=$WORK/.venvs/gsplat_examples_extra   # pycolmap fork (SceneManager), used by data/datasets/colmap.py
REPO=$WORK/ffgsplat

if [ -z "${WANDB_MODE:-}" ]; then
    if [ -n "${WANDB_API_KEY:-}" ] || grep -qs api.wandb.ai ~/.netrc; then WANDB_MODE=online; else WANDB_MODE=offline; fi
fi
echo "wandb mode: $WANDB_MODE"
echo "Job $SLURM_JOB_ID on $(hostname) at $(date), GPU: $CUDA_VISIBLE_DEVICES"
echo "Repo commit: $(git -C $REPO rev-parse --short HEAD)"
echo "LR=${LR:-default} NUM_STEPS=${NUM_STEPS:-default} EVAL_EVERY=${EVAL_EVERY:-default} SH_DEGREE_INTERVAL=${SH_DEGREE_INTERVAL:-default} RESUME=${RESUME:-}"

apptainer exec --nv --bind /projects/hpc/radub "$IMAGE" bash -c "
    source $VENV/bin/activate
    export PYTHONPATH=$EXTRA\${PYTHONPATH:+:\$PYTHONPATH}
    export LR='${LR:-}' NUM_STEPS='${NUM_STEPS:-}' EVAL_EVERY='${EVAL_EVERY:-}' SH_DEGREE_INTERVAL='${SH_DEGREE_INTERVAL:-}' RESUME='${RESUME:-}' SCALE_TAIL_REG='${SCALE_TAIL_REG:-}' SCALE_TAIL_THRESHOLD='${SCALE_TAIL_THRESHOLD:-}'
    cd $REPO
    nvidia-smi -L
    bash scripts/008_train_multiscene_indoor_tailreg.sh wandb.mode=$WANDB_MODE $*
"
echo "Finished at $(date) with exit code $?"
