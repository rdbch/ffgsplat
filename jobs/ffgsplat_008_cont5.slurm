#!/bin/bash
#SBATCH --job-name=ffgs_008_lr2e-3_cont100k
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_3g.71gb:1
#SBATCH --time=24:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Round 6 of job 409 (ffgs_008_lr2e-3_20k): same 008 config, started from the final
# weights (step 19999) of round 5 (..._cont80k) via trainer.init_from, for another 20k
# steps (100k past the original run). Optimizer and LR schedule restart (5% warmup,
# cosine to 1% of LR); SH degree 1 is on from the start (SH_DEGREE_INTERVAL=1).
# Own output dir / wandb run so earlier rounds stay untouched. Chained with afterok.

export WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
VENV=$WORK/.venvs/ffgs
EXTRA=$WORK/.venvs/gsplat_examples_extra   # pycolmap fork (SceneManager), used by data/datasets/colmap.py
REPO=$WORK/ffgsplat

LR=2e-3
NUM_STEPS=20000
SH_DEGREE_INTERVAL=1
PREV=indoor4_gs0.005_lr2e-3_20000_aug_nomirror_ln_sh1from10000_tail0.01at0.1_cont80k
INIT_FROM=results/$PREV/ckpts/step_019999.pt
RUN_NAME=indoor4_gs0.005_lr2e-3_20000_aug_nomirror_ln_sh1from10000_tail0.01at0.1_cont100k

if [ -z "${WANDB_MODE:-}" ]; then
    if [ -n "${WANDB_API_KEY:-}" ] || grep -qs api.wandb.ai ~/.netrc; then WANDB_MODE=online; else WANDB_MODE=offline; fi
fi
echo "wandb mode: $WANDB_MODE"
echo "Job $SLURM_JOB_ID on $(hostname) at $(date), GPU: $CUDA_VISIBLE_DEVICES"
echo "Repo commit: $(git -C $REPO rev-parse --short HEAD)"
echo "LR=$LR NUM_STEPS=$NUM_STEPS SH_DEGREE_INTERVAL=$SH_DEGREE_INTERVAL INIT_FROM=$INIT_FROM RUN_NAME=$RUN_NAME"

apptainer exec --nv --bind /projects/hpc/radub "$IMAGE" bash -c "
    source $VENV/bin/activate
    export PYTHONPATH=$EXTRA\${PYTHONPATH:+:\$PYTHONPATH}
    export LR='$LR' NUM_STEPS='$NUM_STEPS' SH_DEGREE_INTERVAL='$SH_DEGREE_INTERVAL'
    cd $REPO
    test -f $INIT_FROM || { echo 'missing $INIT_FROM'; exit 1; }
    nvidia-smi -L
    bash scripts/008_train_multiscene_indoor_tailreg.sh wandb.mode=$WANDB_MODE \
        trainer.init_from=$INIT_FROM trainer.output_dir=results/$RUN_NAME wandb.name=$RUN_NAME $*
"
echo "Finished at $(date) with exit code $?"
