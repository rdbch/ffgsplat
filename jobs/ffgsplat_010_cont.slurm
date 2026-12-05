#!/bin/bash
#SBATCH --job-name=ffgs_010_indoor_cont10k
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_3g.71gb:2
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Round 2 of job 460 (ffgs_010_indoor): same 010 config (DDP over two 3g slices,
# as ffgsplat_010.slurm), started from its final weights (step 9999) via
# trainer.init_from, for another NUM_STEPS steps. Optimizer and LR schedule
# restart (5% warmup, cosine to 1% of LR); SH degree 1 is on from the start
# (SH_DEGREE_INTERVAL=1), as round 1 ended with it. Own output dir / wandb run
# so round 1 stays untouched. LR / NUM_STEPS can be overridden from the
# environment (the run name follows NUM_STEPS):
#   sbatch ffgsplat_010_cont.slurm
#   LR=2e-3 sbatch ffgsplat_010_cont.slurm
# RESUME=latest continues this round from its own newest checkpoint instead
# (e.g. after a time-out). Extra `key=value` args are OmegaConf overrides.

export WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
VENV=$WORK/.venvs/ffgs
EXTRA=$WORK/.venvs/gsplat_examples_extra   # pycolmap fork (SceneManager), used by data/datasets/colmap.py
REPO=$WORK/ffgsplat

LR=${LR:-4e-3}
NUM_STEPS=${NUM_STEPS:-10000}
SH_DEGREE_INTERVAL=1
PREV=indoor4_edgs1000k_rgb+roma1+roma2+roma4+roma16_v8_acc4_ddp2_gs0.005_lr4e-3_10000_aug_nomirror_ln_sh1from5000_tail0.01at0.3
INIT_FROM=results/$PREV/ckpts/step_009999.pt
RUN_NAME=${PREV}_cont$(( NUM_STEPS / 1000 ))k
[ "$LR" != 4e-3 ] && RUN_NAME=${RUN_NAME}_lr$LR

# Start from round 1's weights, or (RESUME=latest) from this round's newest checkpoint.
START="trainer.init_from=$INIT_FROM"
if [ "${RESUME:-}" = latest ]; then
    LAST=$(ls $REPO/results/$RUN_NAME/ckpts/step_*.pt 2>/dev/null | sort | tail -n 1)
    [ -n "$LAST" ] && START="trainer.resume=$LAST"
fi

if [ -z "${WANDB_MODE:-}" ]; then
    if [ -n "${WANDB_API_KEY:-}" ] || grep -qs api.wandb.ai ~/.netrc; then WANDB_MODE=online; else WANDB_MODE=offline; fi
fi
echo "wandb mode: $WANDB_MODE"

NGPUS=$(awk -F, '{print NF}' <<< "$CUDA_VISIBLE_DEVICES")
echo "Job $SLURM_JOB_ID on $(hostname) at $(date), $NGPUS GPUs: $CUDA_VISIBLE_DEVICES"
echo "Repo commit: $(git -C $REPO rev-parse --short HEAD)"
echo "LR=$LR NUM_STEPS=$NUM_STEPS SH_DEGREE_INTERVAL=$SH_DEGREE_INTERVAL START=$START RUN_NAME=$RUN_NAME"

apptainer exec --nv --bind /projects/hpc/radub "$IMAGE" bash -c "
    source $VENV/bin/activate
    export PYTHONPATH=$EXTRA\${PYTHONPATH:+:\$PYTHONPATH}
    export ALL_GPUS=$CUDA_VISIBLE_DEVICES OMP_NUM_THREADS=1
    export LR='$LR' NUM_STEPS='$NUM_STEPS' SH_DEGREE_INTERVAL='$SH_DEGREE_INTERVAL'
    cd $REPO
    test -f $INIT_FROM || { echo 'missing $INIT_FROM'; exit 1; }
    nvidia-smi -L
    torchrun --standalone --nproc_per_node=$NGPUS --no-python \
        bash $WORK/jobs/ddp_rank.sh \
        bash scripts/010_train_indoor_edgs_gradaccum.sh \
            wandb.mode=$WANDB_MODE \
            $START trainer.output_dir=results/$RUN_NAME wandb.name=$RUN_NAME \
            $*
"
echo "Finished at $(date) with exit code $?"
