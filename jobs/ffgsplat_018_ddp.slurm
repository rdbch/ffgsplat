#!/bin/bash
#SBATCH --job-name=ffgs_018_dl3dv_ddp
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200:2
#SBATCH --cpus-per-task=96
#SBATCH --mem=500G
#SBATCH --time=72:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Data-parallel continuation of ffgsplat_018.slurm (job 770) on 2 full H200s:
# one torchrun rank per GPU, GRAD_ACCUM=4 per rank, so an update still averages
# 2 x 4 x 8 = 64 views, as the single-GPU acc8 run (same LR / schedule; the
# gradients are all-reduced before clipping and the Muon / AdamW step).
# Output dir and wandb name are pinned to the acc8 run, so checkpoints land next
# to the old ones and wandb continues the same run (id from the checkpoint).
# --mem=500G / 96 CPUs: every rank keeps all 120 scenes' points in RAM (job 770: ~142G
# MaxRSS), and runs 24 loader workers + 16 scene-loading threads.
# Usage: RESUME=<ckpt> sbatch ffgsplat_018_ddp.slurm [key=value overrides]

export WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
VENV=$WORK/.venvs/ffgs
EXTRA=$WORK/.venvs/gsplat_examples_extra   # pycolmap fork (SceneManager), used by data/datasets/colmap.py
REPO=$WORK/ffgsplat

RUN_NAME=dl3dv120_edgs1000k-1250k_v8_acc8_lr4e-4_muonmoonlight_off1.5vox_peinputF4p95noraw_maxs0.4_dp0.0_60000_augmild_ln_sh3every2000
: "${RESUME:?set RESUME=<output_dir>/ckpts/step_*.pt}"
[ -f "$REPO/$RESUME" ] || [ -f "$RESUME" ] || { echo "RESUME not found: $RESUME"; exit 1; }

if [ -z "${WANDB_MODE:-}" ]; then
    if [ -n "${WANDB_API_KEY:-}" ] || grep -qs api.wandb.ai ~/.netrc; then WANDB_MODE=online; else WANDB_MODE=offline; fi
fi
echo "wandb mode: $WANDB_MODE"

NGPUS=$(awk -F, '{print NF}' <<< "$CUDA_VISIBLE_DEVICES")
echo "Job $SLURM_JOB_ID on $(hostname) at $(date), $NGPUS GPUs: $CUDA_VISIBLE_DEVICES"
echo "Repo commit: $(git -C $REPO rev-parse --short HEAD)"
echo "Resuming from: $RESUME"

apptainer exec --nv --bind /projects/hpc/radub "$IMAGE" bash -c "
    source $VENV/bin/activate
    export PYTHONUNBUFFERED=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export PYTHONPATH=$EXTRA\${PYTHONPATH:+:\$PYTHONPATH}
    export ALL_GPUS=$CUDA_VISIBLE_DEVICES OMP_NUM_THREADS=8
    export GRAD_ACCUM=4 RESUME=$RESUME
    cd $REPO
    nvidia-smi -L
    torchrun --standalone --nproc_per_node=$NGPUS --no-python \
        bash $WORK/jobs/ddp_rank.sh \
        bash scripts/018_train_dl3dv_edgs.sh \
            wandb.mode=$WANDB_MODE \
            data.train_num_workers=24 dl3dv.load_threads=16 \
            trainer.output_dir=results/$RUN_NAME wandb.name=$RUN_NAME \
            $*
"
rc=$?
echo "Finished at $(date) with exit code $rc"
exit $rc
