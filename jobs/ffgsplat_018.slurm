#!/bin/bash
#SBATCH --job-name=ffgs_018_dl3dv
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=300G
#SBATCH --time=72:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Runs ffgsplat's scripts/018_train_dl3dv_edgs.sh (the 017 recipe on 120 DL3DV
# scenes, core/trainer_dl3dv.py; eval_seen 10 / eval_unseen 13 scenes) on one full
# H200 inside the ffgsplat image + ffgs venv.
# --mem=300G: every training scene keeps all its ~4.4M EDGS points + fp16 features
# in RAM (~1 GB per scene) for the per-step random subsets.
# Debugging: LAZY=true loads each scene's points on first use instead (fast start,
# only 4 training scenes, a few s per scene on first use), e.g.
#   LAZY=true sbatch --gres=gpu:nvidia_h200_3g.71gb:1 --mem=128G --time=01:00:00 \
#       ffgsplat_018.slurm trainer.num_steps=20 trainer.eval_every=10 wandb.mode=disabled
# 60k steps (~7.5 s/step, ~127 h) don't fit in 72 h: chain a resume behind it, e.g.
#   jid=$(sbatch --parsable ffgsplat_018.slurm)
#   RESUME=latest sbatch --dependency=afterany:$jid ffgsplat_018.slurm
# The script reads LR / NUM_STEPS / GRAD_ACCUM / EVAL_EVERY / POINTS_BOUNDED /
# POINTS_UNBOUNDED / RESUME from the environment (sbatch and apptainer pass it
# through). Extra `key=value` args to sbatch are forwarded as OmegaConf overrides.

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

apptainer exec --nv --bind /projects/hpc/radub "$IMAGE" bash -c "
    source $VENV/bin/activate
    export PYTHONUNBUFFERED=1   # print / progress show up in the log right away
    # Every micro-batch is another scene with another point count: let the caching
    # allocator grow / reuse segments instead of fragmenting (job 764 OOM'd with
    # 6.3 GB reserved but unallocated).
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export PYTHONPATH=$EXTRA\${PYTHONPATH:+:\$PYTHONPATH}
    cd $REPO
    nvidia-smi -L
    bash scripts/018_train_dl3dv_edgs.sh wandb.mode=$WANDB_MODE $*
"
rc=$?
echo "Finished at $(date) with exit code $rc"
exit $rc
