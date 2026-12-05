#!/bin/bash
#SBATCH --job-name=ffgs_019_skip
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200:2
#SBATCH --cpus-per-task=96
#SBATCH --mem=500G
#SBATCH --time=72:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Runs ffgsplat's scripts/019_train_dl3dv_edgs_skip.sh (018 + input -> head skip,
# colour residual, per-pixel background, frustum culling, kNN views; all set by
# env vars, see the script) with one torchrun rank per GPU / MIG slice, and
# GRAD_ACCUM = GRAD_ACCUM_TOTAL (default 8) / #GPUs per rank (or set GRAD_ACCUM
# per rank directly), so an update averages 8 x GRAD_ACCUM_TOTAL views (64 as in 018). Works for full H200s and slices alike: override
# --gres / --time / --cpus-per-task / --mem on the sbatch line.
# The variants and their sbatch lines are in 019_submit.sh.
# Loader workers per rank: NUM_WORKERS, default CPUs / #GPUs - 4.
# Every rank keeps all 120 scenes' points in RAM (~110-140G per rank).
# Extra `key=value` args are forwarded as OmegaConf overrides.

export WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
VENV=$WORK/.venvs/ffgs
EXTRA=$WORK/.venvs/gsplat_examples_extra   # pycolmap fork (SceneManager), used by data/datasets/colmap.py
REPO=$WORK/ffgsplat

if [ -z "${WANDB_MODE:-}" ]; then
    if [ -n "${WANDB_API_KEY:-}" ] || grep -qs api.wandb.ai ~/.netrc; then WANDB_MODE=online; else WANDB_MODE=offline; fi
fi
echo "wandb mode: $WANDB_MODE"

NGPUS=$(awk -F, '{print NF}' <<< "$CUDA_VISIBLE_DEVICES")
GRAD_ACCUM=${GRAD_ACCUM:-$(( ${GRAD_ACCUM_TOTAL:-8} / NGPUS ))}
NUM_WORKERS=${NUM_WORKERS:-$(( SLURM_CPUS_PER_TASK / NGPUS - 4 ))}
LOAD_THREADS=$(( NUM_WORKERS < 16 ? NUM_WORKERS : 16 ))
echo "Job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname) at $(date), $NGPUS GPUs: $CUDA_VISIBLE_DEVICES, GRAD_ACCUM=$GRAD_ACCUM, $NUM_WORKERS workers per rank"
echo "Repo commit: $(git -C $REPO rev-parse --short HEAD)"
echo "HEAD_SKIP=${HEAD_SKIP:-concat} HEAD_HIDDEN=${HEAD_HIDDEN:-128} COLOR_RESIDUAL=${COLOR_RESIDUAL:-true} BKGD_MODE=${BKGD_MODE:-pixel}"
echo "VIEW_SAMPLING=${VIEW_SAMPLING:-random} FRUSTUM_CULL=${FRUSTUM_CULL:-none} CULL_MARGIN=${CULL_MARGIN:-0.05} NUM_STEPS=${NUM_STEPS:-60000} TRAIN_LIMIT=${TRAIN_LIMIT:-null} TRAIN_ON=${TRAIN_ON:-train} EVAL_EVERY=${EVAL_EVERY:-2000} RESUME=${RESUME:-}"

apptainer exec --nv --bind /projects/hpc/radub "$IMAGE" bash -c "
    source $VENV/bin/activate
    export PYTHONUNBUFFERED=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export PYTHONPATH=$EXTRA\${PYTHONPATH:+:\$PYTHONPATH}
    export ALL_GPUS=$CUDA_VISIBLE_DEVICES OMP_NUM_THREADS=8
    export GRAD_ACCUM=$GRAD_ACCUM
    cd $REPO
    nvidia-smi -L
    torchrun --standalone --nproc_per_node=$NGPUS --no-python \
        bash $WORK/jobs/ddp_rank.sh \
        bash scripts/019_train_dl3dv_edgs_skip.sh \
            wandb.mode=$WANDB_MODE \
            data.train_num_workers=$NUM_WORKERS dl3dv.load_threads=$LOAD_THREADS \
            $*
"
rc=$?
echo "Finished at $(date) with exit code $rc"
exit $rc
