#!/bin/bash
#SBATCH --job-name=ffgs_022_sky
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_3g.71gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Runs ffgsplat's scripts/022_train_dl3dv_sky.sh: 019c's R4 setup (10 eval_seen
# scenes, 5 bounded / 5 unbounded; 500k points, grad accum 4, 10k steps, eval every
# 500; eval_unseen = the first 3 of the 13) + the sky sphere (SKY=true, default) and the fixed PE radius |mu| + 4 sigma
# (POS_RADIUS=sigma). One 3g.71gb slice, 24 h. Same torchrun wrapper as
# ffgsplat_019.slurm (1 rank here). Extra `key=value` args are OmegaConf overrides.
#   sbatch ffgsplat_022.slurm                 # sky
#   SKY=false sbatch ffgsplat_022.slurm       # matched no-sky run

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
GRAD_ACCUM=${GRAD_ACCUM:-$(( ${GRAD_ACCUM_TOTAL:-4} / NGPUS ))}
NUM_WORKERS=${NUM_WORKERS:-$(( SLURM_CPUS_PER_TASK / NGPUS - 4 ))}
LOAD_THREADS=$(( NUM_WORKERS < 16 ? NUM_WORKERS : 16 ))
echo "Job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname) at $(date), $NGPUS GPUs: $CUDA_VISIBLE_DEVICES, GRAD_ACCUM=$GRAD_ACCUM, $NUM_WORKERS workers per rank"
# Slurm's gres map can hand out MIG slices for a full nvidia_h200 request (job 1501 got two
# 1g.18gb slices of one GPU -> NCCL "Duplicate GPU"). REQUIRE_FULL_GPU=1 fails fast instead.
if [ "${REQUIRE_FULL_GPU:-0}" = 1 ] && [[ $CUDA_VISIBLE_DEVICES == *MIG-* ]]; then
    echo "ERROR: full GPUs requested but got MIG devices ($CUDA_VISIBLE_DEVICES); aborting" >&2
    exit 1
fi
echo "Repo commit: $(git -C $REPO rev-parse --short HEAD)"
echo "SKY=${SKY:-true} POS_RADIUS=${POS_RADIUS:-sigma}"
echo "HEAD_SKIP=${HEAD_SKIP:-concat} HEAD_HIDDEN=${HEAD_HIDDEN:-128} COLOR_RESIDUAL=${COLOR_RESIDUAL:-true} BKGD_MODE=${BKGD_MODE:-pixel}"
echo "VIEW_SAMPLING=${VIEW_SAMPLING:-knn} FRUSTUM_CULL=${FRUSTUM_CULL:-subset} CULL_MARGIN=${CULL_MARGIN:-0.05} NUM_STEPS=${NUM_STEPS:-10000} TRAIN_LIMIT=${TRAIN_LIMIT:-null} TRAIN_ON=${TRAIN_ON:-eval_seen} EVAL_EVERY=${EVAL_EVERY:-500} RESUME=${RESUME:-}"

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
        bash scripts/022_train_dl3dv_sky.sh \
            wandb.mode=$WANDB_MODE \
            data.train_num_workers=$NUM_WORKERS dl3dv.load_threads=$LOAD_THREADS \
            $*
"
rc=$?
echo "Finished at $(date) with exit code $rc"
exit $rc
