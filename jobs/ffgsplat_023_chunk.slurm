#!/bin/bash
#SBATCH --job-name=ffgs_023_chunk
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_3g.71gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Chunked vs full forward (scripts/023_chunk_eval.py, models/chunking.py), inference
# only, on the 019c full checkpoint (newest; 1M / 1.25M points as in its eval):
# partition checks, noise floor (full x2), one chunk = everything, then cells of
# CELLS voxels x overlaps of OVERLAPS voxels: per-point parameter differences (by
# distance to the cell face), eval-view PSNR / SSIM / LPIPS vs GT and PSNR vs the full
# render, time, memory. One bounded + one unbounded eval_seen scene by default.
#   sbatch ffgsplat_023_chunk.slurm
#   CKPT=<path> SCENES="1de58be5 032dee9f" CELLS="256 512 1024" OVERLAPS="0 5 20 64 128" sbatch ...

export WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
VENV=$WORK/.venvs/ffgs
EXTRA=$WORK/.venvs/gsplat_examples_extra
REPO=$WORK/ffgsplat
R019=$(ls -d $REPO/results/019_skipconcat64_h128_rgbres_viewsknn_bkgdpixel_cullsubset0.05_dl3dv120_* | head -1)
CKPT=${CKPT:-$(ls $R019/ckpts/step_*.pt | sort | tail -1)}
SCENES=${SCENES:-"1de58be5 032dee9f"}
CELLS=${CELLS:-"256 512 1024"}
OVERLAPS=${OVERLAPS:-"0 5 20 64 128"}
TAG=${TAG:-$(basename $(dirname $(dirname $CKPT)) | cut -c1-4)_$(basename $CKPT .pt)}
echo "Job $SLURM_JOB_ID on $(hostname) at $(date); GPU $CUDA_VISIBLE_DEVICES"
echo "ckpt $CKPT; scenes $SCENES; cells $CELLS; overlaps $OVERLAPS"

apptainer exec --nv --bind /projects/hpc/radub "$IMAGE" bash -c "
    source $VENV/bin/activate
    export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export PYTHONPATH=.:$EXTRA\${PYTHONPATH:+:\$PYTHONPATH}
    cd $REPO
    nvidia-smi -L
    python scripts/023_chunk_eval.py --ckpt $CKPT --scenes $SCENES --cells $CELLS --overlaps $OVERLAPS \
        --out results/023_chunk_$TAG.json trainer.cuda_memory_fraction=1.0 data.eval_num_workers=2
"
rc=$?
echo "Finished at $(date) with exit code $rc"
exit $rc
