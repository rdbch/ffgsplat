#!/bin/bash
#SBATCH --job-name=dl3dv_download
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_2g.35gb:1
#SBATCH --time=24:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Downloads the DL3DV-10K Benchmark (140 scenes): gaussian_splat/images_4 (960x540,
# undistorted) + gaussian_splat/sparse/0 (COLMAP poses) + transforms.json (--minimal), with
# $WORK/GitHub/DL3DV_Benchmark/download_parallel.py (dry run: download.py --dry_run). No GPU used; the slice is
# just the smallest allocation without the 1g 2h limit.
#
# Needs a Hugging Face token with access to DL3DV/DL3DV-10K-Benchmark in
# ~/.cache/huggingface/token (passed as HF_TOKEN_PATH; the image sets HF_HOME elsewhere).
#
#   DRY_RUN=1 sbatch dl3dv_download.slurm   # only list files per scene (check poses)
#   sbatch dl3dv_download.slurm             # download; rerun to resume (existing files are skipped)

export WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
VENV=$WORK/.venvs/ffgs
SCRIPT_DIR=$WORK/GitHub/DL3DV_Benchmark
ODIR=$WORK/datasets/dl3dv

EXTRA_ARGS=""
[ -n "${DRY_RUN:-}" ] && EXTRA_ARGS="--dry_run"

echo "Job $SLURM_JOB_ID on $(hostname) at $(date), dry run: ${DRY_RUN:-no}"

apptainer exec --bind /projects/hpc/radub "$IMAGE" bash -c "
    source $VENV/bin/activate
    # The image sets HF_HOME=\$WORK/cache_dir, so point at the login token explicitly.
    export HF_TOKEN_PATH=\$HOME/.cache/huggingface/token
    cd $SCRIPT_DIR
    if [ -n '$EXTRA_ARGS' ]; then
        python download.py --odir $ODIR --subset full --minimal --clean_cache $EXTRA_ARGS
    else
        python download_parallel.py --odir $ODIR --workers 16
    fi
"
status=$?
du -sh $ODIR
echo "Finished at $(date) with exit code $status"
