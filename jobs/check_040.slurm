#!/bin/bash
#SBATCH --job-name=check_040
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_3g.71gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=0:30:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err
# (040) Module checks of the plain image encoder + geo_xattn fusion, then time / peak memory at
# 32 views 540x960 + 1M points (scripts/040_check_image_stream.py --bench). No data, no training.
set -e
export WORK=/projects/hpc/radub
echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
apptainer exec --nv --bind $WORK $WORK/images/ffgsplat.sif bash -c "
  source $WORK/.venvs/ffgs/bin/activate
  cd $WORK/ffgsplat && python scripts/040_check_image_stream.py --bench"
