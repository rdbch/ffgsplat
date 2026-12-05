#!/bin/bash
#SBATCH --job-name=dl3dv_download
#SBATCH --partition=main
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# DL3DV-10K batch download (CPU only, no GPU): 960P images_4 + transforms.json, COLMAP sparse/0 only.
#   sbatch dl3dv_download.slurm [BATCH=1K] [WORKERS=8] [LIMIT=0]
# Output: $WORK/datasets/dl3dv_<batch>/<hash>/gaussian_splat/{images_4,transforms.json,sparse/0}, status.json, DONE.
# Resumable: rerun the same command, finished scenes are skipped.
set -e
BATCH=${1:-1K}; WORKERS=${2:-8}; LIMIT=${3:-0}
OUT=/projects/hpc/radub/datasets/dl3dv_$(echo $BATCH | tr A-Z a-z)
echo "Job $SLURM_JOB_ID on $(hostname) at $(date): batch $BATCH -> $OUT, workers $WORKERS, limit $LIMIT"
python3 -u /projects/hpc/radub/jobs/dl3dv_download/dl3dv_download.py --out $OUT --batch $BATCH --workers $WORKERS --limit $LIMIT
du -sh $OUT
echo "Finished at $(date)"
