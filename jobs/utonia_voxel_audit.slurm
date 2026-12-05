#!/bin/bash
#SBATCH --job-name=utonia_voxel_audit
#SBATCH --partition=main
#SBATCH --cpus-per-task=64
#SBATCH --mem=192G
#SBATCH --time=02:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# CPU only. Per-scene Utonia voxel counts per encoder stage + radius tails of the 2K scene cache
# (the points 040 / 041 trained on), to find the scenes behind 041's OOM (job 2451).
#   sbatch jobs/utonia_voxel_audit.slurm [extra tyro args, e.g. --limit 20]
# -> experiments/utonia_voxel_audit/{scenes.jsonl,summary.json}
export WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
echo "Started at $(date) on $(hostname), $SLURM_CPUS_PER_TASK CPUs"
apptainer exec --bind /projects/hpc/radub $IMAGE bash -c "
  source $WORK/.venvs/ffgs/bin/activate
  cd $WORK/ffgsplat && python scripts/042_utonia_voxel_audit.py $*"
rc=$?
echo "Finished at $(date) with exit code $rc"
