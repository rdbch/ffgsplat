#!/bin/bash
#SBATCH --job-name=scene_cache_034k
#SBATCH --partition=main
#SBATCH --cpus-per-task=96
#SBATCH --mem=400G
#SBATCH --time=4:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err
# Scene cache for the 034k config (jobs/ffgsplat_034k_submit.sh): 2083's arguments (= 034f) + the
# 034k data overrides, built on CPU in 96 processes (scripts/035_build_scene_cache.py).
W=/projects/hpc/radub
ARGS=$(cat $W/jobs/034k_cache_args.txt | tr '\n' ' ')
echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
apptainer exec --bind $W $W/images/ffgsplat.sif bash -c "
  source $W/.venvs/ffgs/bin/activate
  export PYTHONPATH=.:$W/.venvs/gsplat_examples_extra PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
  cd $W/ffgsplat
  python scripts/035_build_scene_cache.py $ARGS dl3dv.split_file=data/splits/dl3dv_1k133.json \
      dl3dv.cache_dir=$W/experiments/scene_cache dl3dv.cache_workers=96
"
echo "Finished at $(date) with exit code $?"
