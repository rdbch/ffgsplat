#!/bin/bash
#SBATCH --job-name=scene_stats
#SBATCH --partition=main
#SBATCH --time=00:30:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err
export WORK=/projects/hpc/radub
apptainer exec --bind /projects/hpc/radub $WORK/images/ffgsplat.sif bash -c "
    source $WORK/.venvs/ffgs/bin/activate
    python $WORK/jobs/analysis/scene_stats.py"
