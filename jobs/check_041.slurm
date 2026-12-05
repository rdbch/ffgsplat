#!/bin/bash
#SBATCH --job-name=check_041
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_3g.71gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=0:30:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err
# (041) Module checks of the spatial neck (Utonia blocks), the fusion's state mode, the frame6 rotation
# and the model with head.neck=utonia (flag off = the pre-041 model), then the neck's time / peak memory
# at 1.13 M points (scripts/041_check_neck.py --bench). Random inputs: no data, no training.
set -e
export WORK=/projects/hpc/radub
echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
apptainer exec --nv --bind $WORK $WORK/images/ffgsplat.sif bash -c "
  source $WORK/.venvs/ffgs/bin/activate
  export PYTHONPATH=$WORK/.venvs/gsplat_examples_extra\${PYTHONPATH:+:\$PYTHONPATH}
  cd $WORK/ffgsplat && python scripts/041_check_neck.py --bench"
