#!/bin/bash
#SBATCH --job-name=check_image_source
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_1g.18gb:1
#SBATCH --time=00:20:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err
# data.image_source=pkg vs png on one 133 and one 1K scene (no training): tools/check_image_source.py
export WORK=/projects/hpc/radub
apptainer exec --nv --bind $WORK $WORK/images/ffgsplat.sif bash -c "
  source $WORK/.venvs/ffgs/bin/activate
  export PYTHONPATH=$WORK/.venvs/gsplat_examples_extra\${PYTHONPATH:+:\$PYTHONPATH}
  cd $WORK/ffgsplat && python -u $WORK/jobs/tools/check_image_source.py
"
