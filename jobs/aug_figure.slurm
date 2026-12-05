#!/bin/bash
#SBATCH --job-name=aug_figure
#SBATCH --partition=main
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Example images for the 'Image augmentation' card (docs/200_informal_presentation.html), CPU only:
# $WORK/viewers/aug_figure/make_aug_figure.py [scene prefix] [ref frame] [target frame] -> JPEGs + meta.json there.
WORK=/projects/hpc/radub
apptainer exec --bind $WORK $WORK/images/ffgsplat.sif bash -c "
  source $WORK/.venvs/ffgs/bin/activate
  cd $WORK/viewers/aug_figure && python make_aug_figure.py $*"
