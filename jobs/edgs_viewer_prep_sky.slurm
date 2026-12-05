#!/bin/bash
#SBATCH --job-name=edgs_viewer_prep_sky
#SBATCH --partition=main
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --array=0-6
#SBATCH --output=/projects/hpc/radub/logs/%x_%A_%a.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%A_%a.err

# Packs $WORK/experiments/edgs_feat_sky/<scene> (EDGS points + sky points) into
# $WORK/viewers/edgs_features/data/<scene>_sky.bin for the Spark viewer (?scene=<scene>_sky):
# 2M scene points + all sky points, per-block PCA fitted on the scene points. CPU only.
# The existing data/<scene>.bin files are not touched.
# Usage: sbatch [--array=6] edgs_viewer_prep_sky.slurm [extra prep_viewer_data.py args]
set -e
WORK=/projects/hpc/radub
SCENES=(bicycle stump garden room counter kitchen bonsai)
SCENE=${SCENES[$SLURM_ARRAY_TASK_ID]}
VIEWER=$WORK/viewers/edgs_features
apptainer exec --bind $WORK $WORK/images/ffgsplat.sif bash -c "
  set -e
  source $WORK/.venvs/ffgs/bin/activate
  python $VIEWER/prep_viewer_data.py --scene_dir $WORK/experiments/edgs_feat_sky/$SCENE \
      --out $VIEWER/data/${SCENE}_sky.bin $*
"
