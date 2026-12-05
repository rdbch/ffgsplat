#!/bin/bash
#SBATCH --job-name=edgs_viewer_prep
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_1g.18gb:1
#SBATCH --time=00:30:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Packs $WORK/experiments/edgs_feat/<scene> into $WORK/viewers/edgs_features/data/<scene>.bin
# (per-block scene PCA -> RGB) for the Spark browser viewer. CPU only; the GPU slice is
# just the cheapest way onto the compute node.
# Usage: sbatch edgs_viewer_prep.slurm <scene> [extra prep_viewer_data.py args, e.g. --max_points 1000000]
set -e
WORK=/projects/hpc/radub
SCENE=${1:?usage: sbatch edgs_viewer_prep.slurm <scene> [args]}
shift
VIEWER=$WORK/viewers/edgs_features
apptainer exec --bind $WORK $WORK/images/ffgsplat.sif bash -c "
  set -e
  source $WORK/.venvs/ffgs/bin/activate
  python $VIEWER/prep_viewer_data.py --scene_dir $WORK/experiments/edgs_feat/$SCENE \
      --out $VIEWER/data/$SCENE.bin $*
"
