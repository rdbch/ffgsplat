#!/bin/bash
#SBATCH --job-name=cplx_maps
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_1g.18gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --array=0-6
#SBATCH --output=/projects/hpc/radub/logs/%x_%A_%a.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%A_%a.err

# Per-image delentropy maps (kernel 32, stride 4, "same" padding) for the Mip-NeRF scenes,
# on the image folders EDGS uses (ffgsplat/scripts/021_complexity_maps.py):
#   $WORK/datasets/mipnerf/<scene>/delentropy_k32s4_<factor>/<stem>.tif (float32) + meta.json
# (koalags' delentropy_<factor>/ maps, stride 8, are not touched). Existing maps are skipped.
# Usage: sbatch [--array=6] complexity_maps_mipnerf.slurm
set -e
WORK=/projects/hpc/radub
SCENES=(
    "bicycle images_4"
    "stump   images_4"
    "garden  images_4"
    "room    images_2"
    "counter images_2"
    "kitchen images_2"
    "bonsai  images_2"
)
read -r SCENE IMAGES <<< "${SCENES[$SLURM_ARRAY_TASK_ID]}"
echo "[$SCENE] $IMAGES on $(hostname) at $(date)"
apptainer exec --nv --bind $WORK $WORK/images/ffgsplat.sif bash -c "
  set -e
  source $WORK/.venvs/ffgs/bin/activate
  python $WORK/ffgsplat/scripts/021_complexity_maps.py --scene_dir $WORK/datasets/mipnerf/$SCENE \
      --images $IMAGES --metric delentropy --kernel_size 32 --stride 4
"
echo "[$SCENE] finished at $(date)"
