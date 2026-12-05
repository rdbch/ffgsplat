#!/bin/bash
#SBATCH --job-name=edgs_init
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_2g.35gb:1
#SBATCH --time=04:00:00
#SBATCH --array=0-6
#SBATCH --output=/projects/hpc/radub/logs/%x_%A_%a.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%A_%a.err

# EDGS initialization (edgs_init_from_colmap.py) for the Mip-NeRF 360 scenes, one array task per scene.
# Hyperparameters follow EDGS full_eval.py (paper settings):
#   num_refs 180, nns_per_ref 3, matches_per_ref 25000, outdoor images_4 / indoor images_2,
#   RoMa "outdoors" for every scene (full_eval never overrides it).
# --holdout_test: init sees only the training views (every 8th sorted image held out,
#   same split as ffgsplat's colmap.py test_every=8).
# Output: $WORK/experiments/edgs_init/<scene>/point_cloud/iteration_0/point_cloud.ply (+ edgs_init.json)
# Usage: sbatch edgs_init_mipnerf.slurm          (all scenes)
#        sbatch --array=2 edgs_init_mipnerf.slurm (only garden)
set -e
WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
VENV=$WORK/.venvs/ffgs
EDGS=$WORK/ffgsplat/submodules/EDGS
DATA=$WORK/datasets/mipnerf
OUT_ROOT=$WORK/experiments/edgs_init

# "name image_folder"   (flowers/treehill: not downloaded)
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
OUT=$OUT_ROOT/$SCENE
if [ -e "$OUT/point_cloud/iteration_0/point_cloud.ply" ]; then
    echo "$OUT already has an init, not overwriting" >&2; exit 1
fi
mkdir -p "$OUT_ROOT" $WORK/cache_dir/torch

echo "[$SCENE] $IMAGES on $(hostname) at $(date)"
apptainer exec --nv --bind $WORK "$IMAGE" bash -c "
  set -e
  source $VENV/bin/activate
  export TORCH_HOME=$WORK/cache_dir/torch HF_HOME=$WORK/cache_dir
  cd $EDGS

  # download RoMa + DINOv2 weights once; the other array tasks wait on the lock
  flock $WORK/cache_dir/.roma_download.lock python -c 'from romatch import roma_outdoor; roma_outdoor(\"cpu\")'

  python edgs_init_from_colmap.py \
      -s $DATA/$SCENE \
      -o $OUT \
      --images $IMAGES \
      --holdout_test \
      --num_refs 180 \
      --nns_per_ref 3 \
      --matches_per_ref 25000 \
      --roma_model outdoors \
      --scaling_factor 0.001 \
      --proj_err_tolerance 0.01 \
      --final_scale_modifier 0.5 \
      --seed 228
"
echo "[$SCENE] finished at $(date)"
