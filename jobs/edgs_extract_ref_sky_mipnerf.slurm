#!/bin/bash
#SBATCH --job-name=edgs_feat_sky
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_2g.35gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --array=0-6
#SBATCH --output=/projects/hpc/radub/logs/%x_%A_%a.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%A_%a.err

# EDGS init + reference-view RoMa features per point + sky points (edgs_extract_ref.py
# --sky): same settings as edgs_extract_ref_mipnerf.slurm (180 refs, 3 nns, 25k matches,
# holdout, global mipnerf7 basis), plus a sphere at 4 sigma of the valid points, 200k
# lattice points, voxel size for 4 points / voxel, frustum-culled to the training views,
# greedy minimum set of views, appended to the same PLY / features.npz with is_sky.
# New output root (edgs_feat/ stays as it is):
#   $WORK/experiments/edgs_feat_sky/<scene>/{point_cloud/iteration_0/point_cloud.ply, features.npz, features_meta.json}
# Usage: sbatch [--array=6] edgs_extract_ref_sky_mipnerf.slurm
set -e
WORK=/projects/hpc/radub
EDGS=$WORK/ffgsplat/submodules/EDGS
DATA=$WORK/datasets/mipnerf
OUT_ROOT=$WORK/experiments/edgs_feat_sky
BASIS=$WORK/experiments/edgs_feat/pca/mipnerf7_basis.npz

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
if [ -e "$OUT/features.npz" ]; then echo "$OUT already has features, not overwriting" >&2; exit 1; fi
if [ ! -e "$BASIS" ]; then echo "no PCA basis at $BASIS (run edgs_fit_pca.slurm first)" >&2; exit 1; fi

echo "[$SCENE] $IMAGES on $(hostname) at $(date)"
apptainer exec --nv --bind $WORK $WORK/images/ffgsplat.sif bash -c "
  set -e
  source $WORK/.venvs/ffgs/bin/activate
  export TORCH_HOME=$WORK/cache_dir/torch HF_HOME=$WORK/cache_dir
  cd $EDGS
  python edgs_extract_ref.py -s $DATA/$SCENE -o $OUT --images $IMAGES --holdout_test \
      --num_refs 180 --nns_per_ref 3 --matches_per_ref 25000 --roma_model outdoors \
      --scaling_factor 0.001 --proj_err_tolerance 0.01 --final_scale_modifier 0.5 \
      --seed 228 --pca_basis $BASIS \
      --sky --sky_sigma_k 4 --sky_points 200000 --sky_points_per_voxel 4
"
echo "[$SCENE] finished at $(date)"
