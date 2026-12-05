#!/bin/bash
#SBATCH --job-name=edgs_feat_sky_cplx_trim
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_3g.71gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --array=0-6
#SBATCH --output=/projects/hpc/radub/logs/%x_%A_%a.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%A_%a.err

# Trimmed variant (--sky_sigma_mode trim: 1 % farthest from the median dropped, then mean / std;
# the MAD variant left 15-37 % of the points outside 4 sigma on the outdoor scenes). Was the MAD variant: as edgs_extract_ref_sky_cplx_mipnerf.slurm (same points / features, the extraction
# is deterministic) but the sky sphere from a robust fit (--sky_sigma_mode mad: centre = per-axis
# median, sigma = sqrt(mean (1.4826 MAD)^2)) instead of mean / std, which far mis-triangulated
# points inflate. Train with input.pos_radius=sigma input.sigma_from=sky.
#
# EDGS init + reference-view RoMa features + sky points + per-point complexity
# (edgs_extract_ref.py --sky --complexity_dir): as edgs_extract_ref_sky_mipnerf.slurm, plus
# every row's reference-view delentropy (kernel 32, stride 4) at its ref_uv, from
# complexity_maps_mipnerf.slurm's maps ($WORK/datasets/mipnerf/<scene>/delentropy_k32s4_<factor>).
# New output root (edgs_feat/ and edgs_feat_sky/ stay as they are):
#   $WORK/experiments/edgs_feat_sky_cplx/<scene>/{point_cloud/iteration_0/point_cloud.ply, features.npz, features_meta.json}
# Usage: sbatch [--array=6] [--dependency=afterok:<maps job>] edgs_extract_ref_sky_cplx_mipnerf.slurm
set -e
WORK=/projects/hpc/radub
EDGS=$WORK/ffgsplat/submodules/EDGS
DATA=$WORK/datasets/mipnerf
OUT_ROOT=$WORK/experiments/edgs_feat_sky_cplx_trim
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
      --sky --sky_sigma_k 4 --sky_points 200000 --sky_points_per_voxel 4 \
      --complexity_dir delentropy_k32s4_${IMAGES#images_} \
      --sky_sigma_mode trim --sky_trim 0.01
"
echo "[$SCENE] finished at $(date)"
