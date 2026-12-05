#!/bin/bash
#SBATCH --job-name=edgs_feat_dl3dv_sky_cplx_v2_trim
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_2g.35gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --array=0-132%4
#SBATCH --output=/projects/hpc/radub/logs/%x_%A_%a.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%A_%a.err

# v2 of edgs_extract_ref_sky_cplx_dl3dv.slurm (job 874), as tried on bonsai (edgs_v2_bonsai.slurm,
# research log 024): RoMa coarse matching at the native aspect, 560 x 994 instead of a squashed
# 560 x 560 (--roma_coarse aspect; no refinement pass: the coarse flow is already at the 960 x 540
# image size), features at the image resolution (--feat_native: VGG on 960 x 540, DINOv2 at
# 546 x 966 with patch stride 7 = 77 x 137 tokens), PCA basis dl3dv140_native_s7_basis.npz
# (edgs_fit_pca_dl3dv_v2.slurm). Sky sphere from a trimmed fit (--sky_sigma_mode trim: the 0.75 %
# of points farthest from the median dropped before mean / std; far mis-triangulations inflated
# sigma 9x on 165f5af8). Train with input.pos_radius=sigma input.sigma_from=sky.
# Same scenes / task order / settings otherwise.
# Usage: sbatch --dependency=afterok:<pca job> edgs_extract_ref_sky_cplx_dl3dv_v2.slurm
#
# EDGS init + reference-view RoMa features + sky points + per-point complexity
# (edgs_extract_ref.py --sky --complexity_dir) for the 133 scenes of ffgsplat's DL3DV split
# (data/splits/dl3dv_133.json; task i = i-th hash in sorted order). Same settings as
# edgs_extract_ref_dl3dv.slurm (180 refs, 3 nns, 25k matches, holdout every 8th, outdoors,
# DL3DV basis), plus the sky (4 sigma, 200k lattice points, 4 points / voxel) and each row's
# reference-view delentropy (kernel 32, stride 4) from complexity_maps_dl3dv.slurm's maps.
# New output root (edgs_feat_dl3dv/ stays as it is):
#   $WORK/experiments/edgs_feat_dl3dv_sky_cplx/<hash>/{point_cloud/iteration_0/point_cloud.ply, features.npz, features_meta.json}
# ~5 min and ~2 GB per scene: ~11 GPU-hours, ~3 h wall at 4 at a time, ~280 GB.
# Usage: sbatch [--array=0-9] [--dependency=afterok:<maps job>] edgs_extract_ref_sky_cplx_dl3dv.slurm
set -e
WORK=/projects/hpc/radub
EDGS=$WORK/ffgsplat/submodules/EDGS
DATA=$WORK/datasets/dl3dv
OUT_ROOT=$WORK/experiments/edgs_feat_dl3dv_sky_cplx_v2_trim
BASIS=$WORK/experiments/edgs_feat_dl3dv/pca/dl3dv140_native_s7_basis.npz
SPLIT=$WORK/ffgsplat/data/splits/dl3dv_133.json
IMAGES=images_4

SCENES=($(python3 -c "import json; print(' '.join(sorted(json.load(open('$SPLIT'))['environment'])))"))
if [ "$SLURM_ARRAY_TASK_ID" -ge "${#SCENES[@]}" ]; then
    echo "task $SLURM_ARRAY_TASK_ID >= ${#SCENES[@]} scenes, nothing to do" >&2; exit 0
fi
SCENE=${SCENES[$SLURM_ARRAY_TASK_ID]}
SRC=$DATA/$SCENE/gaussian_splat
OUT=$OUT_ROOT/$SCENE
if [ -e "$OUT/features.npz" ]; then echo "$OUT already has features, not overwriting" >&2; exit 1; fi
if [ ! -e "$BASIS" ]; then echo "no PCA basis at $BASIS (edgs_fit_pca_dl3dv_v2.slurm)" >&2; exit 1; fi
if [ ! -e "$SRC/delentropy_k32s4_4/meta.json" ]; then echo "no complexity maps in $SRC/delentropy_k32s4_4 (complexity_maps_dl3dv.slurm)" >&2; exit 1; fi
mkdir -p "$OUT_ROOT"

echo "[$SLURM_ARRAY_TASK_ID/$SCENE] $IMAGES on $(hostname) at $(date)"
apptainer exec --nv --bind $WORK $WORK/images/ffgsplat.sif bash -c "
  set -e
  source $WORK/.venvs/ffgs/bin/activate
  export TORCH_HOME=$WORK/cache_dir/torch HF_HOME=$WORK/cache_dir
  cd $EDGS
  python edgs_extract_ref.py -s $SRC -o $OUT --images $IMAGES --holdout_test \
      --num_refs 180 --nns_per_ref 3 --matches_per_ref 25000 --roma_model outdoors \
      --scaling_factor 0.001 --proj_err_tolerance 0.01 --final_scale_modifier 0.5 \
      --seed 228 --pca_basis $BASIS \
      --sky --sky_sigma_k 4 --sky_points 200000 --sky_points_per_voxel 4 \
      --complexity_dir delentropy_k32s4_4 \
      --feat_native --dino_stride 7 --roma_coarse aspect --sky_sigma_mode trim --sky_trim 0.0075
"
echo "[$SLURM_ARRAY_TASK_ID/$SCENE] finished at $(date)"
