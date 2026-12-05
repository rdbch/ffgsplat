#!/bin/bash
#SBATCH --job-name=edgs_feat_dl3dv
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_2g.35gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --array=0-139%4
#SBATCH --output=/projects/hpc/radub/logs/%x_%A_%a.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%A_%a.err
# EDGS init + reference-view RoMa features per point (edgs_extract_ref.py) for the
# 140 DL3DV benchmark scenes. Same settings as edgs_extract_ref_mipnerf.slurm
# (180 refs, 3 nns, 25k matches, holdout every 8th), projected with the DL3DV basis
# from edgs_fit_pca_dl3dv.slurm.
# Input:  $WORK/datasets/dl3dv/<hash>/gaussian_splat/{images_4 (960x540), sparse/0}
# Output: $WORK/experiments/edgs_feat_dl3dv/<hash>/{point_cloud/iteration_0/point_cloud.ply, features.npz, features_meta.json}
# Task i = i-th scene in sorted order (hashes are listed in the .out log).
# ~4 min and ~2 GB per scene on Mip-NeRF, so ~10 GPU-hours and ~280 GB in total.
# Usage: sbatch [--array=0-9] [--dependency=afterok:<pca job>] edgs_extract_ref_dl3dv.slurm
set -e
WORK=/projects/hpc/radub
EDGS=$WORK/ffgsplat/submodules/EDGS
DATA=$WORK/datasets/dl3dv
OUT_ROOT=$WORK/experiments/edgs_feat_dl3dv
BASIS=$OUT_ROOT/pca/dl3dv140_basis.npz
IMAGES=images_4

# only scene folders with a COLMAP model (skips benchmark-meta.csv etc.)
SCENES=()
for d in $(ls -d $DATA/*/ | sort); do
    [ -d "$d/gaussian_splat/sparse/0" ] && SCENES+=("$(basename $d)")
done
if [ "$SLURM_ARRAY_TASK_ID" -ge "${#SCENES[@]}" ]; then
    echo "task $SLURM_ARRAY_TASK_ID >= ${#SCENES[@]} scenes, nothing to do" >&2; exit 0
fi
SCENE=${SCENES[$SLURM_ARRAY_TASK_ID]}
SRC=$DATA/$SCENE/gaussian_splat
OUT=$OUT_ROOT/$SCENE
if [ -e "$OUT/features.npz" ]; then echo "$OUT already has features, not overwriting" >&2; exit 1; fi
if [ ! -e "$BASIS" ]; then echo "no PCA basis at $BASIS (run edgs_fit_pca_dl3dv.slurm first)" >&2; exit 1; fi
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
      --seed 228 --pca_basis $BASIS
"
echo "[$SLURM_ARRAY_TASK_ID/$SCENE] finished at $(date)"
