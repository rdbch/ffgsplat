#!/bin/bash
#SBATCH --job-name=edgs_refeat_dl3dv_w240
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_2g.35gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --array=0-22%4
#SBATCH --output=/projects/hpc/radub/logs/%x_%A_%a.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%A_%a.err
# 033: wider per-point RoMa features (240 dims, basis from edgs_fit_pca_dl3dv_w240.slurm) for the
# existing v2_trim extraction, WITHOUT redoing the matching (edgs_refeat_ref.py): same points,
# same reference view / pixel per row, only `feat` recomputed. Point masks, kNN and normals stay
# valid. Checks the old basis against the stored features on 50k rows (fails if they differ).
#   $WORK/experiments/edgs_feat_dl3dv_sky_cplx_v2_trim/<hash>  ->  .../edgs_feat_dl3dv_sky_cplx_v2_trim_w240/<hash>
#   (features.npz ~2.2 GB per scene + symlinks to the old PLY / cameras)
# Default: the 23 small-split scenes (task i = i-th prefix below). All 133 scenes:
#   sbatch --array=0-132%4 --export=ALL,ALL_SCENES=1 edgs_refeat_dl3dv_w240.slurm
# Train with input.edgs_dir=$WORK/experiments/edgs_feat_dl3dv_sky_cplx_v2_trim_w240/{scene}.
# Usage: sbatch [--dependency=afterok:<pca job>] edgs_refeat_dl3dv_w240.slurm
set -e
WORK=/projects/hpc/radub
EDGS=$WORK/ffgsplat/submodules/EDGS
SRC_ROOT=$WORK/experiments/edgs_feat_dl3dv_sky_cplx_v2_trim
OUT_ROOT=$WORK/experiments/edgs_feat_dl3dv_sky_cplx_v2_trim_w240
BASIS=$WORK/experiments/edgs_feat_dl3dv/pca/dl3dv140_native_s7_w240_basis.npz
SPLIT=$WORK/ffgsplat/data/splits/dl3dv_133.json

if [ -n "${ALL_SCENES:-}" ]; then
    SCENES=($(python3 -c "import json; print(' '.join(sorted(json.load(open('$SPLIT'))['environment'])))"))
else
    PREFIXES=(032dee9f 07d9f972 0a1b7c20 165f5af8 1de58be5 26fd2335 2beaca31 2f3e1c0f 3b7529dc 3bb3bb4d 3bb894d1
              5c3af581 6d81c5ab 7a9f9766 9fb0588f a401469c ba55c875 d3af8212 d904ae29 dafa9c7c e78f8ceb ef59aac4 ff592398)
    SCENES=()
    for p in "${PREFIXES[@]}"; do SCENES+=($(basename $(ls -d $SRC_ROOT/${p}*/))); done
fi
if [ "$SLURM_ARRAY_TASK_ID" -ge "${#SCENES[@]}" ]; then
    echo "task $SLURM_ARRAY_TASK_ID >= ${#SCENES[@]} scenes, nothing to do" >&2; exit 0
fi
SCENE=${SCENES[$SLURM_ARRAY_TASK_ID]}
if [ -e "$OUT_ROOT/$SCENE/features.npz" ]; then echo "$OUT_ROOT/$SCENE already has features, not overwriting" >&2; exit 0; fi
if [ ! -e "$BASIS" ]; then echo "no PCA basis at $BASIS (edgs_fit_pca_dl3dv_w240.slurm)" >&2; exit 1; fi
mkdir -p "$OUT_ROOT"

echo "[$SLURM_ARRAY_TASK_ID/$SCENE] on $(hostname) at $(date)"
apptainer exec --nv --bind $WORK $WORK/images/ffgsplat.sif bash -c "
  set -e
  source $WORK/.venvs/ffgs/bin/activate
  export TORCH_HOME=$WORK/cache_dir/torch HF_HOME=$WORK/cache_dir
  cd $EDGS
  python edgs_refeat_ref.py --src $SRC_ROOT/$SCENE -o $OUT_ROOT/$SCENE --pca_basis $BASIS
"
echo "[$SLURM_ARRAY_TASK_ID/$SCENE] finished at $(date)"
