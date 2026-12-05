#!/bin/bash
#SBATCH --job-name=edgs_fit_pca
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_1g.18gb:1
#SBATCH --time=02:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# One global PCA basis per RoMa feature block (VGG19 strides 1,2,4,8 + DINOv2 "16"),
# fitted on the TRAINING views (every 8th held out) of all 7 Mip-NeRF 360 scenes.
# Output: $WORK/experiments/edgs_feat/pca/mipnerf7_basis.npz + .json (variance report)
# Extra args are forwarded to edgs_fit_pca.py, e.g. --dims roma1=8,roma2=16,...
set -e
WORK=/projects/hpc/radub
EDGS=$WORK/ffgsplat/submodules/EDGS
DATA=$WORK/datasets/mipnerf
OUT=$WORK/experiments/edgs_feat/pca/mipnerf7_basis.npz
if [ -e "$OUT" ]; then echo "$OUT exists, not overwriting" >&2; exit 1; fi

apptainer exec --nv --bind $WORK $WORK/images/ffgsplat.sif bash -c "
  set -e
  source $WORK/.venvs/ffgs/bin/activate
  export TORCH_HOME=$WORK/cache_dir/torch HF_HOME=$WORK/cache_dir
  cd $EDGS
  python edgs_fit_pca.py -o $OUT \
      --scenes $DATA/bicycle:images_4 $DATA/stump:images_4 $DATA/garden:images_4 \
               $DATA/room:images_2 $DATA/counter:images_2 $DATA/kitchen:images_2 $DATA/bonsai:images_2 \
      --dims roma1=8,roma2=16,roma4=32,roma16=48 \
      --roma_model outdoors $*
"
