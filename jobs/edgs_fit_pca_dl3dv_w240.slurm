#!/bin/bash
#SBATCH --job-name=edgs_fit_pca_dl3dv_w240
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_2g.35gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err
# v2 (native-resolution features, see edgs_v2_bonsai.slurm): --feat_native --dino_stride 7
# (VGG on the 960 x 540 image, DINOv2 at 546 x 966 with patch stride 7). Otherwise as
# edgs_fit_pca_dl3dv.slurm (dl3dv140_basis.npz, 2240 images in 97 s on a full H200).
#
# One global PCA basis per RoMa feature block (VGG19 strides 1,2,4,8 + DINOv2 "16"),
# fitted on the TRAINING views (every 8th held out) of all 140 DL3DV benchmark scenes,
# 16 evenly spaced images per scene (~2240 images; Mip-NeRF's 1420 took ~3 min).
# w240 (033): wider blocks roma1=16, roma2=32, roma4=64, roma16=128 = 240 dims (was 8/16/32/48 = 104);
# variance kept per the v2 report: 91 % / 80 % / 74 % / 67 % (was 79 / 63 / 58 / 51 %). Same images,
# same fit settings as v2 (edgs_fit_pca_dl3dv_v2.slurm), only --dims changes.
# Output: $WORK/experiments/edgs_feat_dl3dv/pca/dl3dv140_native_s7_w240_basis.npz + .json (variance report)
# Extra args are forwarded to edgs_fit_pca.py, e.g. --max_images_per_scene 32
set -e
WORK=/projects/hpc/radub
EDGS=$WORK/ffgsplat/submodules/EDGS
DATA=$WORK/datasets/dl3dv
OUT=$WORK/experiments/edgs_feat_dl3dv/pca/dl3dv140_native_s7_w240_basis.npz
if [ -e "$OUT" ]; then echo "$OUT exists, not overwriting" >&2; exit 1; fi
mkdir -p "$(dirname $OUT)"

# same scene list as edgs_extract_ref_dl3dv.slurm
SCENE_ARGS=""
for d in $(ls -d $DATA/*/ | sort); do
    [ -d "$d/gaussian_splat/sparse/0" ] && SCENE_ARGS+=" ${d%/}/gaussian_splat:images_4"
done

apptainer exec --nv --bind $WORK $WORK/images/ffgsplat.sif bash -c "
  set -e
  source $WORK/.venvs/ffgs/bin/activate
  export TORCH_HOME=$WORK/cache_dir/torch HF_HOME=$WORK/cache_dir
  cd $EDGS
  python edgs_fit_pca.py -o $OUT \
      --scenes $SCENE_ARGS \
      --dims roma1=16,roma2=32,roma4=64,roma16=128 \
      --max_images_per_scene 16 \
      --roma_model outdoors --feat_native --dino_stride 7 $*
"
