#!/bin/bash
#SBATCH --job-name=edgs_v2_bonsai
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_3g.71gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# EDGS "v2" on bonsai (one-scene trial): matching and features at the image's resolution.
#   matching: RoMa coarse at 560 x 840 (bonsai's 3:2 aspect, instead of 560 x 560) + RoMa's
#             refinement pass at the native size (1040 x 1560, --roma_refine native), as
#             matcher.match does with upsample_preds (EDGS used the coarse flow only)
#   features: VGG roma1/2/4 on the native image (1039 x 1559), DINOv2 at the native aspect
#             (1036 x 1554, pos embed interpolated) with patch stride 7 (147 x 221 tokens)
#   PCA:      new basis on these features, 7 Mip-NeRF scenes x 60 training images (the old
#             mipnerf7_basis.npz was fitted on the 560 x 560 features)
# Everything else as edgs_extract_ref_sky_cplx_mipnerf.slurm (180 refs, 3 nns, 25k matches,
# sky 4 sigma, complexity). New outputs, nothing existing is overwritten:
#   $WORK/experiments/edgs_feat/pca/mipnerf7_native_s7_basis.{npz,json}
#   $WORK/experiments/edgs_feat_sky_cplx_v2/bonsai/
WORK=/projects/hpc/radub
EDGS=$WORK/ffgsplat/submodules/EDGS
DATA=$WORK/datasets/mipnerf
BASIS=$WORK/experiments/edgs_feat/pca/mipnerf7_native_s7_basis.npz
OUT=$WORK/experiments/edgs_feat_sky_cplx_v2/bonsai
FEAT="--feat_native --dino_stride 7"
if [ -e "$OUT/features.npz" ]; then echo "$OUT already has features, not overwriting" >&2; exit 1; fi
echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
apptainer exec --nv --bind $WORK $WORK/images/ffgsplat.sif bash -c "
  set -e
  source $WORK/.venvs/ffgs/bin/activate
  export PYTHONUNBUFFERED=1 TORCH_HOME=$WORK/cache_dir/torch HF_HOME=$WORK/cache_dir
  cd $EDGS
  nvidia-smi -L
  if [ ! -e $BASIS ]; then
    echo '== PCA basis'
    python edgs_fit_pca.py -o $BASIS \
        --scenes $DATA/bicycle:images_4 $DATA/stump:images_4 $DATA/garden:images_4 \
                 $DATA/room:images_2 $DATA/counter:images_2 $DATA/kitchen:images_2 $DATA/bonsai:images_2 \
        --dims roma1=8,roma2=16,roma4=32,roma16=48 --max_images_per_scene 60 \
        --roma_model outdoors $FEAT
  else
    echo '== PCA basis exists: $BASIS'
  fi
  echo '== extraction'
  mkdir -p $(dirname $OUT)
  python edgs_extract_ref.py -s $DATA/bonsai -o $OUT --images images_2 --holdout_test \
      --num_refs 180 --nns_per_ref 3 --matches_per_ref 25000 --roma_model outdoors \
      --scaling_factor 0.001 --proj_err_tolerance 0.01 --final_scale_modifier 0.5 \
      --seed 228 --pca_basis $BASIS $FEAT --roma_coarse aspect --roma_refine native \
      --sky --sky_sigma_k 4 --sky_points 200000 --sky_points_per_voxel 4 \
      --complexity_dir delentropy_k32s4_2
"
rc=$?; echo "Finished at $(date) with exit code $rc"; exit $rc
