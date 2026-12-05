#!/bin/bash
# DL3DV-1K points for one scene, inside the container (called by process_scenes.slurm):
#   1. undistorted temp copy, benchmark layout (export_undist.py)          -> $UND/<h>/gaussian_splat
#   2. DA3MONO-LARGE depth (scripts/da3_mono_depth_dl3dv.py)               -> $UND/<h>/gaussian_splat/da3mono (temp)
#   3. delentropy maps k32 s4 (scripts/021_complexity_maps.py)             -> $UND/<h>/gaussian_splat/delentropy_k32s4_4 (temp)
#   4. EDGS slim (edgs_extract_ref.py --no_features --slim_ply), v2_trim's
#      settings otherwise (180 refs, 3 nns, 25k matches, holdout 8, sky trim, RoMa coarse aspect) -> $EDGS_OUT/<h>
#   5. DA3 check t08-16, slim (scripts/da3_point_check.py --tol 0.08 --tol_out 0.16 --slim) -> $CHK/<h>
#   6. rm the temp copy; $EDGS_OUT/<h>/pipeline.json = step times + temp sizes
# Each step is skipped if its output exists (resumable). Usage: process_scene.sh <hash>
set -euo pipefail
h=$1
WORK=/projects/hpc/radub
SRC=${SRC:-$WORK/datasets/dl3dv_1k}; PKG=${PKG:-$WORK/datasets/dl3dv_1k_mm}   # other batches: env (submit_all.sh)
UND=${UND:-${SRC}_undist}   # temp copies next to the batch: dl3dv_<b>_undist
EDGS_OUT=${EDGS_OUT:-$WORK/experiments/edgs_1k_slim}
CHK=${CHK:-$WORK/experiments/edgs_1k_da3_check_t08-16}
GS=$UND/$h/gaussian_splat
REPO=$WORK/ffgsplat
[ -f $EDGS_OUT/$h/PIPELINE_DONE ] && { echo "$h: done"; exit 0; }
T=(); t() { T+=("\"$1\": $2"); }
s=$SECONDS; python -u $WORK/jobs/dl3dv1k_points/export_undist.py --src $SRC/$h --pkg $PKG/$h --out $UND --workers ${WORKERS:-12}; t undist $((SECONDS-s))
s=$SECONDS; (cd $REPO && python -u scripts/da3_mono_depth_dl3dv.py --root $UND --scenes $h); t da3 $((SECONDS-s))
s=$SECONDS; python -u $REPO/scripts/021_complexity_maps.py --scene_dir $GS --images images_4 --metric delentropy --kernel_size 32 --stride 4; t delentropy $((SECONDS-s))
TMP_MB=$(du -sm $UND/$h | cut -f1)
s=$SECONDS
if [ ! -f $EDGS_OUT/$h/features.npz ]; then
  (cd $REPO/submodules/EDGS && python -u edgs_extract_ref.py -s $GS -o $EDGS_OUT/$h --images images_4 --holdout_test \
      --num_refs 180 --nns_per_ref 3 --matches_per_ref 25000 --roma_model outdoors \
      --scaling_factor 0.001 --proj_err_tolerance 0.01 --final_scale_modifier 0.5 --seed 228 \
      --no_features --slim_ply \
      --sky --sky_sigma_k 4 --sky_points 200000 --sky_points_per_voxel 4 \
      --complexity_dir delentropy_k32s4_4 --roma_coarse aspect --sky_sigma_mode trim --sky_trim 0.0075)
fi
t edgs $((SECONDS-s))
s=$SECONDS
[ -f $CHK/$h/point_check.npz ] || (cd $REPO && python -u scripts/da3_point_check.py --scene $h --root $UND --edgs_dir $EDGS_OUT \
    --out_dir $CHK --tol 0.08 --tol_out 0.16 --slim)
t da3_check $((SECONDS-s))
rm -rf $UND/$h
OUT_MB=$(du -sm $EDGS_OUT/$h $CHK/$h | awk '{s+=$1} END {print s}')
IFS=,; echo "{\"scene\": \"$h\", \"seconds\": {${T[*]}}, \"temp_mb\": $TMP_MB, \"kept_mb\": $OUT_MB, \"host\": \"$(hostname)\", \"gpu\": \"${CUDA_VISIBLE_DEVICES:-}\"}" > $EDGS_OUT/$h/pipeline.json
unset IFS
touch $EDGS_OUT/$h/PIPELINE_DONE
echo "$h: done $(cat $EDGS_OUT/$h/pipeline.json)"
