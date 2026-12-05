#!/bin/bash
#SBATCH --job-name=resplat_eval_ours_part
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# ReSplat (resplat-base-dl3dv-512x960-view8, refine 0..4) under the ffgsplat DL3DV protocol:
#   scenes  = ffgsplat eval_seen + eval_unseen (data/splits/dl3dv_133.json; 07d9f972 is skipped by the
#             loader, its images_4 are 480x270)
#   targets = every 8th COLMAP-registered frame sorted by name (ffgsplat test split)
#   context = CTX frames spread evenly over the remaining (input) frames, one forward (no windows)
#   index   = tools_local/make_ours_protocol_index.py (written by this job into $OUT)
# Images: same gaussian_splat/images_4 PNGs as ffgsplat; centre-cropped 540x960 -> 512x960 as in upstream eval.
#   Helper: sbatch [--gres=..] resplat_eval_ours_protocol_part.slurm CTX PART scene8,scene8,...  -> $BASE/part_PART/per_scene
set -e
export WORK=/projects/hpc/radub
REPO=$WORK/GitHub/resplat
CTX=${1:-32}; PART=$2; SCENES=$3; shift 3 || true
DATA=$WORK/datasets/dl3dv_resplat_960p
BASE=$WORK/experiments/resplat/ours_protocol_ctx${CTX}; OUT=$BASE/part_$PART
SUB=$OUT/data/test
echo "Job $SLURM_JOB_ID on $(hostname) at $(date), ctx $CTX"
if [ -d $OUT/per_scene ]; then echo "$OUT/per_scene exists, refusing to overwrite"; exit 1; fi
mkdir -p $SUB

cp $BASE/index_ctx${CTX}.json $OUT/index_ctx${CTX}.json
python3 - <<PY
import json, os
idx = json.load(open("$DATA/test/index.json"))
want = {k for k in json.load(open("$OUT/index_ctx${CTX}.json")) if k[:8] in "$SCENES".split(",")}
sub = {k: v for k, v in idx.items() if k in want}
for c in set(sub.values()):
    if not os.path.lexists("$SUB/" + c):
        os.symlink("$DATA/test/" + c, "$SUB/" + c)
json.dump(sub, open("$SUB/index.json", "w"))
print(f"{len(sub)} scenes in {len(set(sub.values()))} chunks")
PY

apptainer exec --nv --bind $WORK $WORK/images/ffgsplat.sif bash -c "
  set -e
  source $WORK/.venvs/resplat/bin/activate
  export TORCH_HOME=$WORK/cache_dir/torch
  cd $REPO
  python -m src.main +experiment=dl3dv \
    mode=test \
    wandb.mode=disabled \
    output_dir=$OUT \
    dataset.roots=[$OUT/data] \
    dataset.test_chunk_interval=1 \
    dataset/view_sampler=evaluation \
    dataset.view_sampler.num_context_views=$CTX \
    dataset.view_sampler.index_path=$OUT/index_ctx${CTX}.json \
    dataset.pose_align_middle_view=true \
    dataset.image_shape=[512,960] \
    dataset.ori_image_shape=[540,960] \
    model.encoder.num_refine=4 \
    checkpointing.pretrained_model=pretrained/resplat-base-dl3dv-512x960-view8-8179ed87.pth \
    test.per_step_report=true \
    $*
"
echo "Finished at $(date)"
