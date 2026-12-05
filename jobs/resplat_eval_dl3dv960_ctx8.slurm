#!/bin/bash
#SBATCH --job-name=resplat_eval_dl3dv960_ctx8
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_3g.71gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# ReSplat paper setting: DL3DV-Benchmark (140 scenes), 8 context / 8 target views,
# index assets/dl3dv_evaluation/dl3dv_start_0_distance_60_ctx_8v_tgt_8v.json, 540x960 -> center-crop 512x960,
# pretrained resplat-base-dl3dv-512x960-view8. Same command as scripts/dl3dv_view8_512x960_base_refine.sh
# except num_refine=4 (upstream ships 2) so one run gives steps 0..4, plus the local per_step_report patch:
#   $OUT/shard_K/per_scene/<scene>/{context,gt,step0,step4}/*.png, gaussians_{init,final}.ply, cameras.json, metrics.json
# Sharded: sbatch [--gres=...] resplat_eval_dl3dv960_ctx8.slurm <K> <N> [hydra overrides]
#   shard K of N takes chunk files i % N == K (symlinked into its own dataset root, no extra I/O).
# Report over all shards: python tools_local/per_scene_report.py $OUT
set -e
export WORK=/projects/hpc/radub
REPO=$WORK/GitHub/resplat
K=${1:-0}; N=${2:-1}; shift 2 || true
DATA=$WORK/datasets/dl3dv_resplat_960p
SH=$DATA/shards/n${N}_k${K}
OUT=$WORK/experiments/resplat/dl3dv960_ctx8_tgt8_refine4/shard_$K
echo "Job $SLURM_JOB_ID on $(hostname) at $(date), shard $K/$N"
if [ -d $OUT/per_scene ]; then echo "$OUT/per_scene exists, refusing to overwrite"; exit 1; fi

mkdir -p $SH/test
python3 - <<PY
import json, os
idx = json.load(open("$DATA/test/index.json"))
chunks = sorted(set(idx.values()))
mine = {c for i, c in enumerate(chunks) if i % $N == $K}
for c in mine:
    dst = "$SH/test/" + c
    if not os.path.lexists(dst):
        os.symlink("$DATA/test/" + c, dst)
sub = {k: v for k, v in idx.items() if v in mine}
json.dump(sub, open("$SH/test/index.json", "w"))
print(f"shard $K/$N: {len(mine)} chunks, {len(sub)} scenes")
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
    dataset.roots=[$SH] \
    dataset.test_chunk_interval=1 \
    dataset/view_sampler=evaluation \
    dataset.view_sampler.num_context_views=8 \
    dataset.view_sampler.index_path=assets/dl3dv_evaluation/dl3dv_start_0_distance_60_ctx_8v_tgt_8v.json \
    dataset.pose_align_middle_view=true \
    dataset.image_shape=[512,960] \
    dataset.ori_image_shape=[540,960] \
    model.encoder.num_refine=4 \
    checkpointing.pretrained_model=pretrained/resplat-base-dl3dv-512x960-view8-8179ed87.pth \
    test.per_step_report=true \
    $*
"
echo "Finished at $(date)"
