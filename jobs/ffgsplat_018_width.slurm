#!/bin/bash
#SBATCH --job-name=ffgs_018_width
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_3g.71gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Backbone-width sweep on the 018 recipe, 5 bounded DL3DV training scenes (as job
# 769: eval_seen = these 5, eval_unseen = the 13), GRAD_ACCUM=2 (16 views per
# update), 5k steps, eval every 1000, 750k / 937.5k points, CUDA memory fraction 1.0
# (a MIG slice is not shared; 0.9 OOMs even A at 1M). Only the LitePT widths differ:
#   A  baseline       enc (36,72,144,252,504), dec (72,72,144,252), no decoder blocks  ~13M
#   B  wide decoder   dec (144,144,288,504), 1 conv block per decoder stage
#   C  2x everywhere  enc (72,144,288,504,1008) / heads x2, dec (144,144,288,504)
# Usage: VARIANT=A|B|C sbatch ffgsplat_018_width.slurm
#        VARIANT=C SMOKE=true sbatch --time=00:30:00 ffgsplat_018_width.slurm   # 40 steps + eval, no wandb (20 breaks OneCycleLR: 1-step warmup)
# Extra `key=value` args are forwarded as OmegaConf overrides.

export WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
VENV=$WORK/.venvs/ffgs
EXTRA=$WORK/.venvs/gsplat_examples_extra   # pycolmap fork (SceneManager), used by data/datasets/colmap.py
REPO=$WORK/ffgsplat

case "${VARIANT:-}" in
    A) MODEL="" ;;
    B) MODEL="model.dec_channels=[144,144,288,504] model.dec_depths=[1,1,1,1] model.dec_num_head=[8,8,16,28]" ;;
    C) MODEL="model.enc_channels=[72,144,288,504,1008] model.enc_num_head=[4,8,16,28,56] model.dec_channels=[144,144,288,504] model.dec_num_head=[8,8,16,28]" ;;
    *) echo "set VARIANT=A|B|C"; exit 1 ;;
esac

POINTS_BOUNDED=${POINTS_BOUNDED:-750000}       # 1M (the 018 default) does not fit B / C on a 3g slice
POINTS_UNBOUNDED=${POINTS_UNBOUNDED:-937500}   # same 1.25x ratio as 018; only the unbounded eval_unseen scenes
RUN_NAME=018w${VARIANT}_dl3dvbounded5_edgs$(( POINTS_BOUNDED / 1000 ))k_acc2_5000
EXTRA_ARGS="trainer.eval_every=1000 trainer.log_train_images_steps=250"
if [ "${SMOKE:-false}" = true ]; then
    RUN_NAME=${RUN_NAME}_smoke
    EXTRA_ARGS="trainer.num_steps=40 trainer.eval_every=40 wandb.mode=disabled"
    WANDB_MODE=disabled
fi

if [ -z "${WANDB_MODE:-}" ]; then
    if [ -n "${WANDB_API_KEY:-}" ] || grep -qs api.wandb.ai ~/.netrc; then WANDB_MODE=online; else WANDB_MODE=offline; fi
fi
echo "wandb mode: $WANDB_MODE"
echo "Job $SLURM_JOB_ID on $(hostname) at $(date), GPU: $CUDA_VISIBLE_DEVICES, variant $VARIANT, smoke ${SMOKE:-false}"
echo "Repo commit: $(git -C $REPO rev-parse --short HEAD)"
echo "Model overrides: ${MODEL:-none}"

apptainer exec --nv --bind /projects/hpc/radub "$IMAGE" bash -c "
    source $VENV/bin/activate
    export PYTHONUNBUFFERED=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export PYTHONPATH=$EXTRA\${PYTHONPATH:+:\$PYTHONPATH}
    export TRAIN_ENVIRONMENT=bounded TRAIN_LIMIT=5 NUM_STEPS=5000 GRAD_ACCUM=2
    export POINTS_BOUNDED=$POINTS_BOUNDED POINTS_UNBOUNDED=$POINTS_UNBOUNDED
    cd $REPO
    nvidia-smi -L
    bash scripts/018_train_dl3dv_edgs.sh \
        wandb.mode=$WANDB_MODE \
        data.train_num_workers=8 dl3dv.load_threads=8 \
        trainer.cuda_memory_fraction=1.0 \
        trainer.output_dir=results/$RUN_NAME wandb.name=$RUN_NAME \
        $EXTRA_ARGS $MODEL \
        $*
"
rc=$?
echo "Finished at $(date) with exit code $rc"
exit $rc
