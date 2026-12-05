#!/bin/bash
#SBATCH --job-name=ffgs_006_ddp
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_3g.71gb:4
#SBATCH --time=24:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Data-parallel version of ffgsplat_006.slurm: one torchrun rank per 3g slice,
# each rendering train_batch_size (8) views of its own augmented cloud, so the
# effective batch is 8 * NGPUS views. Defaults below (LR sqrt-scaled for 4x
# batch, eval every 500 steps, a train image every 125, own run name/output
# dir) come first; extra `key=value` args to sbatch
# override them, e.g.:
#   sbatch ffgsplat_006_ddp.slurm optimizer.lr=8e-3 trainer.num_steps=10000
#   sbatch --gres=gpu:nvidia_h200_3g.71gb:2 ffgsplat_006_ddp.slurm
#   sbatch ffgsplat_006_ddp.slurm trainer.dist_backend=gloo   # fallback (NCCL tested OK on MIG)

export WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
VENV=$WORK/.venvs/ffgs
EXTRA=$WORK/.venvs/gsplat_examples_extra   # pycolmap fork (SceneManager), used by data/datasets/colmap.py
REPO=$WORK/ffgsplat

if [ -z "${WANDB_MODE:-}" ]; then
    if [ -n "${WANDB_API_KEY:-}" ] || grep -qs api.wandb.ai ~/.netrc; then WANDB_MODE=online; else WANDB_MODE=offline; fi
fi
echo "wandb mode: $WANDB_MODE"

NGPUS=$(awk -F, '{print NF}' <<< "$CUDA_VISIBLE_DEVICES")
RUN_NAME=bonsai_gs0.005_lr4e-3_aug_nomirror_ln_ddp${NGPUS}
echo "Job $SLURM_JOB_ID on $(hostname) at $(date), $NGPUS GPUs: $CUDA_VISIBLE_DEVICES"
echo "Repo commit: $(git -C $REPO rev-parse --short HEAD)"

apptainer exec --nv --bind /projects/hpc/radub "$IMAGE" bash -c "
    source $VENV/bin/activate
    export PYTHONPATH=$EXTRA\${PYTHONPATH:+:\$PYTHONPATH}
    export ALL_GPUS=$CUDA_VISIBLE_DEVICES OMP_NUM_THREADS=1
    cd $REPO
    nvidia-smi -L
    torchrun --standalone --nproc_per_node=$NGPUS --no-python \
        bash $WORK/jobs/ddp_rank.sh \
        bash scripts/006_train_augment_ln.sh \
            wandb.mode=$WANDB_MODE \
            optimizer.lr=4e-3 \
            data.train_num_workers=2 data.eval_num_workers=2 \
            trainer.eval_every=500 trainer.log_train_images_steps=125 \
            wandb.name=$RUN_NAME trainer.output_dir=results/$RUN_NAME \
            $*
"
echo "Finished at $(date) with exit code $?"
