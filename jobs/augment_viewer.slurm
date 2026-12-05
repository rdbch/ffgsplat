#!/bin/bash
#SBATCH --job-name=aug_viewer
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_2g.35gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err
# 037 augmentation viewer (scripts/037_augment_viewer.py, viser) on a GPU slice.
#   [PORT=8090] [CKPT=<ckpt>] sbatch augment_viewer.slurm      -> forward compute1:$PORT
# Default checkpoint: the newest of the 036k run (2279); config + ConvNeXt weights from it.
W=/projects/hpc/radub
PORT=${PORT:-8090}
CKPT=${CKPT:-$(ls -t $W/ffgsplat/results/036k_*dl3dv1k133*_60000/ckpts/*.pt | head -1)}
echo "Job $SLURM_JOB_ID on $(hostname) at $(date), GPU $CUDA_VISIBLE_DEVICES, port $PORT, ckpt $CKPT"
apptainer exec --nv --bind $W $W/images/ffgsplat.sif bash -c "
  source $W/.venvs/ffgs/bin/activate
  export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WORK=$W
  export PYTHONPATH=.:$W/.venvs/gsplat_examples_extra
  cd $W/ffgsplat
  python scripts/037_augment_viewer.py --config_from $CKPT --port $PORT
"
