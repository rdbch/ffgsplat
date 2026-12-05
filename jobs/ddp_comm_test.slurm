#!/bin/bash
#SBATCH --job-name=ddp_comm_test
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_3g.71gb:2
#SBATCH --time=00:10:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Checks whether NCCL (and gloo) all-reduce works between MIG slices, and how
# fast, for a ~gradient-sized buffer. No training.
export WORK=/projects/hpc/radub
echo "GPUs: $CUDA_VISIBLE_DEVICES"
for BACKEND in gloo nccl; do
  echo "=== $BACKEND ==="
  timeout 180 apptainer exec --nv --bind /projects/hpc/radub $WORK/images/ffgsplat.sif bash -c "
    source $WORK/.venvs/ffgs/bin/activate
    export ALL_GPUS=$CUDA_VISIBLE_DEVICES BACKEND=$BACKEND NCCL_DEBUG=WARN
    torchrun --standalone --nproc_per_node=2 --no-python bash $WORK/jobs/ddp_rank.sh python $WORK/jobs/ddp_comm_test.py
  " || echo "$BACKEND FAILED (exit $?)"
done
