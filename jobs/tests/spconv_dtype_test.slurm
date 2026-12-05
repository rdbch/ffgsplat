#!/bin/bash
#SBATCH --job-name=spconv_dtype_test
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_1g.18gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# spconv bf16 / fp16 support and memory per point of LitePT-like convs (spconv_dtype_test.py).
WORK=/projects/hpc/radub
apptainer exec --nv --bind $WORK $WORK/images/ffgsplat.sif bash -c "
  source $WORK/.venvs/ffgs/bin/activate
  export PYTHONUNBUFFERED=1
  nvidia-smi -L
  python $WORK/jobs/tests/spconv_dtype_test.py --n 200000
"
echo "Finished at $(date) with exit code $?"
