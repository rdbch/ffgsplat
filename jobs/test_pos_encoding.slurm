#!/bin/bash
#SBATCH --job-name=test_pos_encoding
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_1g.18gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Runs $WORK/apptainer/test_pos_encoding.py (positional encoding checks: real
# point stats, augmentation consistency, model equivalence / forward-backward)
# inside the ffgsplat image + ffgs venv. Usage: sbatch test_pos_encoding.slurm [scene]

export WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
VENV=$WORK/.venvs/ffgs
EXTRA=$WORK/.venvs/gsplat_examples_extra   # pycolmap fork (SceneManager), used by data/datasets/colmap.py
REPO=$WORK/ffgsplat

echo "Job $SLURM_JOB_ID on $(hostname) at $(date), GPU: $CUDA_VISIBLE_DEVICES"
apptainer exec --nv --bind /projects/hpc/radub "$IMAGE" bash -c "
    source $VENV/bin/activate
    export PYTHONPATH=$EXTRA\${PYTHONPATH:+:\$PYTHONPATH}
    cd $REPO
    nvidia-smi -L
    python $WORK/apptainer/test_pos_encoding.py ${1:-bonsai}
"
rc=$?
echo "Finished at $(date) with exit code $rc"
exit $rc
