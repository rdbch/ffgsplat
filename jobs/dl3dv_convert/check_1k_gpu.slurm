#!/bin/bash
#SBATCH --job-name=dl3dv1k_check_gpu
#SBATCH --partition=main
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%A_%a.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%A_%a.err
# GPU check of the DL3DV-1K packages (check_pkg.py --gpu): the trainer's own package reader
# (Trainer._image_pkg) + decode_jpeg(device=cuda) as Trainer._image_features, every frame, vs cv2.
# Shard = SHARD_BASE + array index of NSHARDS; submit one array per MIG slice type, e.g.
#   sbatch --gres=gpu:nvidia_h200_1g.18gb:1 --array=0-7 check_1k_gpu.slurm 14 0   # args = nshards, shard base
set -e
export WORK=/projects/hpc/radub
# Other batches: SRC=$WORK/datasets/dl3dv_2k OUT=$WORK/datasets/dl3dv_2k_mm sbatch ...
SRC=${SRC:-$WORK/datasets/dl3dv_1k}; OUT=${OUT:-$WORK/datasets/dl3dv_1k_mm}; LIST=$OUT/scenes_ok.txt
I=$(( ${2:-0} + SLURM_ARRAY_TASK_ID )); N=${1:-14}
echo "Job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname) at $(date): shard $I / $N, GPU $CUDA_VISIBLE_DEVICES"
apptainer exec --nv --bind $WORK $WORK/images/ffgsplat.sif bash -c "
  source $WORK/.venvs/ffgs/bin/activate
  export PYTHONPATH=$WORK/.venvs/gsplat_examples_extra\${PYTHONPATH:+:\$PYTHONPATH}
  cd $WORK/ffgsplat
  python -u $WORK/jobs/dl3dv_convert/check_pkg.py --root $SRC --pkg $OUT --gpu --skip_done --list $LIST --shard $I --nshards $N
"
echo "Finished at $(date)"
