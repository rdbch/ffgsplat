#!/bin/bash
#SBATCH --job-name=speed_bench
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_3g.71gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=2:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err
# Speed benchmark of the training step (scripts/036_speed_bench.py) with the config of a checkpoint.
#   sbatch speed_bench_036.slurm <ckpt> [script args / key=value overrides]
W=/projects/hpc/radub
CKPT=$1; shift
echo "Job $SLURM_JOB_ID on $(hostname) at $(date), GPU $CUDA_VISIBLE_DEVICES"
apptainer exec --nv --bind $W $W/images/ffgsplat.sif bash -c "
  source $W/.venvs/ffgs/bin/activate
  export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
  export PYTHONPATH=.:$W/.venvs/gsplat_examples_extra
  cd $W/ffgsplat
  python scripts/036_speed_bench.py --config_from $CKPT --out $W/experiments/speed_bench/bench_\$SLURM_JOB_ID.json $* data.train_num_workers=8
"
echo "Finished at $(date) with exit code $?"
