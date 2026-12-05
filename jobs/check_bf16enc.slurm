#!/bin/bash
#SBATCH --job-name=check_bf16enc
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_1g.18gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=0:20:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err
# input.image_encoder_bf16: numerical checks on random inputs (scripts/bf16enc_check.py): gather forward
# identical / map gradient vs fp32 truth, encoder fp32 vs bf16 features + gradients, and an indicative
# fwd+bwd time / memory bench of the encoder alone (8 views on a 1g slice). No data, no training.
set -e
export WORK=/projects/hpc/radub
echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
apptainer exec --nv --bind $WORK $WORK/images/ffgsplat.sif bash -c "
  source $WORK/.venvs/ffgs/bin/activate
  cd $WORK/ffgsplat && python scripts/bf16enc_check.py --views ${VIEWS:-8} --points ${POINTS:-100000}"
