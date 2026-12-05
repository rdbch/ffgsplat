#!/bin/bash
#SBATCH --job-name=wandb_sync
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_1g.18gb:1
#SBATCH --time=00:30:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err
# Upload offline ffgsplat wandb runs to wandb.ai (needs a key in ~/.netrc).
# apptainer only exists on compute nodes, so submit it:
#   sbatch $WORK/jobs/wandb_sync.sh [run_dir ...]   (default: all offline runs)
WORK=/projects/hpc/radub
cd $WORK/ffgsplat
[ $# -eq 0 ] && set -- wandb/offline-run-*
apptainer exec --bind $WORK $WORK/images/ffgsplat.sif bash -c "source $WORK/.venvs/ffgs/bin/activate && wandb sync $*"
