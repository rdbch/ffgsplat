#!/bin/bash
#SBATCH --job-name=voxel_stats
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_1g.18gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# scripts/voxel_stats.py over a list of scenes (args); with CLAIM_DIR set, several jobs share the
# list (each scene claimed by an atomic mkdir). Extra script options via VOXEL_ARGS.
set -e
export WORK=/projects/hpc/radub
echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
apptainer exec --nv --bind $WORK $WORK/images/ffgsplat.sif bash -c "
  source $WORK/.venvs/ffgs/bin/activate
  export PYTHONPATH=$WORK/.venvs/gsplat_examples_extra\${PYTHONPATH:+:\$PYTHONPATH}
  cd $WORK/ffgsplat
  for s in $*; do
    if [ -n \"$CLAIM_DIR\" ]; then mkdir -p $CLAIM_DIR; mkdir $CLAIM_DIR/\$s 2>/dev/null || continue; fi
    python scripts/voxel_stats.py --scene \$s $VOXEL_ARGS || echo \"FAILED \$s\"
  done
"
echo "Finished at $(date)"
