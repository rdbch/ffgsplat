#!/bin/bash
#SBATCH --job-name=da3_point_check
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_1g.18gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# DA3 consistency check + clean PLY of EDGS points (scripts/da3_point_check.py), CPU-only work
# (a GPU slice only because jobs need one). Args: scene ids (prefixes); each is claimed by an
# atomic mkdir in $CLAIM_DIR if set, so several jobs can share one list. Extra script options
# via DA3_CHECK_ARGS (e.g. "--tol 0.2").
set -e
export WORK=/projects/hpc/radub
echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
apptainer exec --nv --bind $WORK $WORK/images/ffgsplat.sif bash -c "
  source $WORK/.venvs/ffgs/bin/activate
  export PYTHONPATH=$WORK/.venvs/gsplat_examples_extra\${PYTHONPATH:+:\$PYTHONPATH}
  cd $WORK/ffgsplat
  for s in $*; do
    if [ -n \"$CLAIM_DIR\" ]; then mkdir -p $CLAIM_DIR; mkdir $CLAIM_DIR/\$s 2>/dev/null || continue; fi
    python scripts/da3_point_check.py --scene \$s $DA3_CHECK_ARGS || echo \"FAILED \$s\"
  done
"
echo "Finished at $(date)"
