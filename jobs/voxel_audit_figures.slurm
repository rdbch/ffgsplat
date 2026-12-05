#!/bin/bash
#SBATCH --job-name=voxel_audit_figures
#SBATCH --partition=main
#SBATCH --cpus-per-task=48
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# CPU only. Figures + COLMAP-vs-EDGS r95 for the Utonia voxel audit (scripts/043_voxel_audit_figures.py),
# then rebuilds experiments/utonia_voxel_audit/report.html with them.
export WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
echo "Started at $(date) on $(hostname), $SLURM_CPUS_PER_TASK CPUs"
apptainer exec --bind /projects/hpc/radub $IMAGE bash -c "
  source $WORK/.venvs/ffgs/bin/activate
  export PYTHONPATH=$WORK/.venvs/gsplat_examples_extra\${PYTHONPATH:+:\$PYTHONPATH}
  cd $WORK/ffgsplat && python scripts/043_voxel_audit_figures.py $* && python $WORK/experiments/utonia_voxel_audit/tools/make_report.py"
rc=$?
echo "Finished at $(date) with exit code $rc"
