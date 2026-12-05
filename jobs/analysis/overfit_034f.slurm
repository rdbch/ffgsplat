#!/bin/bash
#SBATCH --job-name=ovf034f
#SBATCH --partition=main
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%A_%a.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%A_%a.err
# 034f overfitting analysis worker (ffgsplat/scripts/analysis/overfit_034f.py run). Start several on any
# GPU size; they share the 23 eval scenes through $OUT/claims. Analysis only (forward + per-scene TTO).
#   sbatch --gres=gpu:nvidia_h200_3g.71gb:1 jobs/analysis/overfit_034f.slurm
#   sbatch --gres=gpu:nvidia_h200_2g.35gb:1 --array=0-2 jobs/analysis/overfit_034f.slurm
export WORK=/projects/hpc/radub
echo "Job ${SLURM_JOB_ID} (${SLURM_ARRAY_TASK_ID:-}) on $(hostname) at $(date); GPU $CUDA_VISIBLE_DEVICES"
apptainer exec --nv --bind /projects/hpc/radub $WORK/images/ffgsplat.sif bash -c "
    source $WORK/.venvs/ffgs/bin/activate
    export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export PYTHONPATH=.:$WORK/.venvs/gsplat_examples_extra\${PYTHONPATH:+:\$PYTHONPATH}
    cd $WORK/ffgsplat
    python scripts/analysis/overfit_034f.py run ${ARGS:-}
"
rc=$?
echo "Finished at $(date) with exit code $rc"
exit $rc
