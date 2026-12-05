#!/bin/bash
#SBATCH --job-name=knn_sref_032
#SBATCH --partition=main
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Per-point 3-NN reference scales for 032 (head.scale_ref=knn), all 133 DL3DV scenes, CPU only.
# The points are loaded with 031's config (from its checkpoint): same EDGS dir, clean mask, grid,
# augment-dependent outlier filter. Existing scenes are skipped (rerun to resume).
#   sbatch jobs/knn_scale_ref_032.slurm            # or SCENES="07d9f972 ..." for a subset
export WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
VENV=$WORK/.venvs/ffgs
EXTRA=$WORK/.venvs/gsplat_examples_extra
REPO=$WORK/ffgsplat
CKPT=$WORK/experiments/ckpt_backup/031_1747/step_014999.pt
OUT=$WORK/experiments/knn_scale_ref_032
SCENES=${SCENES:-}
echo "Job ${SLURM_JOB_ID} on $(hostname) at $(date); ${SLURM_CPUS_PER_TASK} CPUs; scenes ${SCENES:-all}"
apptainer exec --bind /projects/hpc/radub "$IMAGE" bash -c "
    source $VENV/bin/activate
    export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-12}
    export PYTHONPATH=.:$EXTRA\${PYTHONPATH:+:\$PYTHONPATH}
    cd $REPO
    python scripts/032_knn_scale_ref.py --config_from $CKPT --out_dir $OUT ${SCENES:+--scenes $SCENES} data.eval_num_workers=0
"
rc=$?
echo "Finished at $(date) with exit code $rc"
exit $rc
