#!/bin/bash
#SBATCH --job-name=vinf034f_prep
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_3g.71gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Data for the 034f inference viewer ($WORK/viewers/infer_034f/prep_infer.py): run 034f (job 2083),
# the given checkpoints, all eval scenes (or SCENES="<hash prefixes>" for a shard).
#   STEPS="039999" EVAL_GROUPS="eval_seen" SCENES="07d9f972 ..." sbatch viewer_infer034f_prep.slurm
export WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
VENV=$WORK/.venvs/ffgs
EXTRA=$WORK/.venvs/gsplat_examples_extra
REPO=$WORK/ffgsplat
RUN=results/034f_cnxt_s12_lr0.1fz1000_uto_tiny_u1_upcg_bal384_dl3dv120_acc2x4_lr5.5e-4_60000
STEPS=${STEPS:-"039999"}
EVAL_GROUPS=${EVAL_GROUPS:-"eval_seen"}
SCENES=${SCENES:-}
echo "Job ${SLURM_JOB_ID} on $(hostname) at $(date); GPU $CUDA_VISIBLE_DEVICES; steps $STEPS; scenes ${SCENES:-all}"
apptainer exec --nv --bind /projects/hpc/radub "$IMAGE" bash -c "
    source $VENV/bin/activate
    export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export PYTHONPATH=.:$EXTRA\${PYTHONPATH:+:\$PYTHONPATH}
    cd $REPO
    python $WORK/viewers/infer_034f/prep_infer.py --run_dir $RUN --steps $STEPS --groups $EVAL_GROUPS ${SCENES:+--scenes $SCENES}
"
rc=$?
echo "Finished at $(date) with exit code $rc"
exit $rc
