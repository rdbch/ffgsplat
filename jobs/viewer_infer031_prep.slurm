#!/bin/bash
#SBATCH --job-name=vinf031_prep
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_3g.71gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Data for the 031 inference viewer ($WORK/viewers/infer_031/prep_infer.py): run 031 (job 1747/1765),
# the given checkpoints, all eval scenes (or SCENES="<hash prefixes>" for a shard).
#   STEPS="009999 029999 049999 069999" SCENES="07d9f972 ..." sbatch viewer_infer031_prep.slurm
export WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
VENV=$WORK/.venvs/ffgs
EXTRA=$WORK/.venvs/gsplat_examples_extra
REPO=$WORK/ffgsplat
RUN=results/031_full_clean-t08-16_v2trim_sigmasky_grid0.01_off3vox_cluster32_opreg0.001_wu0.01_dl3dv120_edgs1000k-1250k_acc2x4_lr5.5e-4_muonmoonlight_200000
STEPS=${STEPS:-"009999 029999 049999 069999"}
SCENES=${SCENES:-}
echo "Job ${SLURM_JOB_ID} on $(hostname) at $(date); GPU $CUDA_VISIBLE_DEVICES; steps $STEPS; scenes ${SCENES:-all}"
apptainer exec --nv --bind /projects/hpc/radub "$IMAGE" bash -c "
    source $VENV/bin/activate
    export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export PYTHONPATH=.:$EXTRA\${PYTHONPATH:+:\$PYTHONPATH}
    cd $REPO
    python $WORK/viewers/infer_031/prep_infer.py --run_dir $RUN --steps $STEPS ${SCENES:+--scenes $SCENES}
"
rc=$?
echo "Finished at $(date) with exit code $rc"
exit $rc
