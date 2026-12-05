#!/bin/bash
#SBATCH --job-name=vinf036k_prep
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_2g.35gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Data for the 036k inference viewer ($WORK/viewers/infer_036k/prep_infer.py): run 036k (job 2279, 1099 scenes, 4 x H200),
# the given checkpoints, eval_unseen + eval_seen (or SCENES="<hash prefixes>" for a shard).
#   STEPS="046999" sbatch viewer_infer036k_prep.slurm
export WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
VENV=$WORK/.venvs/ffgs
EXTRA=$WORK/.venvs/gsplat_examples_extra
REPO=$WORK/ffgsplat
RUN=results/036k_lr-s2q0.5o3shN0.25off2_shNcap_offb0.08_opa0.25_knn_fwd0.005_nosky_ug0.04_cnxt_uto_tiny_bal384_dl3dv1k133_acc2x4_lr5.5e-4_60000
STEPS=${STEPS:-"046999"}
EVAL_GROUPS=${EVAL_GROUPS:-"eval_unseen eval_seen"}
SCENES=${SCENES:-}
echo "Job ${SLURM_JOB_ID} on $(hostname) at $(date); GPU $CUDA_VISIBLE_DEVICES; steps $STEPS; scenes ${SCENES:-all}"
apptainer exec --nv --bind /projects/hpc/radub "$IMAGE" bash -c "
    source $VENV/bin/activate
    export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export PYTHONPATH=.:$EXTRA\${PYTHONPATH:+:\$PYTHONPATH}
    cd $REPO
    python $WORK/viewers/infer_036k/prep_infer.py --run_dir $RUN --steps $STEPS --groups $EVAL_GROUPS ${SCENES:+--scenes $SCENES}
"
rc=$?
echo "Finished at $(date) with exit code $rc"
exit $rc
