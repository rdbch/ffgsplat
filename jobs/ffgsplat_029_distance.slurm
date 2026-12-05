#!/bin/bash
#SBATCH --job-name=ffgs_029_dist
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_2g.35gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# 029: eval error by distance from the scene centre / camera (scripts/029_error_by_distance.py),
# inference only. Default: run 018 (the all-scenes model of the sync deck, W&B n9w7wldz) at
# steps 2k / 6k / 10k / 20k / 40k / 60k, all 13 eval_unseen + the 10 eval_seen scenes (control).
#   sbatch ffgsplat_029_distance.slurm
#   RUN=results/022_sky4sig_..._dl3dv120_... TAG=1016 sbatch ffgsplat_029_distance.slurm
#   STEPS="009999 059999" EVAL_GROUPS="eval_unseen" SCENES="07d9f972 26fd2335" sbatch ...

export WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
VENV=$WORK/.venvs/ffgs
EXTRA=$WORK/.venvs/gsplat_examples_extra
REPO=$WORK/ffgsplat
RUN=${RUN:-results/dl3dv120_edgs1000k-1250k_v8_acc8_lr4e-4_muonmoonlight_off1.5vox_peinputF4p95noraw_maxs0.4_dp0.0_60000_augmild_ln_sh3every2000}
STEPS=${STEPS:-"001999 005999 009999 019999 039999 059999"}
EVAL_GROUPS=${EVAL_GROUPS:-"eval_unseen eval_seen"}
SCENES=${SCENES:-}
TAG=${TAG:-018}
CKPTS=$(for s in $STEPS; do echo -n "$RUN/ckpts/step_$s.pt "; done)
echo "Job $SLURM_JOB_ID on $(hostname) at $(date); GPU $CUDA_VISIBLE_DEVICES"
echo "run $RUN; steps $STEPS; groups $EVAL_GROUPS; scenes ${SCENES:-all}; tag $TAG"

apptainer exec --nv --bind /projects/hpc/radub "$IMAGE" bash -c "
    source $VENV/bin/activate
    export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export PYTHONPATH=.:$EXTRA\${PYTHONPATH:+:\$PYTHONPATH}
    cd $REPO
    nvidia-smi -L
    python scripts/029_error_by_distance.py --ckpts $CKPTS --groups $EVAL_GROUPS ${SCENES:+--scenes $SCENES} \
        --out results/029_dist_$TAG.json trainer.cuda_memory_fraction=1.0 data.eval_num_workers=2
"
rc=$?
echo "Finished at $(date) with exit code $rc"
exit $rc
