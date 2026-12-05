#!/bin/bash
#SBATCH --job-name=ffgs_029_ply
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_2g.35gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# 029: predicted Gaussians as 3DGS PLYs (scripts/029_export_ply.py), inference only: runs 018
# (n9w7wldz) and 1016 (uu1pmhjd) at steps 2k / 6k / 10k / 20k / 40k / 60k, all 13 eval_unseen +
# 10 eval_seen scenes -> $WORK/experiments/029_gaussians/<tag>/<group>/<scene>/step_*.ply (~80 GB).
#   sbatch ffgsplat_029_export.slurm
#   TAGS="1016" STEPS="059999" sbatch ffgsplat_029_export.slurm

export WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
VENV=$WORK/.venvs/ffgs
EXTRA=$WORK/.venvs/gsplat_examples_extra
REPO=$WORK/ffgsplat
declare -A RUNS=(
    [018]=results/dl3dv120_edgs1000k-1250k_v8_acc8_lr4e-4_muonmoonlight_off1.5vox_peinputF4p95noraw_maxs0.4_dp0.0_60000_augmild_ln_sh3every2000
    [1016]=results/022_sky4sig_peR4sig_skipconcat64_h128_rgbres_viewsknn_bkgdpixel_cullsubset0.05_dl3dv120_edgs1000k-1250k_v8_acc4_lr4e-4_muonmoonlight_off1.5vox_peinputF4noraw_maxs0.4_dp0.0_60000_augmild_ln_sh3every2000
)
TAGS=${TAGS:-"018 1016"}
STEPS=${STEPS:-"001999 005999 009999 019999 039999 059999"}
SCENES=${SCENES:-}   # hash prefixes (default: all 23 eval scenes)
echo "Job $SLURM_JOB_ID on $(hostname) at $(date); GPU $CUDA_VISIBLE_DEVICES; tags $TAGS; steps $STEPS; scenes ${SCENES:-all}"

rc=0
for TAG in $TAGS; do
    RUN=${RUNS[$TAG]}
    CKPTS=$(for s in $STEPS; do echo -n "$RUN/ckpts/step_$s.pt "; done)
    echo "== $TAG: $RUN"
    apptainer exec --nv --bind /projects/hpc/radub "$IMAGE" bash -c "
        source $VENV/bin/activate
        export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        export PYTHONPATH=.:$EXTRA\${PYTHONPATH:+:\$PYTHONPATH}
        cd $REPO
        python scripts/029_export_ply.py --ckpts $CKPTS --out_dir $WORK/experiments/029_gaussians/$TAG ${SCENES:+--scenes $SCENES} \
            trainer.cuda_memory_fraction=1.0 data.eval_num_workers=2
    " || rc=$?
done
echo "Finished at $(date) with exit code $rc"
exit $rc
