#!/bin/bash
#SBATCH --job-name=vdist_prep
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_2g.35gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Data for the 029 distance viewer ($WORK/viewers/distance/prep_distance.py): runs 018 and 1016,
# steps 2k/6k/10k/20k/40k/60k, all 23 eval scenes (or SCENES="<hash prefixes>" for a shard).
#   SCENES="07d9f972 1de58be5" sbatch viewer_distance_prep.slurm
export WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
VENV=$WORK/.venvs/ffgs
EXTRA=$WORK/.venvs/gsplat_examples_extra
REPO=$WORK/ffgsplat
R018=results/dl3dv120_edgs1000k-1250k_v8_acc8_lr4e-4_muonmoonlight_off1.5vox_peinputF4p95noraw_maxs0.4_dp0.0_60000_augmild_ln_sh3every2000
R1016=results/022_sky4sig_peR4sig_skipconcat64_h128_rgbres_viewsknn_bkgdpixel_cullsubset0.05_dl3dv120_edgs1000k-1250k_v8_acc4_lr4e-4_muonmoonlight_off1.5vox_peinputF4noraw_maxs0.4_dp0.0_60000_augmild_ln_sh3every2000
STEPS=${STEPS:-"001999 005999 009999 019999 039999 059999"}
SCENES=${SCENES:-}
echo "Job ${SLURM_JOB_ID} on $(hostname) at $(date); GPU $CUDA_VISIBLE_DEVICES; scenes ${SCENES:-all}"
apptainer exec --nv --bind /projects/hpc/radub "$IMAGE" bash -c "
    source $VENV/bin/activate
    export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export PYTHONPATH=.:$EXTRA\${PYTHONPATH:+:\$PYTHONPATH}
    cd $REPO
    python $WORK/viewers/distance/prep_distance.py --runs 1016=$R1016 018=$R018 --steps $STEPS ${SCENES:+--scenes $SCENES}
"
rc=$?
echo "Finished at $(date) with exit code $rc"
exit $rc
