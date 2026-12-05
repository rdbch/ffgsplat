#!/bin/bash
#SBATCH --job-name=ffgs_029_voxel
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_1g.18gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err
# 029: do points in the same voxel get the same embedding? (scripts/029_voxel_collapse.py), runs 018 and 1016.
export WORK=/projects/hpc/radub
R018=results/dl3dv120_edgs1000k-1250k_v8_acc8_lr4e-4_muonmoonlight_off1.5vox_peinputF4p95noraw_maxs0.4_dp0.0_60000_augmild_ln_sh3every2000
R1016=results/022_sky4sig_peR4sig_skipconcat64_h128_rgbres_viewsknn_bkgdpixel_cullsubset0.05_dl3dv120_edgs1000k-1250k_v8_acc4_lr4e-4_muonmoonlight_off1.5vox_peinputF4noraw_maxs0.4_dp0.0_60000_augmild_ln_sh3every2000
apptainer exec --nv --bind /projects/hpc/radub $WORK/images/ffgsplat.sif bash -c "
    source $WORK/.venvs/ffgs/bin/activate
    export PYTHONUNBUFFERED=1 PYTHONPATH=.:$WORK/.venvs/gsplat_examples_extra
    cd $WORK/ffgsplat
    for R in $R018 $R1016; do
        python scripts/029_voxel_collapse.py --ckpt \$R/ckpts/step_059999.pt --scenes 07d9f972 ef59aac4 trainer.cuda_memory_fraction=1.0 data.eval_num_workers=1
    done
"
