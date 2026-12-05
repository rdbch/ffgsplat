#!/bin/bash
#SBATCH --job-name=diag_big_gaussians
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_2g.35gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Runs $WORK/apptainer/diag_big_gaussians.py on checkpoints (default: 016 input
# step 999 + 1999, 016 embed step 1999): eval PSNR in eval / train mode and where
# the big Gaussians are. Usage: sbatch diag_big_gaussians.slurm [ckpt.pt ...]

export WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
VENV=$WORK/.venvs/ffgs
EXTRA=$WORK/.venvs/gsplat_examples_extra   # pycolmap fork (SceneManager), used by data/datasets/colmap.py
REPO=$WORK/ffgsplat

echo "Job $SLURM_JOB_ID on $(hostname) at $(date), GPU: $CUDA_VISIBLE_DEVICES"
apptainer exec --nv --bind /projects/hpc/radub "$IMAGE" bash -c "
    source $VENV/bin/activate
    export PYTHONPATH=$EXTRA\${PYTHONPATH:+:\$PYTHONPATH}
    cd $REPO
    nvidia-smi -L
    python $WORK/apptainer/diag_big_gaussians.py ${*:-/projects/hpc/radub/ffgsplat/results/bonsai_edgs1000k_rgb+roma1+roma2+roma4+roma16_gs0.005_lr2e-3_muonmoonlight_off1.5vox_peinputF4p95_20000_aug_nomirror_ln_sh1from10000_tail0.01at0.1/ckpts/step_000999.pt /projects/hpc/radub/ffgsplat/results/bonsai_edgs1000k_rgb+roma1+roma2+roma4+roma16_gs0.005_lr2e-3_muonmoonlight_off1.5vox_peinputF4p95_20000_aug_nomirror_ln_sh1from10000_tail0.01at0.1/ckpts/step_001999.pt /projects/hpc/radub/ffgsplat/results/bonsai_edgs1000k_rgb+roma1+roma2+roma4+roma16_gs0.005_lr2e-3_muonmoonlight_off1.5vox_peembedF4p95_20000_aug_nomirror_ln_sh1from10000_tail0.01at0.1/ckpts/step_001999.pt}
"
rc=$?
echo "Finished at $(date) with exit code $rc"
exit $rc
