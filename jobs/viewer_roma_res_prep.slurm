#!/bin/bash
#SBATCH --job-name=viewer_roma_res_prep
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_2g.35gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Data for $WORK/viewers/roma_res (prep_roma_res.py): RoMa VGG / DINOv2 features of 3
# images at 4 input resolutions (560 x 560 as now, 560 at native aspect, native + DINO
# pos-embed interpolation, + DINO stride 7), PCA-to-RGB PNGs in viewers/roma_res/data.
# Inference only, a few seconds per image.
export WORK=/projects/hpc/radub
DL3DV=$WORK/datasets/dl3dv
echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
apptainer exec --nv --bind /projects/hpc/radub $WORK/images/ffgsplat.sif bash -c "
    source $WORK/.venvs/ffgs/bin/activate
    export PYTHONUNBUFFERED=1 TORCH_HOME=$WORK/cache_dir/torch HF_HOME=$WORK/cache_dir
    nvidia-smi -L
    python $WORK/viewers/roma_res/prep_roma_res.py --images \
        dl3dv_1de58be5=\$(ls -d $DL3DV/1de58be5*)/gaussian_splat/images_4/frame_00100.png \
        dl3dv_032dee9f=\$(ls -d $DL3DV/032dee9f*)/gaussian_splat/images_4/frame_00150.png \
        bonsai_x2=$WORK/datasets/mipnerf/bonsai/images_2/DSCF5565.JPG
"
rc=$?; echo "Finished at $(date) with exit code $rc"; exit $rc
