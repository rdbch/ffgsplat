#!/bin/bash
#SBATCH --job-name=cplx_maps_dl3dv
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_1g.18gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Per-image delentropy maps (kernel 32, stride 4, "same" padding, float32 TIFF) for the 133
# scenes of ffgsplat's DL3DV split (data/splits/dl3dv_133.json), on images_4 (960x540),
# one scene after the other in one container (ffgsplat/scripts/021_complexity_maps.py):
#   $WORK/datasets/dl3dv/<hash>/gaussian_splat/delentropy_k32s4_4/<stem>.tif + meta.json
# Existing maps are skipped, so it can simply be resubmitted after a time-out.
# Usage: sbatch complexity_maps_dl3dv.slurm
set -e
WORK=/projects/hpc/radub
SPLIT=$WORK/ffgsplat/data/splits/dl3dv_133.json
echo "on $(hostname) at $(date)"
apptainer exec --nv --bind $WORK $WORK/images/ffgsplat.sif bash -c "
  set -e
  source $WORK/.venvs/ffgs/bin/activate
  for SCENE in \$(python -c \"import json; print(' '.join(sorted(json.load(open('$SPLIT'))['environment'])))\"); do
    python $WORK/ffgsplat/scripts/021_complexity_maps.py --scene_dir $WORK/datasets/dl3dv/\$SCENE/gaussian_splat \
        --images images_4 --metric delentropy --kernel_size 32 --stride 4
  done
"
echo "finished at $(date)"
