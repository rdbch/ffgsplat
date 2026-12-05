#!/bin/bash
#SBATCH --job-name=dl3dv_convert_bench
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_1g.18gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Step 1 on one scene: undistort + JPEG blob + cams, then read/decode benchmark (CPU + GPU nvjpeg).
#   sbatch convert_one_bench.slurm [HASH] [QUALITY=95]
set -e
export WORK=/projects/hpc/radub
HASH=${1:-001dccbc1f78146a9f03861026613d8e73f39f372b545b26118e37a23c740d5f}; Q=${2:-95}
echo "Job $SLURM_JOB_ID on $(hostname) at $(date): $HASH q$Q"
apptainer exec --nv --bind $WORK $WORK/images/ffgsplat.sif bash -c "
  source $WORK/.venvs/ffgs/bin/activate
  python -u $WORK/jobs/dl3dv_convert/convert_scene.py --scene_dir $WORK/datasets/dl3dv_1k/$HASH \
    --out $WORK/datasets/dl3dv_1k_mm --quality $Q --workers 12 --bench
"
echo "Finished at $(date)"
