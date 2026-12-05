#!/bin/bash
#SBATCH --job-name=da3_mono_dl3dv
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_3g.71gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# DA3MONO-LARGE depth for every DL3DV scene: <scene>/gaussian_splat/da3mono/<stem>.tif (float32).
# Uses the DA3 already installed in the ffgs venv (job 1614: --no-deps, torch pinned); installs nothing.
# Resumable (existing maps skipped). Extra args go to the script, e.g. --scenes 07d9f972.
set -e
export WORK=/projects/hpc/radub
echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
apptainer exec --nv --bind $WORK $WORK/images/ffgsplat.sif bash -c "
  source $WORK/.venvs/ffgs/bin/activate
  export HF_HOME=$WORK/cache_dir/huggingface HF_HUB_OFFLINE=1 TORCH_HOME=$WORK/cache_dir/torch
  python -c 'import torch, torchvision; print(\"torch\", torch.__version__, \"tv\", torchvision.__version__, \"cuda\", torch.version.cuda)'
  cd $WORK/ffgsplat && python scripts/da3_mono_depth_dl3dv.py --root $WORK/datasets/dl3dv $*
"
echo "Finished at $(date)"
