#!/bin/bash
#SBATCH --job-name=gsplat_ex_deps
#SBATCH --partition=main
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --gres=gpu:nvidia_h200_1g.18gb:1          # fused-ssim picks its CUDA arch from the visible GPU
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Extra deps for gsplat/examples/simple_trainer.py (needs a GPU so fused-ssim builds for sm_90).
set -e
IMAGE=/projects/hpc/radub/images/ffgsplat.sif
VENV=/projects/hpc/radub/.venvs/ffgs
EXTRA=/projects/hpc/radub/.venvs/gsplat_examples_extra   # pycolmap fork, kept off the main env

apptainer exec --nv --bind /projects/hpc/radub "$IMAGE" bash -c "
  set -e
  source $VENV/bin/activate
  export TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=8
  printf \"torch==2.11.0+cu128\ntorchvision==0.26.0+cu128\nnumpy==1.26.4\npycolmap==4.2.1\n\" > /tmp/pins.txt
  pip install --no-cache-dir -c /tmp/pins.txt tyro viser splines matplotlib tensorly \
      git+https://github.com/nerfstudio-project/nerfview@4538024fe0d15fd1a0e4d760f3695fc44ca72787
  pip install --no-cache-dir --no-build-isolation -c /tmp/pins.txt \
      git+https://github.com/rahul-goel/fused-ssim@328dc9836f513d00c4b5bc38fe30478b4435cbb5
  pip install --no-cache-dir --no-deps --target $EXTRA \
      git+https://github.com/rmbrualla/pycolmap@cc7ea4b7301720ac29287dbe450952511b32125e
  cd /tmp && python -c \"import torch, numpy, tyro, viser, nerfview, fused_ssim; print(\\\"ok | torch\\\", torch.__version__, \\\"| numpy\\\", numpy.__version__)\"
"
