#!/bin/bash
#SBATCH --job-name=resplat_install
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_1g.18gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Separate venv for ReSplat ($WORK/GitHub/resplat), layered on ffgsplat.sif.
# - does NOT touch the ffgs venv (its gsplat is the user's edited copy; ReSplat wants gsplat 1.5.3)
# - torch/torchvision/numpy stay as in the image (2.11.0+cu128 / 0.26.0+cu128 / 1.26.4) via constraints
# - CUDA extensions (gsplat 1.5.3, pointops) built for sm_90 on a GPU node
# - pretrained 512x960 view8 weights -> $WORK/GitHub/resplat/pretrained/
set -e
export WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
VENV=$WORK/.venvs/resplat
REPO=$WORK/GitHub/resplat
echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"

apptainer exec --nv --bind $WORK $IMAGE bash -c "
  set -e
  [ -x $VENV/bin/python ] || python -m venv --system-site-packages $VENV
  source $VENV/bin/activate
  export TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=12 PIP_NO_CACHE_DIR=1
  python -c 'import torch, torchvision, numpy; print(\"before:\", torch.__version__, torchvision.__version__, numpy.__version__)'
  python - <<'PY' > /tmp/resplat_constraints.txt
import torch, torchvision, numpy
print(f'torch=={torch.__version__}'); print(f'torchvision=={torchvision.__version__}'); print(f'numpy=={numpy.__version__}')
PY
  cat /tmp/resplat_constraints.txt

  # requirements.txt minus opencv_python (conda cv2 breaks under --nv -> headless), numpy (pinned)
  grep -v -E '^(opencv_python|numpy)' $REPO/requirements.txt > /tmp/resplat_req.txt
  pip install -c /tmp/resplat_constraints.txt -r /tmp/resplat_req.txt opencv-python-headless

  pip install -c /tmp/resplat_constraints.txt --no-build-isolation \
      git+https://github.com/nerfstudio-project/gsplat.git@v1.5.3

  cd $REPO/src/model/encoder/pointops && pip install -c /tmp/resplat_constraints.txt --no-build-isolation .

  cd /tmp && python -c '
import torch, torchvision, numpy, gsplat, cv2, pytorch_lightning, hydra, lpips
from gsplat.cuda._backend import _C
print(\"after:\", torch.__version__, torchvision.__version__, numpy.__version__)
print(\"gsplat\", gsplat.__version__, gsplat.__file__, \"pl\", pytorch_lightning.__version__, \"cv2\", cv2.__version__)
import pointops; print(\"pointops ok\", pointops.__file__)
'
"

mkdir -p $REPO/pretrained
cd $REPO/pretrained
F=resplat-base-dl3dv-512x960-view8-8179ed87.pth
[ -f $F ] || wget -q https://huggingface.co/haofeixu/resplat/resolve/main/$F
sha256sum $F | cut -c1-8   # should print 8179ed87
echo "Finished at $(date)"
