#!/bin/bash
#SBATCH --job-name=sonata_test
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_2g.35gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Sonata (pretrained PTv3) next to the ffgs venv WITHOUT touching it: its extra packages go to
# $WORK/.venvs/sonata_extra (pip --target --no-deps, on PYTHONPATH only for Sonata scripts),
# torch_scatter is a shim (GitHub/sonata_ffgs/shim, torch.segment_reduce). torch is printed
# before and after. Then GitHub/sonata_ffgs/test_sonata.py on one scene.
export WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
VENV=$WORK/.venvs/ffgs
T=$WORK/.venvs/sonata_extra
S=$WORK/GitHub/sonata_ffgs
CKPT=$WORK/experiments/ckpt_backup/031_1747/step_014999.pt
SCENE=${SCENE:-07d9f972}
echo "Job ${SLURM_JOB_ID} on $(hostname) at $(date); GPU $CUDA_VISIBLE_DEVICES"
apptainer exec --nv --bind /projects/hpc/radub "$IMAGE" bash -c "
    set -e
    source $VENV/bin/activate
    export PYTHONUNBUFFERED=1 HF_HOME=$WORK/.cache/huggingface OMP_NUM_THREADS=12
    python -c 'import torch, torchvision, numpy; print(\"BEFORE torch\", torch.__version__, \"tv\", torchvision.__version__, \"numpy\", numpy.__version__)'
    mkdir -p $T
    [ -d $T/spconv ] || pip install -q --target $T --no-deps spconv-cu126 cumm-cu126 pccm ccimport fire termcolor portalocker lark
    for m in timm addict huggingface_hub safetensors yaml; do
        python -c \"import \$m\" 2>/dev/null && echo \"have \$m\" || { echo \"installing \$m\"; pip install -q --target $T --no-deps \$( [ \$m = yaml ] && echo pyyaml || echo \$m ); }
    done
    export PYTHONPATH=$T:$S/shim:$WORK/GitHub/sonata:$WORK/.venvs/gsplat_examples_extra:$WORK/ffgsplat\${PYTHONPATH:+:\$PYTHONPATH}
    python -c 'import torch, numpy, spconv.pytorch as sp, spconv; print(\"WITH extras: torch\", torch.__version__, \"numpy\", numpy.__version__, \"spconv\", spconv.__version__)'
    cd $S
    python test_sonata.py --config_from $CKPT --scene $SCENE
    python -c 'import torch, torchvision, numpy; print(\"AFTER (venv only) torch\", torch.__version__, \"tv\", torchvision.__version__, \"numpy\", numpy.__version__)'
"
rc=$?
echo "Finished at $(date) with exit code $rc"
exit $rc
