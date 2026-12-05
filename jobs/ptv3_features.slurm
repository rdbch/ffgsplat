#!/bin/bash
#SBATCH --job-name=ptv3_feats
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_2g.35gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Pretrained PTv3 encoders (Sonata / Utonia) on one DL3DV scene: GitHub/sonata_ffgs/test_ptv3.py.
# Their extra packages live in $WORK/.venvs/sonata_extra (spconv, --target --no-deps; see
# jobs/sonata_install_test.slurm) + the torch_scatter shim; the ffgs venv / torch are untouched.
#   MODEL=utonia SCENE=07d9f972 sbatch ptv3_feat_test.slurm      (MODEL: sonata | utonia | utonia_small | utonia_tiny)
export WORK=/projects/hpc/radub
T=$WORK/.venvs/sonata_extra
S=$WORK/GitHub/sonata_ffgs
CKPT=$WORK/experiments/ckpt_backup/031_1747/step_014999.pt
MODEL=${MODEL:-utonia}
SCENE=${SCENE:-07d9f972}
echo "Job ${SLURM_JOB_ID} on $(hostname) at $(date); GPU $CUDA_VISIBLE_DEVICES; $MODEL on ${SCENES:-all eval scenes}"
apptainer exec --nv --bind /projects/hpc/radub $WORK/images/ffgsplat.sif bash -c "
    set -e
    source $WORK/.venvs/ffgs/bin/activate
    export PYTHONUNBUFFERED=1 HF_HOME=$WORK/.cache/huggingface OMP_NUM_THREADS=12 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export PYTHONPATH=$T:$S/shim:$WORK/GitHub/sonata:$WORK/GitHub/Utonia:$WORK/.venvs/gsplat_examples_extra:$WORK/ffgsplat\${PYTHONPATH:+:\$PYTHONPATH}
    cd $S
    python ptv3_features.py --config_from $CKPT --model $MODEL ${SCENES:+--scenes $SCENES} ${EXTRA_ARGS:-}
    python -c 'import torch, numpy; print(\"torch\", torch.__version__, \"numpy\", numpy.__version__)'
"
rc=$?
echo "Finished at $(date) with exit code $rc"
exit $rc
