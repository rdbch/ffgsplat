#!/bin/bash
#SBATCH --job-name=ffgs_039_test
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_2g.35gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# 039 checks (scripts/039_test_muon_extend.py) of optimizer.muon_extend with 037's config switched to
# Utonia-small (the model of the 1k-scene run 037k): groups with the flag off / on, one real optimizer
# step with every group trainable, polar-factor quality of the flattened conv kernels.
# Points capped and 8 views so it fits a 2g.35gb slice (the checks do not depend on the point count).
#   sbatch jobs/039_test_muon_extend.slurm
export WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
VENV=$WORK/.venvs/ffgs
EXTRA=$WORK/.venvs/gsplat_examples_extra
REPO=$WORK/ffgsplat
CKPT=${CKPT:-$REPO/results/037_lr-s2q0.5o3shN0.25off2_shNcap_offb0.08_opa0.25_knn_fwd0.005_nosky_ug0.04_fullres32_augA_perc0.5hbf16_cnxt_uto_tiny_bal384_dl3dv120_acc1x2_lr4e-4_20000/ckpts/step_019999.pt}
echo "Job $SLURM_JOB_ID on $(hostname) at $(date), commit $(git -C $REPO rev-parse --short HEAD) (+ working tree)"
apptainer exec --nv --bind /projects/hpc/radub "$IMAGE" bash -c "
    source $VENV/bin/activate
    export PYTHONUNBUFFERED=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export PYTHONPATH=$REPO:$EXTRA\${PYTHONPATH:+:\$PYTHONPATH}
    cd $REPO
    nvidia-smi -L
    python scripts/039_test_muon_extend.py --config_from $CKPT --max_points ${MAX_POINTS:-300000} \
        backbone.name=${BACKBONE:-utonia_small} data.train_batch_size=${VIEWS:-8} input.image_encoder_chunk=8
"
echo "Finished at $(date) with exit code $?"
