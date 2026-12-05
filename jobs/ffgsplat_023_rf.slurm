#!/bin/bash
#SBATCH --job-name=ffgs_023_rf
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_3g.71gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Effective receptive field (scripts/023_receptive_field.py) for the chunk overlap:
# gradient of one query point's Gaussian w.r.t. every input point's features, as a
# function of distance. Inference only. Two checkpoints, same 4 eval_seen scenes
# (2 bounded: 1de58be5, 2beaca31; 2 unbounded: 032dee9f, 9fb0588f), 32 scene + 8 sky
# queries each:
#   1. 022 (sky + 4 sigma PE, 10 scenes, 500k points + sky), newest checkpoint;
#   2. 019c full (120 scenes, 1M / 1.25M points, no sky), newest checkpoint
#      (may not fit the slice at 1.25M: such scenes are reported as skipped).
# JSON results next to the log (results/023_rf_*.json).

export WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
VENV=$WORK/.venvs/ffgs
EXTRA=$WORK/.venvs/gsplat_examples_extra
REPO=$WORK/ffgsplat
R022=$(ls -d $REPO/results/022_sky4sig_*_10000_* | head -1)
R019=$(ls -d $REPO/results/019_skipconcat64_h128_rgbres_viewsknn_bkgdpixel_cullsubset0.05_dl3dv120_* | head -1)
C022=$(ls $R022/ckpts/step_*.pt | sort | tail -1)
C019=$(ls $R019/ckpts/step_*.pt | sort | tail -1)
echo "Job $SLURM_JOB_ID on $(hostname) at $(date); GPU $CUDA_VISIBLE_DEVICES"
echo "022: $C022"; echo "019c: $C019"

apptainer exec --nv --bind /projects/hpc/radub "$IMAGE" bash -c "
    source $VENV/bin/activate
    export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export PYTHONPATH=.:$EXTRA\${PYTHONPATH:+:\$PYTHONPATH}
    cd $REPO
    nvidia-smi -L
    for tag in 022 019c; do
        ckpt=\$( [ \$tag = 022 ] && echo $C022 || echo $C019 )
        echo \"==== \$tag\"
        python scripts/023_receptive_field.py --ckpt \$ckpt --scenes 1de58be5 2beaca31 032dee9f 9fb0588f \
            --queries 32 --sky_queries 8 --out results/023_rf_\$tag.json \
            trainer.cuda_memory_fraction=1.0 data.eval_num_workers=0
    done
"
rc=$?
echo "Finished at $(date) with exit code $rc"
exit $rc
