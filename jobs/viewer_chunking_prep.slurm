#!/bin/bash
#SBATCH --job-name=viewer_chunk_prep
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_3g.71gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Data for $WORK/viewers/chunking (prep_chunking.py): the 019c full checkpoint's eval
# input points of 1de58be5 (bounded) and 032dee9f (unbounded) + influence maps of 12
# query points each (gradients, inference only). Writes viewers/chunking/data/*.bin.
export WORK=/projects/hpc/radub
REPO=$WORK/ffgsplat
R019=$(ls -d $REPO/results/019_skipconcat64_h128_rgbres_viewsknn_bkgdpixel_cullsubset0.05_dl3dv120_* | head -1)
CKPT=${CKPT:-$(ls $R019/ckpts/step_*.pt | sort | tail -1)}
echo "Job $SLURM_JOB_ID on $(hostname) at $(date); ckpt $CKPT"
apptainer exec --nv --bind /projects/hpc/radub $WORK/images/ffgsplat.sif bash -c "
    source $WORK/.venvs/ffgs/bin/activate
    export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export PYTHONPATH=.:$WORK/.venvs/gsplat_examples_extra
    cd $REPO
    python $WORK/viewers/chunking/prep_chunking.py --ckpt $CKPT --scenes 1de58be5 032dee9f --queries 12 \
        trainer.cuda_memory_fraction=1.0 data.eval_num_workers=0
"
rc=$?; echo "Finished at $(date) with exit code $rc"; exit $rc
