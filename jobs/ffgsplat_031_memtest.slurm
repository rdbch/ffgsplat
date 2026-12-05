#!/bin/bash
#SBATCH --job-name=ffgs_031_mem
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=256G
#SBATCH --time=04:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Memory / speed test of the 031 config (jobs/ffgsplat_031_submit.sh: clean points, grid 0.01,
# offsets 3 vox, v2_trim, sigma sky) with cluster view sampling at VIEWS views per forward and
# AMP=none|bf16. One full H200, 4 lazily loaded training scenes at the full point budget
# (1M / 1.25M + sky), real 60k LR schedule, grad accum 2; trainer.memory_snapshot_steps=20 stops
# after 20 optimizer steps (40 forwards). Read mem_gib / mem_reserved_gib / step_time from the log.
#   VIEWS=16 AMP=none sbatch jobs/ffgsplat_031_memtest.slurm
export WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
VENV=$WORK/.venvs/ffgs
EXTRA=$WORK/.venvs/gsplat_examples_extra
REPO=$WORK/ffgsplat
VIEWS=${VIEWS:-16}
AMP=${AMP:-none}
TAG=v${VIEWS}_$( [ $AMP = none ] && echo fp32 || echo $AMP )
echo "Job $SLURM_JOB_ID on $(hostname) at $(date), $TAG, commit $(git -C $REPO rev-parse --short HEAD) (+ working tree)"
apptainer exec --nv --bind /projects/hpc/radub "$IMAGE" bash -c "
    source $VENV/bin/activate
    export PYTHONUNBUFFERED=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export PYTHONPATH=$EXTRA\${PYTHONPATH:+:\$PYTHONPATH}
    cd $REPO
    nvidia-smi -L
    rm -rf results/031_memtest_$TAG
    LAZY=true TRAIN_ON=train EVAL_UNSEEN_LIMIT=1 POINTS_BOUNDED=1000000 POINTS_UNBOUNDED=1250000 NUM_STEPS=60000 \
    GRAD_ACCUM=2 VIEW_SAMPLING=cluster \
    bash scripts/022_train_dl3dv_sky.sh \
        wandb.mode=disabled trainer.output_dir=results/031_memtest_$TAG \
        trainer.save_every=100000 trainer.eval_every=100000 \
        trainer.amp=$AMP trainer.memory_snapshot_steps=20 trainer.cuda_memory_fraction=0.95 \
        data.train_num_workers=16 dl3dv.load_threads=4 data.train_batch_size=$VIEWS \
        input.edgs_dir=$WORK/experiments/edgs_feat_dl3dv_sky_cplx_v2_trim/{scene} input.sigma_from=sky \
        input.point_mask_dir=$WORK/experiments/edgs_da3_check_t08-16/{scene} \
        trainer.point_grid_size=0.01 head.max_offset=0.03 || echo \"$TAG run failed\"
"
echo "Finished at $(date)"
