#!/bin/bash
#SBATCH --job-name=ddp_smoketest
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_3g.71gb:2
#SBATCH --time=00:45:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# End-to-end check of the data-parallel trainer:
#  1. 2-rank DDP, 100 steps, wandb online, eval + checkpoint at 50 and 100
#  2. 2-rank resume from step 49 (wandb disabled, so the online run isn't overwritten)
#  3. single-process, 10 steps (old path), wandb disabled
export WORK=/projects/hpc/radub
OUT=results/_ddp_smoketest
echo "Job $SLURM_JOB_ID, GPUs: $CUDA_VISIBLE_DEVICES"

apptainer exec --nv --bind /projects/hpc/radub $WORK/images/ffgsplat.sif bash -c "
    source $WORK/.venvs/ffgs/bin/activate
    export PYTHONPATH=$WORK/.venvs/gsplat_examples_extra\${PYTHONPATH:+:\$PYTHONPATH}
    export ALL_GPUS=$CUDA_VISIBLE_DEVICES OMP_NUM_THREADS=1
    cd $WORK/ffgsplat
    COMMON='trainer.num_steps=100 trainer.eval_every=50 trainer.save_every=50 trainer.log_train_steps=5 optimizer.lr=4e-3 data.train_num_workers=2 data.eval_num_workers=2'
    DDP='torchrun --standalone --nproc_per_node=2 --no-python bash $WORK/jobs/ddp_rank.sh'

    echo '=== 1. DDP x2, 100 steps, wandb online ==='
    \$DDP bash scripts/006_train_augment_ln.sh \$COMMON wandb.mode=online \
        wandb.name=bonsai_ddp2_smoketest trainer.output_dir=$OUT/ddp || exit 1

    echo '=== 2. DDP x2, resume from step 49 ==='
    \$DDP bash scripts/006_train_augment_ln.sh \$COMMON wandb.mode=disabled \
        trainer.output_dir=$OUT/ddp_resume trainer.resume=$OUT/ddp/ckpts/step_000049.pt || exit 2

    echo '=== 3. single process, 10 steps ==='
    bash scripts/006_train_augment_ln.sh trainer.num_steps=10 trainer.log_train_steps=1 wandb.mode=disabled \
        trainer.output_dir=$OUT/single || exit 3
"
echo "Finished at $(date) with exit code $?"
