#!/bin/bash
#SBATCH --job-name=ms_smoketest
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_3g.71gb:2
#SBATCH --time=00:45:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Smoke test of multi-scene training (wandb disabled; outputs deleted afterwards):
#  1. 007 single process, 30 steps, SH 1 on at step 10, eval + ckpt at 14 and 29
#  2. RESUME=latest on the finished run (should be a no-op)
#  3. resume from step 14 into another dir
#  4. 007 DDP x2, 40 steps, eval split over ranks (OneCycleLR needs >= ~30 steps)
#  5. 006 single scene, single process, 10 steps (old path)
#  6. 006 single scene, DDP x2, 10 steps (old DDP path)
# FROM=4 skips stages 1-3.
export WORK=/projects/hpc/radub
OUT=results/_ms_smoketest
RUN=results/indoor4_gs0.005_lr2e-3_30_aug_nomirror_ln_sh1from10
apptainer exec --nv --bind /projects/hpc/radub $WORK/images/ffgsplat.sif bash -c "
    source $WORK/.venvs/ffgs/bin/activate
    export PYTHONPATH=$WORK/.venvs/gsplat_examples_extra\${PYTHONPATH:+:\$PYTHONPATH}
    export ALL_GPUS=$CUDA_VISIBLE_DEVICES OMP_NUM_THREADS=1
    cd $WORK/ffgsplat
    DDP='torchrun --standalone --nproc_per_node=2 --no-python bash $WORK/jobs/ddp_rank.sh'
    Q='wandb.mode=disabled trainer.log_train_steps=1 trainer.log_eval_images=2 trainer.save_every=15'
    export CUDA_VISIBLE_DEVICES=\${ALL_GPUS%%,*}

    if [ ${FROM:-1} -le 1 ]; then
    echo '=== 1. multi-scene single process, 30 steps ==='
    NUM_STEPS=30 EVAL_EVERY=15 SH_DEGREE_INTERVAL=10 bash scripts/007_train_multiscene_indoor.sh \$Q || exit 1
    echo '=== 2. RESUME=latest on finished run ==='
    NUM_STEPS=30 EVAL_EVERY=15 SH_DEGREE_INTERVAL=10 RESUME=latest bash scripts/007_train_multiscene_indoor.sh \$Q || exit 2
    echo '=== 3. resume from step 14 ==='
    NUM_STEPS=30 EVAL_EVERY=15 SH_DEGREE_INTERVAL=10 RESUME=$RUN/ckpts/step_000014.pt bash scripts/007_train_multiscene_indoor.sh \$Q \
        trainer.output_dir=$OUT/resume || exit 3
    fi
    echo '=== 4. multi-scene DDP x2, 40 steps ==='
    export CUDA_VISIBLE_DEVICES=\$ALL_GPUS
    NUM_STEPS=40 EVAL_EVERY=20 \$DDP bash scripts/007_train_multiscene_indoor.sh \$Q trainer.output_dir=$OUT/ddp || exit 4
    echo '=== 5. single scene 006, single process, 10 steps ==='
    CUDA_VISIBLE_DEVICES=\${ALL_GPUS%%,*} bash scripts/006_train_augment_ln.sh \$Q trainer.num_steps=10 trainer.output_dir=$OUT/ss_single || exit 5
    echo '=== 6. single scene 006, DDP x2, 10 steps ==='
    \$DDP bash scripts/006_train_augment_ln.sh \$Q trainer.num_steps=10 data.train_num_workers=2 data.eval_num_workers=2 \
        trainer.output_dir=$OUT/ss_ddp || exit 6
"
echo "Finished at $(date) with exit code $?"
