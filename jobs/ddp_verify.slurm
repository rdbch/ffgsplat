#!/bin/bash
#SBATCH --job-name=ddp_verify
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_3g.71gb:2
#SBATCH --time=00:15:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Runs ddp_verify.py (3 real 006 train steps on 2 ranks) with the exact 006
# config: scripts/006_train_augment_ln.sh with `python -m core.train` swapped
# for the verify script.
export WORK=/projects/hpc/radub
sed -e 's|^cd .*||' -e "s|python -m core.train|python $WORK/jobs/ddp_verify.py|" \
    $WORK/ffgsplat/scripts/006_train_augment_ln.sh > $WORK/jobs/_ddp_verify_006.sh
apptainer exec --nv --bind /projects/hpc/radub $WORK/images/ffgsplat.sif bash -c "
    source $WORK/.venvs/ffgs/bin/activate
    export PYTHONPATH=$WORK/.venvs/gsplat_examples_extra\${PYTHONPATH:+:\$PYTHONPATH}
    export ALL_GPUS=$CUDA_VISIBLE_DEVICES OMP_NUM_THREADS=1
    cd $WORK/ffgsplat
    torchrun --standalone --nproc_per_node=2 --no-python bash $WORK/jobs/ddp_rank.sh \
        bash $WORK/jobs/_ddp_verify_006.sh wandb.mode=disabled optimizer.lr=4e-3 data.train_num_workers=2
"
