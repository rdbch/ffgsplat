#!/bin/bash
# Multi-scene LR x steps sweep (scripts/007), one 3g slice per run, SH degree 1
# switching on at step 10k. Submitted short/long alternating per LR; each 40k
# run is followed by a RESUME=latest job in case it hits the 24h limit (a
# no-op if it finished).
set -e
cd "$(dirname "$0")"
export SH_DEGREE_INTERVAL=10000
for LR in 2e-3 6e-3 1e-2; do
    LR=$LR NUM_STEPS=20000 sbatch --job-name=ffgs_007_lr${LR}_20k ffgsplat_007.slurm
    JID=$(LR=$LR NUM_STEPS=40000 sbatch --parsable --job-name=ffgs_007_lr${LR}_40k ffgsplat_007.slurm)
    echo "Submitted batch job $JID"
    LR=$LR NUM_STEPS=40000 RESUME=latest sbatch --dependency=afterany:$JID \
        --job-name=ffgs_007_lr${LR}_40k_resume ffgsplat_007.slurm
done
squeue -u "$USER"
