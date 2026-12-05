#!/bin/bash
# Rounds 3-6 of the 008 lr2e-3 run (each 20k steps from the previous round's
# final weights, LR schedule restarted). Each job waits for the previous one
# with afterok, so a failed round stops the chain (the rest stay pending with
# DependencyNeverSatisfied; scancel them).
set -e
cd "$(dirname "$0")"
DEP=""
for i in 2 3 4 5; do
    JID=$(sbatch --parsable ${DEP:+--dependency=afterok:$DEP} ffgsplat_008_cont$i.slurm)
    echo "Submitted ffgsplat_008_cont$i.slurm as $JID${DEP:+ (after $DEP)}"
    DEP=$JID
done
squeue -u "$USER"
