#!/bin/bash
# 037kb: 2372's recipe (037k: 037's changes + Muon on everything, DL3DV-1K 1099 train scenes, LR 4e-4,
# 20k steps, eval / save every 1000) with three changes:
#   1. Utonia-BASE (137.25M, checkpoint utonia.pth) instead of Utonia-small;
#   2. encoders' LR x 0.3 instead of x 0.1 (Utonia UTO_LR_MULT and ConvNeXt IMG_LR_MULT; 1.2e-4 after unfreezing);
#   3. 4 scenes per update (2 full H200 x grad accum 2, NCCL) instead of 2 (two 3g.71gb slices, gloo).
# 12 loader workers per rank (CPUS / NGPUS - 4), 256G.
# Run name prefix 037kb (JOB_TAG_OVERRIDE), not the FULL1K default 036k.
#
#   MODE=smoke bash jobs/ffgsplat_037kb_submit.sh   # 30-step memory smoke: 1 full H200, 120 scenes,
#                                                  # encoders trainable from step 10, no eval / saves / wandb
#   bash jobs/ffgsplat_037kb_submit.sh              # the real run (only after the smoke)
#   DRY=1 ... prints the run name and settings without submitting.
# Scene cache: key of backbone.name=utonia = hardlinked copy of the Utonia-small cache (identical files).
# Reminders: PERC_LAMBDA=0.5 is set here; MUON_EXTEND=1 is set here.
set -euo pipefail
COMMON=(UTONIA=base MUON_EXTEND=1 FULLRES=1 AUG_IMG=A PERC_LAMBDA=0.5 PERC_HALF=true PERC_BF16=true
        LR=4e-4 UTO_LR_MULT=0.3 IMG_LR_MULT=0.3 JOB_TAG_OVERRIDE=037kb)
if [ "${MODE:-run}" = smoke ]; then
    env "${COMMON[@]}" BENCH120=1 NGPUS=1 GRAD_ACCUM=1 CPUS=16 MEM=256G NUM_STEPS=30 UTO_FREEZE=10 IMG_FREEZE=10 \
        EVAL_EVERY=100000 SAVE_EVERY=100000 ABLATION_EVERY=0 TAG=smoke_mem TIME=2:00:00 \
        bash /projects/hpc/radub/jobs/ffgsplat_036_bal_submit.sh wandb.mode=disabled "$@"
else
    env "${COMMON[@]}" FULL1K=1 NGPUS=2 GRAD_ACCUM=2 CPUS=32 MEM=256G NUM_STEPS=20000 EVAL_EVERY=1000 SAVE_EVERY=1000 \
        bash /projects/hpc/radub/jobs/ffgsplat_036_bal_submit.sh "$@"
fi
