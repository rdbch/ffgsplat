#!/bin/bash
# 040: 037kb's recipe with the image stream replaced (both behind flags; defaults = the model before):
#   1. input.image_encoder_arch=plain: six-level chain of 3x3 convs from scratch (/1 ... /32,
#      32/64/96/192/256/256 ch) instead of ConvNeXt stages 1-2 + the 038 stem (FULLRES=0);
#   2. input.image_stream_fusion=geo_xattn: per point, 6 level tokens (d 256) read by 2 cross-attention
#      + MLP blocks whose query is the point stream (Utonia + skip), output 384, instead of the image MLP.
# See docs/research_log.md, entry 040. Module checks: sbatch jobs/check_040.slurm.
#
#   MODE=smoke bash jobs/ffgsplat_040_submit.sh   # 30-step memory smoke: 1 full H200 (SMOKE_NGPUS=2: two), 120 scenes,
#                                                # Utonia trainable from step 10, no eval / saves / wandb
#   bash jobs/ffgsplat_040_submit.sh              # the real run (only after the smoke; same layout as 037kb)
#   DRY=1 ... prints the run name and settings without submitting.
# UTONIA=small for 037k's backbone. Reminders: PERC_LAMBDA=0.5 and MUON_EXTEND=1 are set here.
set -euo pipefail
COMMON=(UTONIA=${UTONIA:-base} MUON_EXTEND=1 FULLRES=0 AUG_IMG=A PERC_LAMBDA=0.5 PERC_HALF=true PERC_BF16=true
        LR=4e-4 UTO_LR_MULT=0.3 JOB_TAG_OVERRIDE=040)
ARGS040=(input.image_encoder_arch=plain input.image_stream_fusion=geo_xattn
         input.image_stream_xattn_dim=${XATTN_DIM:-256} input.image_stream_xattn_layers=${XATTN_LAYERS:-2}
         input.image_stream_xattn_self_layers=${XATTN_SELF:-0})
if [ "${MODE:-run}" = smoke ]; then
    env "${COMMON[@]}" BENCH120=1 NGPUS=${SMOKE_NGPUS:-1} GRAD_ACCUM=1 CPUS=$((16 * ${SMOKE_NGPUS:-1})) MEM=256G NUM_STEPS=30 UTO_FREEZE=10 \
        EVAL_EVERY=100000 SAVE_EVERY=100000 ABLATION_EVERY=0 TAG=smoke_mem TIME=2:00:00 \
        bash /projects/hpc/radub/jobs/ffgsplat_036_bal_submit.sh wandb.mode=disabled "${ARGS040[@]}" "$@"
else
    env "${COMMON[@]}" FULL1K=1 NGPUS=2 GRAD_ACCUM=2 CPUS=32 MEM=256G NUM_STEPS=20000 EVAL_EVERY=1000 SAVE_EVERY=1000 \
        bash /projects/hpc/radub/jobs/ffgsplat_036_bal_submit.sh "${ARGS040[@]}" "$@"
fi
