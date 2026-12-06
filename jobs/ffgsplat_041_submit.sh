#!/bin/bash
# 041: 040's recipe (run 2422: plain 6-level image encoder + geo_xattn fusion, Utonia-base x 0.3) with a
# spatial neck instead of the head MLP (all behind flags; defaults = the model before):
#   1. head.neck=utonia: ONE residual stream of width NECK_DIM from the fusion's query to the heads. The
#      cross-attention returns its state (no image projection 256->384, no [g | img] concat, no fusion
#      norms, no head MLP 768->512); attention blocks built from Utonia's own serialized patch attention
#      (RoPE) + MLP, WITHOUT convolution, 120 wide, from scratch (~1.29 M parameters) run on the fused points: L (local, patches of 1024 voxels) G (global: cells pooled
#      into tokens, all tokens attend, read back) L G L; the six output linears read LayerNorm(h).
#   2. head.rot_param=frame6: rotation as residuals on the input normal + a tangent (6 numbers).
#   3. head.offset_sigma_mult=4: offset bound = min(4 x the point's kNN spacing, the 036 bound).
# See docs/research_log.md, entry 041. Module checks first: sbatch jobs/check_041.slurm.
#
#   MODE=smoke bash jobs/ffgsplat_041_submit.sh   # 30-step memory smoke: 1 full H200 (SMOKE_NGPUS=2: two), 120 scenes,
#                                                # Utonia trainable from step 10, no eval / saves / wandb
#   bash jobs/ffgsplat_041_submit.sh              # the real run (only after the smoke; same layout as 2422)
#   DRY=1 ... prints the run name and settings without submitting.
# Switches (defaults): NECK_DIM=288 (stream width; / XATTN_HEADS=8), NECK_WIDTH=120 + NECK_HEADS=4 (the neck's
#   blocks; width / heads must be a multiple of 6), NECK_CONV=false (true = Utonia's full Block with the 3^3 conv),
#   NECK_STAGES=3, NECK_LOCAL_DEPTH=2, NECK_GLOBAL_DEPTH=2 (0 = no G stages), NECK_GRID = UTONIA_GRID (0.04: the
#   neck works on Utonia's voxel size; 0.01 = finer, ~4x the neck's rows / memory), NECK_GLOBAL_STRIDE = 0.32 /
#   NECK_GRID (8: the G cells stay 0.32),
#   NECK_PATCH=1024, NECK_POOL=max, ROT_PARAM=frame6 (quat = free quaternion), OFFSET_SIGMA=4 (0 = off),
#   IMG_BF16=1 (image encoder in bf16; 0 = fp32 as 2470).
# Reminders: PERC_LAMBDA (default 0.5; e.g. PERC_LAMBDA=0.2) and MUON_EXTEND=1 are set here.
set -euo pipefail
DIM=${NECK_DIM:-288}
XHEADS=${XATTN_HEADS:-8}          # heads of the fusion's cross-attention (stream width $DIM)
WIDTH=${NECK_WIDTH:-120}           # width of the neck's blocks (Linear in / out around the neck)
HEADS=${NECK_HEADS:-4}             # WIDTH / HEADS must be a multiple of 6 (RoPE): 120 / 4, 144 / 8, 288 / 8
CONV=${NECK_CONV:-false}           # false: attention + MLP blocks, no convolution (~1.29 M neck at 120 / 4)
GRID=${NECK_GRID:-${UTONIA_GRID:-0.04}}   # the same voxel size as the Utonia backbone (backbone.grid_size)
STRIDE=${NECK_GLOBAL_STRIDE:-$(awk "BEGIN {printf \"%d\", 0.32 / $GRID + 0.5}")}   # G cells of 0.32
# RoPE: 0.3 rad per voxel at the highest frequency.
ROPE_SCALE=${NECK_ROPE_SCALE:-$(awk "BEGIN {print 0.3 / $GRID}")}
COMMON=(UTONIA=${UTONIA:-base} MUON_EXTEND=1 FULLRES=0 AUG_IMG=A PERC_LAMBDA=${PERC_LAMBDA:-0.5} PERC_HALF=true PERC_BF16=true
        LR=4e-4 UTO_LR_MULT=0.3 JOB_TAG_OVERRIDE=041)
ARGS041=(input.image_encoder_arch=plain input.image_stream_fusion=geo_xattn
         input.image_stream_xattn_dim=$DIM input.image_stream_xattn_heads=$XHEADS
         input.image_stream_xattn_layers=${XATTN_LAYERS:-2} input.image_stream_xattn_self_layers=${XATTN_SELF:-0}
         head.hidden_dim=0 head.neck=utonia head.neck_conv=$CONV head.neck_dim=$WIDTH head.neck_heads=$HEADS head.neck_stages=${NECK_STAGES:-3}
         head.neck_local_depth=${NECK_LOCAL_DEPTH:-2} head.neck_global_depth=${NECK_GLOBAL_DEPTH:-2}
         head.neck_grid=$GRID head.neck_global_stride=$STRIDE
         head.neck_patch_size=${NECK_PATCH:-1024} head.neck_pool=${NECK_POOL:-max}
         head.neck_rope_scale=$ROPE_SCALE head.neck_global_rope_scale=${NECK_GLOBAL_ROPE_SCALE:-1.0}
         head.rot_param=${ROT_PARAM:-frame6} head.offset_sigma_mult=${OFFSET_SIGMA:-4})
# IMG_BF16=1 (default since 2026-12-05): the plain image encoder in bf16 (smokes 2488 / 2489: 4.13 -> 3.70 s
# per micro-batch, -9 GiB peak). Same model / weights / scene cache. IMG_BF16=0 = the encoder as in 2470 (fp32).
# torch.compile of the encoder is NOT used: NaN encoder gradients in training (smokes 2494 / 2495).
if [ "${IMG_BF16:-1}" = 1 ]; then
    ARGS041+=(input.image_encoder_bf16=true)
fi
# XATTN_BF16=1 (2026-12-05): the geo_xattn fusion blocks under bf16 autocast (default 0 = fp32).
if [ "${XATTN_BF16:-0}" = 1 ]; then
    ARGS041+=(input.image_stream_xattn_bf16=true)
fi
# NECK_BF16=1: the neck's blocks under bf16 autocast. UTO_BF16=1: Utonia + hypercolumn under bf16 autocast
# (sparse convs fp16). Both default 0 = fp32.
# FEAT_BF16=1: the per-point image features (encoder samples, the fusion's saved chunk inputs, their
# gradients) stored in bf16; needs IMG_BF16=1 XATTN_BF16=1. Default 0 = fp32.
if [ "${FEAT_BF16:-0}" = 1 ]; then
    ARGS041+=(input.image_stream_feat_bf16=true)
fi
if [ "${NECK_BF16:-0}" = 1 ]; then
    ARGS041+=(head.neck_bf16=true)
fi
if [ "${UTO_BF16:-0}" = 1 ]; then
    ARGS041+=(backbone.bf16=true)
fi
# SCHED=wsd (2026-12-05): warmup-stable-decay LR instead of OneCycle (core/lr_schedule.py): linear warmup over
# WARMUP_STEPS (1000) from 0.1x, peak held, DECAY_SHAPE (1-sqrt) decay over the last DECAY_FRAC (0.325) of
# NUM_STEPS to 0.01x (20k: constant 1k-13.5k, decay 13.5k-20k; 40k: constant until 27k); the Utonia groups ramp
# 0 -> 1 over ENC_RAMP (500) steps after their freeze (1000). SCHED=onecycle (default) = 2470's schedule.
if [ "${SCHED:-onecycle}" = wsd ]; then
    ARGS041+=(optimizer.schedule=wsd optimizer.warmup_steps=${WARMUP_STEPS:-1000} optimizer.decay_frac=${DECAY_FRAC:-0.325}
              optimizer.decay_shape=${DECAY_SHAPE:-1-sqrt} optimizer.encoder_ramp_steps=${ENC_RAMP:-500})
fi
echo "041: stream $DIM, neck width $WIDTH, heads $HEADS, conv $CONV, grid $GRID, global stride $STRIDE, rope scale $ROPE_SCALE; args: ${ARGS041[*]}"
if [ "${MODE:-run}" = smoke ]; then
    env "${COMMON[@]}" BENCH120=1 NGPUS=${SMOKE_NGPUS:-1} GRAD_ACCUM=1 CPUS=$((16 * ${SMOKE_NGPUS:-1})) MEM=256G NUM_STEPS=30 UTO_FREEZE=10 \
        EVAL_EVERY=100000 SAVE_EVERY=100000 ABLATION_EVERY=0 TAG=smoke_mem TIME=2:00:00 \
        bash /projects/hpc/radub/jobs/ffgsplat_036_bal_submit.sh wandb.mode=disabled "${ARGS041[@]}" "$@"
else
    # Overridable from the environment (the 2K config sets SPLIT_NAME and MEM; see jobs/ffgsplat_041_2k_submit.sh).
    env "${COMMON[@]}" FULL1K=1 NGPUS=${NGPUS:-2} GRAD_ACCUM=${GRAD_ACCUM:-2} CPUS=${CPUS:-32} MEM=${MEM:-256G} \
        NUM_STEPS=${NUM_STEPS:-20000} EVAL_EVERY=${EVAL_EVERY:-1000} SAVE_EVERY=${SAVE_EVERY:-1000} \
        bash /projects/hpc/radub/jobs/ffgsplat_036_bal_submit.sh "${ARGS041[@]}" "$@"
fi
