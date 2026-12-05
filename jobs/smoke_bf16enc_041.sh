#!/bin/bash
# bf16 image encoder (input.image_encoder_bf16): memory + time smoke on the 041 recipe (job 2470's model).
# Three 30-step smokes of `MODE=smoke jobs/ffgsplat_041_submit.sh` (1 full H200, 120 benchmark scenes,
# Utonia trainable from step 10, no eval / wandb), run ONE AFTER ANOTHER (--dependency=singleton, same
# job name) so they do not share CPUs / disk with each other:
#   A  fp32 encoder (= 2470 today)
#   B  input.image_encoder_bf16=true
#   C  B + input.image_encoder_channels_last=true
#   D  C + input.image_encoder_chunk=64 (64 views per checkpointed chunk instead of 32)
#   E  D + input.image_encoder_compile=true (torch.compile of the conv chain)
#   F  C + compile at chunk 32 (failed: NaN encoder gradients, 2494 / 2495; compile not used)
# IMG_BF16=0 below: the variants set the encoder flags themselves.
# All three: trainer.time_sections=true (per-section wall time, t_* in the log; CUDA synced, so a few %
# slower for all), trainer.log_train_steps=1 (a log line per step), dl3dv.max_radius_mult=5 (as 2470),
# own output dir results/smoke_bf16enc_<A|B|C> (each saves its step-29 checkpoint there; delete after).
#
#   bash jobs/smoke_bf16enc_041.sh              # submits A, B, C
#   VARIANTS="A B" bash jobs/smoke_bf16enc_041.sh
#   DRY=1 bash jobs/smoke_bf16enc_041.sh        # prints the settings, submits nothing
# Report: python3 jobs/smoke_bf16enc_041_report.py <jobA> <jobB> <jobC>
set -euo pipefail
WORK=/projects/hpc/radub
cd $WORK/ffgsplat
COMMON=(trainer.time_sections=true trainer.log_train_steps=1 dl3dv.max_radius_mult=5)
for V in ${VARIANTS:-A B C}; do
    case $V in
        A) EXTRA=() ;;
        B) EXTRA=(input.image_encoder_bf16=true) ;;
        C) EXTRA=(input.image_encoder_bf16=true input.image_encoder_channels_last=true) ;;
        D) EXTRA=(input.image_encoder_bf16=true input.image_encoder_channels_last=true input.image_encoder_chunk=64) ;;
        E) EXTRA=(input.image_encoder_bf16=true input.image_encoder_channels_last=true input.image_encoder_chunk=64
                  input.image_encoder_compile=true) ;;
        F) EXTRA=(input.image_encoder_bf16=true input.image_encoder_channels_last=true input.image_encoder_compile=true) ;;
        *) echo "unknown variant $V"; exit 1 ;;
    esac
    echo "=== variant $V: ${EXTRA[*]:-(fp32 encoder)}"
    IMG_BF16=0 MODE=smoke SBATCH_EXTRA="--dependency=singleton" \
        bash $WORK/jobs/ffgsplat_041_submit.sh "${COMMON[@]}" ${EXTRA[@]+"${EXTRA[@]}"} \
        trainer.output_dir=results/smoke_bf16enc_$V
done
