#!/bin/bash
# skip_vs_backbone on the earlier 120-scene runs with the 031 head layout (skip=concat + hidden head), 60k
# steps each, checkpoints every 2k. Grid 0.005 / wide models need far more memory than 031 (1016 trained
# at ~100 GB / GPU), so: grads only on full H200s with 8 views; a worker that OOMs on a scene releases it
# and exits, the full-H200 workers wait until every scene is done. One queue (+ weights + aggregate) per run.
set -euo pipefail
R=/projects/hpc/radub/ffgsplat/results
E=/projects/hpc/radub/experiments/skip_vs_backbone
export STEPS="001999 005999 013999 019999 029999 039999 059999"
export EXTRA_ARGS="--grad_min_gib 100 --grad_views 8"
export W_1G=${W_1G:-1} W_2G=${W_2G:-1} W_3G=${W_3G:-1} W_FULL=${W_FULL:-1}
declare -A RUNS=(
  [019_120]=019_skipconcat64_h128_rgbres_viewsknn_bkgdpixel_cullsubset0.05_dl3dv120_edgs1000k-1250k_v8_acc4_lr4e-4_muonmoonlight_off1.5vox_peinputF4p95noraw_maxs0.4_dp0.0_60000_augmild_ln_sh3every2000
  [022_1016]=022_sky4sig_peR4sig_skipconcat64_h128_rgbres_viewsknn_bkgdpixel_cullsubset0.05_dl3dv120_edgs1000k-1250k_v8_acc4_lr4e-4_muonmoonlight_off1.5vox_peinputF4noraw_maxs0.4_dp0.0_60000_augmild_ln_sh3every2000
  [027]=027_full_wide_enc64-504_dec1x128_mlp128_skip128_edgsv2trim_sigmasky_bf16_dl3dv120_edgs1000k-1250k_v8_acc4x2_lr4e-4_muonmoonlight_60000
  [028]=028_full_wide_enc64-504_dec1x128_mlp128_skip128_edgsv1_sigmapoints_bf16_dl3dv120_edgs1000k-1250k_v8_acc4x2_lr4e-4_muonmoonlight_60000
  [030]=030_skysh0_wide_enc64-504_dec1x128_mlp128_skip128_edgsv1_sigmapoints_bf16_dl3dv120_edgs1000k-1250k_v8_acc4x2_lr4e-4_muonmoonlight_60000
)
for tag in ${ONLY:-022_1016 019_120 027 028 030}; do
    [ -d "$R/${RUNS[$tag]}/ckpts" ] || { echo "missing $tag"; exit 1; }
    echo "== $tag"
    RUN=results/${RUNS[$tag]} OUT=$E/$tag bash /projects/hpc/radub/jobs/analysis/skip_vs_backbone_submit.sh
done
