#!/bin/bash
# sbatch lines for the 019 runs (ffgsplat_019.slurm -> scripts/019_train_dl3dv_edgs_skip.sh).
# Prints the commands; only submits with --submit.
#   bash 019_submit.sh <job> [--submit]
#   bash 019_submit.sh list
#
# Model ("U-Net style" = input -> head skip): concat skip GELU(Linear(x0 -> 64)) +
# hidden head layer 128 + sh0 as a residual on the input rgb.
# Variants:
#   a     skip, per-view colour background, random views, no culling
#   b     skip, per-pixel background,       random views, no culling
#   c     skip, per-pixel background,       kNN views (anchor + 7 nearest), frustum cull
#         (subset, 5 % = 48 px margin)
# Jobs:
#   smoke-{a,b,c}-{3g,2g}  30 steps on 8 training scenes, wandb off, 1 h: memory /
#                          speed check on a slice (eval runs at the last step too)
#   {a,b,c}-full           2 x full H200, 60k steps, 72 h (like job 790)
#   {a,b,c}-full-chain     the same as CHAIN_FULL (default 2) chained 72 h jobs
#                          (RESUME=latest, 700G RAM: 790 uses ~296G of 500G)
#   c-3g                   1 x 3g.71gb, 20k steps, CHAIN (default 4) chained 24 h jobs
#   c-2gx4                 4 x 2g.35gb data parallel (GRAD_ACCUM 2 per rank), 20k steps,
#                          CHAIN chained 24 h jobs
#   sub-{a,b,c}-{3g,2g,full}
#                          10-scene subset: train on the split's eval_seen scenes (5 bounded
#                          / 5 unbounded; eval_seen = them, eval_unseen = the 13), grad
#                          accum 4 (32 views per update), eval every 100, 1M / 1.25M points,
#                          SUB_STEPS steps (default 5000), one 24 h job on 1 x 3g.71gb /
#                          2g.35gb / full H200 (slices: CUDA memory fraction 1.0)
# Chained jobs all run with RESUME=latest (the first one starts fresh, the others
# continue from the newest checkpoint of the same output dir; afterany, so a
# time-out still starts the next) and save every 500 steps (a 24 h kill loses
# <= 500 steps). With NUM_STEPS=20000 the LR schedule decays over 20k steps:
# compare with 018 at 20k as a trend only.
set -euo pipefail
JOBS=/projects/hpc/radub/jobs
SLURM=$JOBS/ffgsplat_019.slurm

SKIP="HEAD_SKIP=concat HEAD_SKIP_DIM=64 HEAD_HIDDEN=128 COLOR_RESIDUAL=true POINTS_IN_WORKERS=true"
declare -A VARIANT=(
    [a]="$SKIP BKGD_MODE=color VIEW_SAMPLING=random FRUSTUM_CULL=none"
    [b]="$SKIP BKGD_MODE=pixel VIEW_SAMPLING=random FRUSTUM_CULL=none"
    [c]="$SKIP BKGD_MODE=pixel VIEW_SAMPLING=knn FRUSTUM_CULL=subset CULL_MARGIN=0.05"
)
FULL2="--gres=gpu:nvidia_h200:2 --cpus-per-task=96 --mem=500G --time=72:00:00"
G3="--gres=gpu:nvidia_h200_3g.71gb:1 --cpus-per-task=24 --mem=300G"
G2="--gres=gpu:nvidia_h200_2g.35gb:1 --cpus-per-task=24 --mem=300G"
G2X4="--gres=gpu:nvidia_h200_2g.35gb:4 --cpus-per-task=96 --mem=800G"
SMOKE="NUM_STEPS=30 TRAIN_LIMIT=8 WANDB_MODE=disabled"
SUB="TRAIN_ON=eval_seen GRAD_ACCUM_TOTAL=4 EVAL_EVERY=100 POINTS_BOUNDED=1000000 POINTS_UNBOUNDED=1250000 NUM_STEPS=${SUB_STEPS:-5000}"
SUB3="--gres=gpu:nvidia_h200_3g.71gb:1 --cpus-per-task=24 --mem=128G --time=24:00:00"
SUB2="--gres=gpu:nvidia_h200_2g.35gb:1 --cpus-per-task=24 --mem=128G --time=24:00:00"
SUBF="--gres=gpu:nvidia_h200:1 --cpus-per-task=24 --mem=128G --time=24:00:00"
SMOKE_ARGS="trainer.eval_every=1000000 trainer.save_every=1000000 trainer.log_train_steps=1"
CHAIN=${CHAIN:-4}

job=${1:-list}
submit=false; [ "${2:-}" = --submit ] && submit=true

run() {  # run <env> <sbatch options> [overrides...]
    local env=$1 opts=$2; shift 2
    local cmd="$env sbatch --parsable $opts $SLURM $*"
    echo "$cmd"
    if $submit; then env $env sbatch --parsable $opts $SLURM "$@"; fi
}

chain() {  # chain <name> <env> <sbatch options> [overrides...]: CHAIN jobs, each after the previous
    local name=$1 env=$2 opts=$3; shift 3
    local dep="" jid
    for i in $(seq 1 "$CHAIN"); do
        local cmd="RESUME=latest $env sbatch --parsable --job-name=$name --time=24:00:00 $dep $opts $SLURM $*"
        if $submit; then
            jid=$(env RESUME=latest $env sbatch --parsable --job-name=$name --time=24:00:00 $dep $opts $SLURM "$@")
            echo "$cmd  -> $jid"
            dep="--dependency=afterany:$jid"
        else
            echo "$cmd"
            dep="--dependency=afterany:<previous job>"
        fi
    done
}

case $job in
    list)
        sed -n '2,/^set -euo/p' "$0" | sed '$d' ;;
    smoke-[abc]-3g|smoke-[abc]-2g)
        v=${job:6:1}; slice=${job##*-}
        opts=$G3; [ "$slice" = 2g ] && opts=$G2
        run "${VARIANT[$v]} $SMOKE" "--job-name=ffgs_019${v}_smoke_$slice --time=01:00:00 $opts" $SMOKE_ARGS ;;
    [abc]-full)
        v=${job:0:1}
        run "${VARIANT[$v]}" "--job-name=ffgs_019${v} $FULL2" ;;
    [abc]-full-chain)
        v=${job:0:1}
        CHAIN=${CHAIN_FULL:-2}
        chain ffgs_019${v}_full "${VARIANT[$v]}" "$FULL2 --mem=700G" ;;
    sub-[abc]-3g|sub-[abc]-2g|sub-[abc]-full)
        v=${job:4:1}; gpu=${job##*-}
        case $gpu in 3g) opts=$SUB3; extra=trainer.cuda_memory_fraction=1.0 ;;
                     2g) opts=$SUB2; extra=trainer.cuda_memory_fraction=1.0 ;;
                     full) opts=$SUBF; extra="" ;; esac
        run "${VARIANT[$v]} $SUB" "--job-name=ffgs_019${v}_sub_$gpu $opts" $extra ;;
    c-3g)
        chain ffgs_019c_3g "${VARIANT[c]} NUM_STEPS=20000" "$G3" trainer.save_every=500 ;;
    c-2gx4)
        chain ffgs_019c_2gx4 "${VARIANT[c]} NUM_STEPS=20000" "$G2X4" trainer.save_every=500 ;;
    *)
        echo "unknown job $job; bash $0 list"; exit 1 ;;
esac
$submit || echo "(dry run: add --submit to submit)"
