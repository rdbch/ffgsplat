#!/bin/bash
# SH view-dependence analysis (ffgsplat/scripts/analysis/sh_views.py) inside an existing allocation that holds GPUs
# (e.g. the hold job ffgsplat_many_2 = 2 x 3g.71gb): one worker per visible GPU, workers share the scene list.
#   JOBID=2478 RUN=results/040_... STEP=019999 OUT=$WORK/experiments/sh_views_040 [SCENES="0a1b7c20"] bash jobs/sh_views.sh
# Logs: $WORK/logs/sh_views_<out name>_w<k>.log
export WORK=/projects/hpc/radub
JOBID=${JOBID:-2478}
RUN=${RUN:?set RUN=results/<run dir>}
STEP=${STEP:-019999}
OUT=${OUT:?set OUT=<output dir>}
SCENES=${SCENES:-}
TAG=$(basename "$OUT")
exec srun --jobid="$JOBID" --overlap bash -c "
  IFS=, read -ra G <<< \"\$CUDA_VISIBLE_DEVICES\"
  echo \"step \$SLURM_STEP_ID on \$(hostname): \${#G[@]} GPUs\"
  k=0
  for g in \"\${G[@]}\"; do
    CUDA_VISIBLE_DEVICES=\$g apptainer exec --nv --bind /projects/hpc/radub $WORK/images/ffgsplat.sif bash -c '
      source $WORK/.venvs/ffgs/bin/activate
      export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
      export PYTHONPATH=.:$WORK/.venvs/gsplat_examples_extra\${PYTHONPATH:+:\$PYTHONPATH}
      cd $WORK/ffgsplat
      python scripts/analysis/sh_views.py run --run_dir $RUN --step $STEP --out $OUT ${SCENES:+--scenes $SCENES}
    ' > $WORK/logs/sh_views_${TAG}_w\$k.log 2>&1 &
    k=\$((k + 1))
    sleep 20
  done
  wait
  echo done
"
