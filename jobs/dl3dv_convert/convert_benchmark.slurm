#!/bin/bash
#SBATCH --job-name=dl3dv_convert_bench133
#SBATCH --partition=main
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Package the 133 DL3DV benchmark scenes of data/splits/dl3dv_133.json (train + eval_unseen)
# as JPEG q95 blobs + cams (convert_scene.py; PINHOLE, so no undistortion). CPU only.
# Then check 5 scenes against ffgsplat's Parser (names, K, poses).
# Resumable (--skip_done). Output: $WORK/datasets/dl3dv_mm/<hash>/
set -e
export WORK=/projects/hpc/radub
SRC=$WORK/datasets/dl3dv
OUT=$WORK/datasets/dl3dv_mm
echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
apptainer exec --bind $WORK $WORK/images/ffgsplat.sif bash -c "
  set -e
  source $WORK/.venvs/ffgs/bin/activate
  export PYTHONPATH=$WORK/.venvs/gsplat_examples_extra\${PYTHONPATH:+:\$PYTHONPATH}
  SCENES=\$(python -c \"import json; s=json.load(open('$WORK/ffgsplat/data/splits/dl3dv_133.json')); print(' '.join(sorted(set(s['train']) | set(s['eval_unseen']))))\")
  n=0; fail=0
  for h in \$SCENES; do
    n=\$((n+1))
    python $WORK/jobs/dl3dv_convert/convert_scene.py --scene_dir $SRC/\$h --out $OUT --quality 95 --workers 12 --skip_done \
      || { echo \"FAIL \$h\"; fail=\$((fail+1)); }
  done
  echo \"converted \$n scenes, \$fail failed\"
  cd $WORK/ffgsplat
  python $WORK/jobs/dl3dv_convert/check_vs_parser.py $SRC $OUT \$(echo \$SCENES | tr ' ' '\n' | awk 'NR%27==1')
"
du -sh $OUT
echo "Finished at $(date)"
