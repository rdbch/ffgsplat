#!/bin/bash
#SBATCH --job-name=resplat_prep_dl3dv
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_1g.18gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Convert the local DL3DV-Benchmark copy (140 scenes, gaussian_splat/images_4 = 540x960 PNG)
# into ReSplat's .torch chunks + index.json. Read-only on $WORK/datasets/dl3dv.
#   stage:  $WORK/datasets/dl3dv_resplat_960p/stage/<scene>/nerfstudio -> dl3dv/<scene>/gaussian_splat  (symlinks)
#   output: $WORK/datasets/dl3dv_resplat_960p/test/{000000.torch,...,index.json}   (~41 GB, images stored as raw PNG bytes)
# Uses upstream src/scripts/convert_dl3dv_test.py + generate_dl3dv_index.py unchanged (CPU only).
set -e
export WORK=/projects/hpc/radub
SRC=$WORK/datasets/dl3dv
OUT=$WORK/datasets/dl3dv_resplat_960p
REPO=$WORK/GitHub/resplat
echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"

if [ -e $OUT/test/index.json ]; then echo "$OUT/test/index.json exists, refusing to overwrite"; exit 1; fi
mkdir -p $OUT/stage
for d in $SRC/*/gaussian_splat; do
  s=$(basename $(dirname $d))
  mkdir -p $OUT/stage/$s
  ln -sfn $d $OUT/stage/$s/nerfstudio
done
echo "staged $(ls $OUT/stage | wc -l) scenes"

apptainer exec --bind $WORK $WORK/images/ffgsplat.sif bash -c "
  set -e
  source $WORK/.venvs/resplat/bin/activate   # needs jaxtyping etc. -> run after resplat_install
  cd $REPO
  python src/scripts/convert_dl3dv_test.py --input_dir $OUT/stage --output_dir $OUT --img_subdir images_4
  python src/scripts/generate_dl3dv_index.py --data_dir $OUT
  python -c \"import json; d=json.load(open('$OUT/test/index.json')); print('index scenes:', len(d))\"
"
du -sh $OUT/test
echo "Finished at $(date)"
