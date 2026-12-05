#!/bin/bash
#SBATCH --job-name=dl3dv1k_convert
#SBATCH --partition=main
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%A_%a.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%A_%a.err
# DL3DV-1K -> JPEG q95 packages (convert_scene.py: OPENCV undistortion to the centred full-frame K) +
# sparse/0/colmap.json (scripts/018_colmap_to_json.py) + CPU checks
# (check_pkg.py --cpu: offsets, every frame cv2-decodes, names/poses/K vs ffgsplat Parser, PSNR vs
# Parser-undistorted PNG). CPU only. Shard = array index of NSHARDS over scenes_ok.txt (980 scenes
# with DONE; 7103edc1 = 480x270, excluded). Resumable (--skip_done on both).
#   sbatch --array=0-23%12 convert_1k.slurm 24      # arg = number of shards
set -e
export WORK=/projects/hpc/radub
# Other batches: SRC=$WORK/datasets/dl3dv_2k OUT=$WORK/datasets/dl3dv_2k_mm sbatch ...
SRC=${SRC:-$WORK/datasets/dl3dv_1k}; OUT=${OUT:-$WORK/datasets/dl3dv_1k_mm}; LIST=$OUT/scenes_ok.txt
I=$SLURM_ARRAY_TASK_ID; N=${1:-24}
echo "Job ${SLURM_ARRAY_JOB_ID}_$I on $(hostname) at $(date): shard $I / $N"
apptainer exec --bind $WORK $WORK/images/ffgsplat.sif bash -c "
  source $WORK/.venvs/ffgs/bin/activate
  export PYTHONPATH=$WORK/.venvs/gsplat_examples_extra\${PYTHONPATH:+:\$PYTHONPATH}
  fail=0
  for h in \$(awk -v i=$I -v n=$N '(NR-1)%n==i' $LIST); do
    python -u $WORK/jobs/dl3dv_convert/convert_scene.py --scene_dir $SRC/\$h --out $OUT --quality 95 --workers 12 --skip_done \
      || { echo \"CONVERT FAIL \$h\"; fail=\$((fail+1)); }
    # sparse/0/colmap.json for the Parser's fast path (data.parser.colmap_json=true; skipped if present)
    python $WORK/ffgsplat/scripts/018_colmap_to_json.py $SRC/\$h/gaussian_splat || { echo \"COLMAP JSON FAIL \$h\"; fail=\$((fail+1)); }
  done
  echo \"convert failures: \$fail\"
  cd $WORK/ffgsplat
  python -u $WORK/jobs/dl3dv_convert/check_pkg.py --root $SRC --pkg $OUT --cpu --skip_done --list $LIST --shard $I --nshards $N
"
echo "Finished at $(date)"
