#!/bin/bash
#SBATCH --job-name=dl3dv1k_pilot_verify
#SBATCH --partition=main
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err
# Trainer-side check of the 1K points (CPU): scripts/033_normals.py loads every listed scene exactly as
# TrainerDL3DV._load_points does (Parser on the raw OPENCV scene, undistort_crop off; load_edgs_points'
# split check EDGS cameras == Parser training views and reprojection check; DA3 keep mask; 2077's 034
# config, camera_ground up) and writes the normals the trainer needs. Then report.py.
#   sbatch [--dependency=...] pilot_verify.slurm <scene list>
export WORK=/projects/hpc/radub
LIST=$1
REPO=$WORK/ffgsplat
CKPT=$REPO/results/034s_cnxt_s12_lr0.1fz1000_uto_tiny_u1_upcg_dl3dv10seen_acc1x2_lr4e-4_20000_bal384/ckpts/step_019999.pt
OUT=$WORK/experiments/normals_1k_up
mkdir -p $OUT/_logs
echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
apptainer exec --bind $WORK $WORK/images/ffgsplat.sif bash -c "
  source $WORK/.venvs/ffgs/bin/activate
  export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 NORMALS_WORKERS=2 NORMALS_NO_SUMMARY_MERGE=1
  export PYTHONPATH=.:$WORK/.venvs/gsplat_examples_extra
  cd $REPO
  for h in \$(cat $LIST); do
    [ -f $WORK/experiments/edgs_1k_slim/\$h/PIPELINE_DONE ] || { echo \"\$h: no points, skipped\"; continue; }
    echo \$h
  done | xargs -P 6 -I{} sh -c 'python scripts/033_normals.py --config_from $CKPT --out_dir $OUT \
      dl3dv.root=$WORK/datasets/dl3dv_1k dl3dv.split_file=data/splits/dl3dv_1k.json \
      input.edgs_dir=$WORK/experiments/edgs_1k_slim/{scene} input.point_mask_dir=$WORK/experiments/edgs_1k_da3_check_t08-16/{scene} \
      data.eval_num_workers=0 dl3dv.align_up=camera_ground --scenes {} > $OUT/_logs/{}.log 2>&1; tail -1 $OUT/_logs/{}.log'
"
python3 $WORK/jobs/dl3dv1k_points/report.py $LIST
echo "Finished at $(date)"
