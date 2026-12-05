#!/bin/bash
#SBATCH --job-name=dl3dv1k_points
#SBATCH --partition=main
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err
# DL3DV-1K points pipeline (process_scene.sh) over a scene list. Several jobs (any GPU / slice) can
# share one list: each scene is claimed by an atomic mkdir in $CLAIM_DIR; failures are logged to
# $CLAIM_DIR/<hash>/FAILED and the job goes on with the next scene.
#   sbatch --gres=gpu:nvidia_h200_2g.35gb:1 process_scenes.slurm <list file> [claim dir]
set -e
export WORK=/projects/hpc/radub
LIST=$1; CLAIM_DIR=${2:-$WORK/experiments/edgs_1k_slim/_claims}
mkdir -p $CLAIM_DIR
echo "Job $SLURM_JOB_ID on $(hostname) at $(date), GPU $CUDA_VISIBLE_DEVICES, list $LIST"
apptainer exec --nv --bind $WORK $WORK/images/ffgsplat.sif bash -c "
  source $WORK/.venvs/ffgs/bin/activate
  export PYTHONPATH=$WORK/.venvs/gsplat_examples_extra\${PYTHONPATH:+:\$PYTHONPATH}
  export HF_HOME=$WORK/cache_dir/huggingface HF_HUB_OFFLINE=1 TORCH_HOME=$WORK/cache_dir/torch
  n=0; f=0
  for h in \$(cat $LIST); do
    mkdir $CLAIM_DIR/\$h 2>/dev/null || continue
    n=\$((n+1)); echo \"=== \$h (\$n) at \$(date +%T)\"
    if bash $WORK/jobs/dl3dv1k_points/process_scene.sh \$h > $CLAIM_DIR/\$h/log.txt 2>&1; then
      tail -1 $CLAIM_DIR/\$h/log.txt
    else
      f=\$((f+1)); touch $CLAIM_DIR/\$h/FAILED; echo \"FAILED \$h\"; tail -15 $CLAIM_DIR/\$h/log.txt
    fi
  done
  echo \"processed \$n scenes, \$f failed\"
"
echo "Finished at $(date)"
