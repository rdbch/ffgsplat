#!/bin/bash
#SBATCH --job-name=dl3dv1k_retry
#SBATCH --partition=main
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err
# Re-run the scenes the points jobs marked FAILED (claim dir <hash>/FAILED): old claim moved to
# _claims_failed/<hash>.<jobid> (log kept), then process_scenes.slurm's loop over just those scenes.
#   sbatch --gres=gpu:nvidia_h200_3g.71gb:1 [--dependency=afterany:...] retry_failed.slurm [claim dir]
W=/projects/hpc/radub
CLAIM_DIR=${1:-$W/experiments/edgs_1k_slim/_claims}
LIST=$W/experiments/dl3dv1k_retry_$SLURM_JOB_ID.txt
mkdir -p ${CLAIM_DIR}_failed
: > $LIST
for f in $CLAIM_DIR/*/FAILED; do
  [ -e "$f" ] || continue
  h=$(basename $(dirname $f)); echo $h >> $LIST
  mv $CLAIM_DIR/$h ${CLAIM_DIR}_failed/$h.$SLURM_JOB_ID
done
echo "retrying $(wc -l < $LIST) scenes: $(cat $LIST | cut -c1-8 | tr '\n' ' ')"
[ -s $LIST ] || exit 0
bash $W/jobs/dl3dv1k_points/process_scenes.slurm $LIST $CLAIM_DIR
