#!/bin/bash
#SBATCH --job-name=ffgs_docs_http
#SBATCH --partition=main
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Static web server for $WORK/ffgsplat/docs (informal presentation / research notes).
# Usage: [PORT=8765] sbatch ffgsplat_docs_http.slurm
# Laptop / VS Code: forward compute1.aif:8765, then
#   http://localhost:8765/200_informal_presentation.html
WORK=/projects/hpc/radub
PORT=${PORT:-8765}
echo "ffgs_docs_http on $(hostname):$PORT (job $SLURM_JOB_ID, $(date))"
exec python3 -m http.server $PORT --directory $WORK/ffgsplat/docs
