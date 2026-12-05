#!/bin/bash
#SBATCH --job-name=viewers_http
#SBATCH --partition=main
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Static web server for $WORK/viewers (sky_sphere, edgs_features; CPU only: rendering
# happens in the browser). Usage: [PORT=8765] sbatch viewers_http.slurm
# Laptop / VS Code: ssh -N -L 8765:compute1.aif:8765 <alias>  (or forward compute1.aif:8765
# in VS Code's Ports tab), then http://localhost:8765/sky_sphere/?scene=garden
WORK=/projects/hpc/radub
PORT=${PORT:-8765}
echo "viewers_http on $(hostname):$PORT (job $SLURM_JOB_ID, $(date))"
exec python3 -m http.server $PORT --directory $WORK/viewers
