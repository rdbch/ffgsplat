#!/bin/bash
#SBATCH --job-name=viewer_shot
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_1g.18gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=00:15:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err
# Headless Chrome screenshot of a viewer page (render check): URL=... OUT=... sbatch viewer_shot.slurm
C=/projects/hpc/radub/cache_dir/ms-playwright/chromium_headless_shell-1248/chrome-headless-shell-linux64/chrome-headless-shell
$C --no-sandbox --headless --use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader --ignore-gpu-blocklist \
   --window-size=1500,900 --virtual-time-budget=${BUDGET:-40000} --screenshot=$OUT "$URL" 2>&1 | grep -v "^$" | tail -5
ls -la $OUT
