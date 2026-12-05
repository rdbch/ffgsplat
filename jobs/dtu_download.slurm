#!/bin/bash
#SBATCH --job-name=dtu_download
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h200_1g.18gb:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Downloads DTU for surface-reconstruction experiments (no GPU used; the slice is just an allocation):
#   $ODIR/2dgs/       preprocessed scans of 2DGS (Google Drive, via gdown)
#   $ODIR/official/   ground truth for the DTU evaluation: ObsMask/ (ObsMask*_10.mat, Plane*.mat)
#                     and Points/stl/ (stl*_total.ply), extracted from the official SampleSet.zip
#                     and Points.zip (kept in $ODIR/zips)
# Rerun to resume: downloads continue (wget -c) and finished steps are skipped.
#   sbatch dtu_download.slurm

set -euo pipefail
export WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
TOOLS=$WORK/.venvs/tools        # gdown, installed with pip --target (not in the ffgs venv)
ODIR=$WORK/datasets/dtu
GDRIVE_2DGS=https://drive.google.com/drive/folders/1SJFgt8qhQomHX55Q4xSvYE2C6-8tFll9
DTU_MVS=http://roboimagedata2.compute.dtu.dk/data/MVS

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
mkdir -p "$ODIR/zips" "$ODIR/official" "$ODIR/2dgs"

# --- official ground truth (6.9 + 7.0 GB) ---
cd "$ODIR/zips"
for f in SampleSet.zip Points.zip; do
    wget -c -nv "$DTU_MVS/$f"
done
cd "$ODIR/official"
if [ ! -d ObsMask ]; then
    unzip -q -o "$ODIR/zips/SampleSet.zip" "*/ObsMask/*" -d tmp_sampleset
    mv "$(find tmp_sampleset -type d -name ObsMask | head -1)" ObsMask
    rm -rf tmp_sampleset
fi
if [ ! -d Points/stl ]; then
    unzip -q -o "$ODIR/zips/Points.zip" "*/stl/*" -d tmp_points
    mkdir -p Points
    mv "$(find tmp_points -type d -name stl | head -1)" Points/stl
    rm -rf tmp_points
fi
echo "ObsMask files: $(ls ObsMask | wc -l), stl point clouds: $(ls Points/stl | wc -l)"

# --- 2DGS preprocessed scans (Google Drive) ---
apptainer exec --bind $WORK "$IMAGE" bash -c "
    set -e
    [ -d $TOOLS/gdown ] || python -m pip install -q --target $TOOLS gdown
    export PYTHONPATH=$TOOLS
    cd $ODIR/2dgs
    python -m gdown --folder $GDRIVE_2DGS -O .
"
# unpack any archives that came with the folder
cd "$ODIR/2dgs"
find . -maxdepth 2 -name "*.zip" | while read -r z; do
    [ -f "$z.done" ] && continue
    unzip -q -n "$z" -d "$(dirname "$z")" && touch "$z.done"
done
echo "2DGS folder contents:"; find . -maxdepth 3 -type d | sort | head -40
du -sh "$ODIR"/*
echo "Finished at $(date)"
