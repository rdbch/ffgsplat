#!/bin/bash
#SBATCH --job-name=vsonata_prep
#SBATCH --partition=main
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err
# Viewer data for $WORK/viewers/sonata_pca (CPU only): SCENES="07d9f972 ..." sbatch viewer_sonata_pca_prep.slurm
export WORK=/projects/hpc/radub
apptainer exec --bind /projects/hpc/radub $WORK/images/ffgsplat.sif bash -c "
    source $WORK/.venvs/ffgs/bin/activate
    python $WORK/viewers/sonata_pca/prep_sonata_pca.py ${SCENES:-07d9f972}"
