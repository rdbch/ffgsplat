#!/bin/bash
#SBATCH --job-name=prep_036_nosky
#SBATCH --partition=main
#SBATCH --cpus-per-task=96
#SBATCH --mem=384G
#SBATCH --time=06:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Per-point inputs of the 036 config (jobs/ffgsplat_036_bal_submit.sh) for the points WITHOUT the sky
# rows (input.sky=false), CPU only, all 133 scenes:
#   1. PCA normals (scripts/033_normals.py)            -> experiments/normals_036_nosky/<scene>/normals.npz
#   2. 3-NN reference scales (scripts/032_knn_scale_ref.py) -> experiments/knn_scale_ref_036_nosky/<scene>/knn.npz
# Both load the points as the trainer does, with 034f's config (its checkpoint: 031's clean points in
# the camera_ground up-aligned frame) + input.sky=false. The loader checks each file against the points
# (count, sky count, checksum), so 033's normals and 032's kNN files (made with the sky rows / before
# the up alignment) do not fit this config.
#   sbatch jobs/prep_036_nosky.slurm            # SCENES="<hash prefixes>" for a subset
#   SMALL=1 sbatch jobs/prep_036_nosky.slurm    # only the 10 eval_seen + 13 eval_unseen scenes (the 10-scene screen)
#   FULL1K=1 sbatch --time=24:00:00 jobs/prep_036_nosky.slurm   # all 1112 scenes of dl3dv_1k133.json (merged roots)
# Scenes that already have their file are skipped, so the three modes can run one after another.
#   ONLY=knn: skip the normals step. NOTE: key=value overrides must come BEFORE --scenes (it takes a list).
export WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
VENV=$WORK/.venvs/ffgs
EXTRA=$WORK/.venvs/gsplat_examples_extra
REPO=$WORK/ffgsplat
CKPT=$REPO/results/034f_cnxt_s12_lr0.1fz1000_uto_tiny_u1_upcg_bal384_dl3dv120_acc2x4_lr5.5e-4_60000/ckpts/step_009999.pt
NORMALS=$WORK/experiments/normals_036_nosky
KNN=$WORK/experiments/knn_scale_ref_036_nosky
OVERRIDES="data.eval_num_workers=0 input.sky=false dl3dv.align_up=camera_ground"
SPLIT=$REPO/data/splits/dl3dv_133.json
if [ "${FULL1K:-0}" = 1 ]; then
    # 034k's data: merged symlink roots (benchmark + DL3DV-1K) and its split.
    SPLIT_NAME=${SPLIT_NAME:-dl3dv_1k133}   # e.g. SPLIT_NAME=dl3dv_2k133 (jobs/dl3dv_merge.py)
    SPLIT=$REPO/data/splits/$SPLIT_NAME.json
    OVERRIDES="$OVERRIDES dl3dv.root=$WORK/datasets/dl3dv_merged dl3dv.split_file=data/splits/$SPLIT_NAME.json input.edgs_dir=$WORK/experiments/edgs_merged/{scene} input.point_mask_dir=$WORK/experiments/da3_check_t08-16_merged/{scene} input.image_pkg_dir=$WORK/datasets/dl3dv_mm_merged/{scene}"
fi
if [ "${SMALL:-0}" = 1 ]; then
    SCENES=${SCENES:-$(python3 -c "import json; s = json.load(open('$SPLIT')); print(' '.join(sorted(s['eval_seen'] + s['eval_unseen'])))")}
fi
SCENES=${SCENES:-$(python3 -c "import json; print(' '.join(sorted(json.load(open('$SPLIT'))['environment'])))")}
NSC=$(echo $SCENES | wc -w)
CPUS=${SLURM_CPUS_PER_TASK:-12}
PARALLEL=${PARALLEL:-24}
THREADS=$(( CPUS / PARALLEL > 0 ? CPUS / PARALLEL : 1 ))
echo "Job ${SLURM_JOB_ID} on $(hostname) at $(date); $CPUS CPUs; $NSC scenes, $PARALLEL in parallel x $THREADS threads"
mkdir -p $NORMALS/_logs $KNN/_logs
# The scene list goes through a file: 1112 hashes inline make the container command too long.
LIST=$NORMALS/_logs/scenes_${SLURM_JOB_ID}.txt
echo $SCENES | tr ' ' '\n' > $LIST
apptainer exec --bind /projects/hpc/radub "$IMAGE" bash -c "
    source $VENV/bin/activate
    export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS NORMALS_WORKERS=$THREADS
    export PYTHONPATH=.:$EXTRA\${PYTHONPATH:+:\$PYTHONPATH}
    cd $REPO
    if [ "${ONLY:-all}" != knn ]; then
    echo '== 1. normals'
    xargs -a $LIST -P $PARALLEL -I{} sh -c \
        'python scripts/033_normals.py --config_from $CKPT --out_dir $NORMALS $OVERRIDES --scenes {} > $NORMALS/_logs/{}.log 2>&1 \
         && tail -1 $NORMALS/_logs/{}.log || { echo \"{} normals FAILED\"; tail -5 $NORMALS/_logs/{}.log; exit 1; }'
    fi
    echo '== 2. kNN reference scales'
    xargs -a $LIST -P $PARALLEL -I{} sh -c \
        'python scripts/032_knn_scale_ref.py --config_from $CKPT --out_dir $KNN $OVERRIDES input.backbone_input=default --scenes {} > $KNN/_logs/{}.log 2>&1 \
         && tail -1 $KNN/_logs/{}.log || { echo \"{} knn FAILED\"; tail -5 $KNN/_logs/{}.log; exit 1; }'
"
rc=$?
echo "normals: $(ls $NORMALS/*/normals.npz 2>/dev/null | wc -l) / $NSC; knn: $(ls $KNN/*/knn.npz 2>/dev/null | wc -l) / $NSC"
echo "Finished at $(date) with exit code $rc"
exit $rc
