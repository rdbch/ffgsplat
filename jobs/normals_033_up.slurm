#!/bin/bash
#SBATCH --job-name=normals_033_up
#SBATCH --partition=main
#SBATCH --cpus-per-task=168
#SBATCH --mem=512G
#SBATCH --time=06:00:00
#SBATCH --output=/projects/hpc/radub/logs/%x_%j.out
#SBATCH --error=/projects/hpc/radub/logs/%x_%j.err

# Per-point PCA normals for 033 (input.backbone_input=utonia, input.normals=pca), CPU only.
# Points loaded with 031's config (its checkpoint) + dl3dv.align_up=camera_ground (033: scenes rotated to
# gravity up as Utonia's recipe), i.e. the frame and rows of the 033 runs. All 133 scenes, 24 at a time.
# One process per scene, PARALLEL (default: all) at a time, each with CPUs / PARALLEL threads
# (kd-tree queries and numpy / BLAS); per-scene logs in $OUT/_logs.
#   sbatch jobs/normals_033.slurm   # default: all 133 scenes; SCENES="<hash prefixes>" to override
export WORK=/projects/hpc/radub
IMAGE=$WORK/images/ffgsplat.sif
VENV=$WORK/.venvs/ffgs
EXTRA=$WORK/.venvs/gsplat_examples_extra
REPO=$WORK/ffgsplat
CKPT=$WORK/experiments/ckpt_backup/031_1747/step_014999.pt
OUT=$WORK/experiments/normals_033_up
SCENES=${SCENES:-$(python3 -c "import json; print(' '.join(sorted(json.load(open('$REPO/data/splits/dl3dv_133.json'))['environment'])))")}
NSC=$(echo $SCENES | wc -w)
CPUS=${SLURM_CPUS_PER_TASK:-12}
PARALLEL=${PARALLEL:-24}
THREADS=$(( CPUS / PARALLEL > 0 ? CPUS / PARALLEL : 1 ))
echo "Job ${SLURM_JOB_ID} on $(hostname) at $(date); $CPUS CPUs; $NSC scenes, $PARALLEL in parallel x $THREADS threads"
mkdir -p $OUT/_logs
apptainer exec --bind /projects/hpc/radub "$IMAGE" bash -c "
    source $VENV/bin/activate
    export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS NORMALS_WORKERS=$THREADS
    export PYTHONPATH=.:$EXTRA\${PYTHONPATH:+:\$PYTHONPATH}
    cd $REPO
    echo $SCENES | tr ' ' '\n' | xargs -P $PARALLEL -I{} sh -c \
        'python scripts/033_normals.py --config_from $CKPT --out_dir $OUT data.eval_num_workers=0 dl3dv.align_up=camera_ground --overwrite --scenes {} > $OUT/_logs/{}.log 2>&1 \
         && tail -1 $OUT/_logs/{}.log || { echo \"{} FAILED\"; tail -5 $OUT/_logs/{}.log; exit 1; }'
"
rc=$?
# Merge the per-scene summaries.
python3 -c "
import json, pathlib
out = pathlib.Path('$OUT')
s = {p.parent.name: json.loads(p.read_text()) for p in out.glob('*/summary.json') if p.parent.name != '_summary'}
(out / '_summary').mkdir(exist_ok=True)
(out / '_summary' / 'summary.json').write_text(json.dumps(s, indent=1))
print(f'{len(s)} scenes in {out}/_summary/summary.json')
for k, v in sorted(s.items()):
    print(k[:8], 'camera up %.1f deg from +z, %.0f%% near-vertical' % (v['camera_up_vs_z_deg'], 100 * v['vertical_normal_frac']))
"
echo "Finished at $(date) with exit code $rc"
exit $rc
