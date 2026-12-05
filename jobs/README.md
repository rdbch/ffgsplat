# Job scripts

Copies of the Slurm / submit scripts in `$WORK/jobs` on the UTCN H200 cluster (the copies there are the
ones that run; this folder records how each run in `docs/research_log.md` was launched). Paths inside are
the cluster's (`/projects/hpc/radub/...`, `$WORK/images/ffgsplat.sif`, `$WORK/.venvs/ffgs`).

- `ffgsplat_0NN*.{slurm,sh}`: training runs, numbered as the research-log entries
  (`ffgsplat_041_submit.sh` is the current one; it wraps `ffgsplat_036_bal_submit.sh`).
- `check_*`, `smoke_*`, `*_test*`: module checks and short smoke tests.
- `edgs_*`, `dl3dv*`, `prep_*`, `build_scene_cache_*`: data preparation (EDGS points, DL3DV packages, caches).
- `viewer_*`, `*_viewer.slurm`: viewer preparation / servers.
- `analysis/`, `tools/`, `tests/`: analysis jobs and helpers.
