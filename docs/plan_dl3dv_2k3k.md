# Plan: DL3DV batches 2K + 3K (≈2,000 more training scenes)

Written 2026-12-01. Status 2026-12-02: **2K downloaded, converted, points running** (jobs 2391–2400); §3 script edits done (backups `backups/dl3dv_pipeline_pre2k_20261202/`, `backups/prep_036_nosky.slurm.pre2k_20261202`).
Reuses the DL3DV-1K pipeline (Nov 23–28, jobs 2069 → convert → points → merge → 036k/037k runs).

## 1. Scope

| Batch | in DL3DV-valid.csv | benchmark overlap (skipped by the downloader) | to download | expected usable |
|---|---|---|---|---|
| 2K | 1000 | 20 | 980 | ~978 |
| 3K | 1000 | 21 | 979 | ~977 |

1K for reference: 980 downloaded, 1 failed, 979 usable (7103edc1 was 480x270 and excluded).
New scenes have `environment = category = "unknown"` (the CSV has no labels) → unbounded point budget,
same as the 979 1K scenes.

## 2. Disk space (the blocker)

Measured per scene on the 1K batch:

| item | dir pattern | MB / scene | 1,000 scenes |
|---|---|---|---|
| raw PNG 960x540 + COLMAP sparse + transforms | `datasets/dl3dv_<b>` | 313 | 310 GB |
| EDGS slim points | `experiments/edgs_<b>_slim` | 195 | 195 GB |
| scene cache (one key) | `experiments/scene_cache/<key>` | 77 | 77 GB |
| JPEG q95 packages | `datasets/dl3dv_<b>_mm` | 55 | 55 GB |
| normals (036 no-sky) | `experiments/normals_036_nosky` | 13 | 13 GB |
| kNN scale ref (036 no-sky) | `experiments/knn_scale_ref_036_nosky` | 9 | 9 GB |
| DA3 point check | `experiments/edgs_<b>_da3_check_t08-16` | 4 | 4 GB |
| **total** | | **≈667** | **≈0.66 TB** |

Download traffic: ≈303 MB / scene (zips are unpacked and deleted).
Quota 2026-12-01: 2.2 T used of 3.4 T → **1.2 TB free < 1.33 TB for both batches.**

Raw PNGs cannot be deleted after processing: the Parser checks every COLMAP image exists
(`data/datasets/colmap.py:316`), and any scene-cache rebuild (new cache key) reads them again.

Cleanup candidates (each needs the user's OK; none done):

| dir | size | why it is safe |
|---|---|---|
| `experiments/scene_cache/9bd065a65ddf` | 88 GB | 034k's cache (Nov 27); no current config uses it; rebuildable |
| `experiments/scene_cache/ada5d707379f` | 84 GB | byte-identical to `d05bc8d38626` (keys differ only in `backbone.name`); replace with hardlinks after 2279 finishes |
| `experiments/normals_1k_up` | 14 GB | 034k's normals; 036 config uses `normals_036_nosky` |

Long-term fix for the duplicate caches: drop `name` from `bb_keys` in `TrainerDL3DV._cache_key`
(`core/trainer_dl3dv.py:484`) together with a one-off rename of the existing cache dir.

**Decision: do 2K end to end first (≈0.66 TB), re-check quota, clean up, then 3K.**

## 3. Script changes before starting

Add env overrides whose defaults are today's 1K paths, so 1K behaviour is unchanged.
(None of these scripts is running; still, never edit them while a job uses them.)

| file | hard-coded today | change |
|---|---|---|
| `jobs/dl3dv_download/dl3dv_download.slurm` | — | none: `sbatch … 2K` writes `datasets/dl3dv_2k` |
| `jobs/dl3dv_convert/convert_1k.slurm` | `SRC`, `OUT` (= dl3dv_1k, dl3dv_1k_mm) | `SRC=${SRC:-…}`, `OUT=${OUT:-…}` |
| `jobs/dl3dv_convert/check_1k_gpu.slurm` | same | same |
| `jobs/dl3dv_convert/summarize_1k.py` | — | none (takes the pkg root as argument) |
| `jobs/dl3dv1k_points/process_scene.sh` | `SRC`, `PKG` | `SRC=${SRC:-…}`, `PKG=${PKG:-…}` (`EDGS_OUT`, `CHK`, `UND` already overridable) |
| `jobs/dl3dv1k_points/process_scenes.slurm` | claim dir default under `edgs_1k_slim` | pass the claim dir as arg 2; export SRC/PKG/EDGS_OUT/CHK into the container |
| `jobs/dl3dv1k_points/submit_all.sh` | list = `dl3dv_1k_mm/scenes_ok.txt` | `LIST`, claim dir, output dirs from env |
| `jobs/dl3dv1k_points/retry_failed.slurm` | claim dir arg | none (pass it) |
| `jobs/prep_036_nosky.slurm` | FULL1K split = `dl3dv_1k133.json` | `SPLIT_NAME=${SPLIT_NAME:-dl3dv_1k133}` in FULL1K mode |
| `jobs/ffgsplat_036_bal_submit.sh` | FULL1K / BENCH120 split = `dl3dv_1k133.json` | same override for FULL1K |

New small scripts (were done by hand for 1K):
- `jobs/dl3dv_convert/make_scenes_ok.py <batch dir> <pkg dir>`: scenes with `DONE` and `png_sizes == [[960,540]]` → `<pkg dir>/scenes_ok.txt`.
- `jobs/dl3dv_merge.py --batch 2k`: symlinks of the batch's usable scenes (those with `PIPELINE_DONE`) into
  `datasets/dl3dv_merged`, `datasets/dl3dv_mm_merged`, `experiments/edgs_merged`,
  `experiments/da3_check_t08-16_merged`; writes `data/splits/dl3dv_2k133.json` = `dl3dv_1k133.json`
  + the new train scenes (`environment`/`category` "unknown"; same 10 eval_seen / 13 eval_unseen); refuses to
  overwrite an existing link that points elsewhere.

## 4. Steps per batch (2K shown; 3K = replace 2k/2K)

- [x] **0. Quota check** (2.4 T used after the 2K download): `my_quota` ≥ 0.75 TB free.
- [x] **1. Download** (2K: job 2377, 980 ok / 0 bad, 287 GB) (CPU, 12 CPUs / 128G, ≈100 min, limited by the HF rate limit of 1 resolve per 3 s):
  `sbatch jobs/dl3dv_download/dl3dv_download.slurm 2K`
  Resumable (rerun = skips `DONE`). Check: `finished: ok N, bad M` in the log; failed scenes have `error.txt`.
  Smoke first: `sbatch jobs/dl3dv_download/dl3dv_download.slurm 2K 3 3` (3 scenes).
- [x] **2. Usable list** (980 / 980 usable, all OPENCV): `python3 jobs/dl3dv_convert/make_scenes_ok.py datasets/dl3dv_2k datasets/dl3dv_2k_mm`
- [~] **3. JPEG packages + checks** (convert array 2380: 0 failures, 53 GB; CPU checks 964 ok, 16 borderline = JPEG PSNR 37.1–38.0 < 38 or K off by 1–5e-6, kept like 1K's 5; GPU check array 2414 running) (CPU array, then GPU array on 1g slices):
  `SRC=$WORK/datasets/dl3dv_2k OUT=$WORK/datasets/dl3dv_2k_mm sbatch --array=0-23%12 jobs/dl3dv_convert/convert_1k.slurm 24`
  `SRC=… OUT=… sbatch --gres=gpu:nvidia_h200_1g.18gb:1 --array=0-7 jobs/dl3dv_convert/check_1k_gpu.slurm 14 0`
  `python3 jobs/dl3dv_convert/summarize_1k.py datasets/dl3dv_2k_mm` → `index.json`; drop failing scenes from `scenes_ok.txt`.
  Also writes `sparse/0/colmap.json` per scene (Parser fast path).
- [~] **4. Points** (jobs 2391–2400: 2 x H200, 4 x 2g, 4 x 1g; `BATCH=2k SLICES="h200:2 2g.35gb:4 1g.18gb:4" DEP=afterany:2380 bash jobs/dl3dv1k_points/submit_all.sh`; ≈4 min / scene on a full H200; retry: `SRC=… PKG=… EDGS_OUT=… CHK=… sbatch --gres=… jobs/dl3dv1k_points/retry_failed.slurm $WORK/experiments/edgs_2k_slim/_claims`) (GPU, any slice; per scene: undistort 4 s, DA3 39 s, delentropy 14 s, EDGS 305 s,
  DA3 check 8 s ≈ 6.2 min → ≈100 slice-hours per batch; 1K used 12 slices ≈ 10 h wall):
  `LIST=$WORK/datasets/dl3dv_2k_mm/scenes_ok.txt SRC=… PKG=… EDGS_OUT=$WORK/experiments/edgs_2k_slim CHK=$WORK/experiments/edgs_2k_da3_check_t08-16 bash jobs/dl3dv1k_points/submit_all.sh`
  then `sbatch --gres=gpu:nvidia_h200_3g.71gb:1 jobs/dl3dv1k_points/retry_failed.slurm $WORK/experiments/edgs_2k_slim/_claims`.
  Needs free slices: today 2279 holds the 4 full H200 and 2372 two 3g slices. Steps 1–3 are CPU only.
  Temp undistorted copies go to `datasets/dl3dv_<b>_undist` (`UND=${SRC}_undist` in `process_scene.sh`
  since 2026-12-02 05:14; the first ≈310 2K scenes used `dl3dv_1k_undist`, their `cfg_args` /
  `features_meta.json` paths were rewritten to `dl3dv_2k_undist`, backup
  `backups/dl3dv_pipeline_pre2k_20261202/edgs_2k_meta_pre_undist.tgz`). Copies are deleted per scene;
  only failed scenes leave one (2K: `1ca90e62`, DA3 check fitted 0 of 234 images).
- [x] **5. Merge** (done 2026-12-04: 978 of 980 usable, missing 1ca90e62 + d26afc87; 3912 links; split train 2077 / eval_seen 10 / eval_unseen 13; GPU check 2414: 0 failed): `python3 jobs/dl3dv_merge.py --batch 2k --base dl3dv_1k133 --out dl3dv_2k133` → links + `data/splits/dl3dv_2k133.json`.
- [ ] **6. Normals + kNN** (CPU, 96 CPUs / 384G):
  `FULL1K=1 SPLIT_NAME=dl3dv_2k133 sbatch --time=24:00:00 jobs/prep_036_nosky.slurm` (existing scenes skipped).
  Its loader checks every new scene exactly as the trainer does (EDGS cameras vs Parser views, reprojection, DA3 mask).
- [ ] **7. Scene cache** (CPU): `scripts/035_build_scene_cache.py` with the run's overrides and the new split
  (or let the first training start build it). Key ignores the split → the 1,112 cached scenes are reused.
- [ ] **8. Training**: `bash jobs/ffgsplat_041_2k_submit.sh` (041 model on the 2K split; refuses to submit until step 6 is done; `DRY=1` to print), or `FULL1K=1 SPLIT_NAME=dl3dv_2k133 … bash jobs/ffgsplat_036_bal_submit.sh`
  — 30-step memory smoke first; remind PERC_LAMBDA=0.5; MUON_EXTEND=1; launch only on an explicit go.
- [ ] **9. Research log**: entry for the data change (counts, failures, sizes).

## 5. Order

1. Script edits (§3) + the two new scripts.
2. 2K: steps 0–3 (CPU, can run alongside 2279 / 2372).
3. 2K step 4 when slices free up.
4. 2K steps 5–7 → split `dl3dv_2k133` (≈3,077 train scenes) usable.
5. Quota re-check + cleanup decisions (§2) → 3K steps 0–7 → split `dl3dv_3k133` (≈4,050 train scenes).

## 6. Known pitfalls

- Missing frames (5 benchmark scenes lacked `images_4` frames, EDGS job 608): the downloader's
  `frames_missing_png` check marks such scenes not-DONE; `make_scenes_ok.py` excludes them.
- Wrong resolution (07d9f972, 7103edc1 were 480x270): excluded by the `png_sizes` rule.
- HF 429 rate limits: the downloader pauses itself; keep `WORKERS=8`.
- Points jobs on 1g.18gb slices have a nominal 2 h cap (not enforced, see memory).
