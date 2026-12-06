# Research log

One entry per change that was trained. Newest last. Metrics are the eval split
(37 views), PSNR / SSIM / LPIPS, unless noted. All runs: bonsai, EDGS points (1M)
+ RoMa features, LayerNorm LitePT, augmentation (z-rot 180°, tilt 5°, scale
0.8–1.25, no mirror), Muon (moonlight, lr 2e-3), 20k steps, SH degree 1 from 10k,
3g.71gb MIG slice, ~1.6 s/step.

Run folders: `results/<run name>`; logs: `$WORK/logs/<job name>_<job id>.out`.

---

## 2026-10-14 · 015 — predicted position offsets (1.5 voxels)

**Change.** 012 + a zero-initialized offset head: each Gaussian's mean is
`input point + 0.0075 · tanh(·)` (bound = 1.5 LitePT voxels of 0.005).
`scripts/015_train_edgs_muon_offsets.sh`, job 498, wandb `8yb3t4cm`.

| step | 012 (no offsets) | 015 (offsets 1.5 vox) |
|---|---|---|
| 9k  | 21.37 / 0.757 / 0.403 | 21.85 / 0.771 / 0.389 |
| 15k | 21.98 / 0.767 / 0.395 | 22.23 / 0.780 / 0.381 |
| 20k | 22.07 / 0.770 / 0.393 | **22.36 / 0.784 / 0.378** |

**Findings.**
- Offsets help: +0.3 dB PSNR, +0.014 SSIM, −0.015 LPIPS at 20k; the gap is
  largest in SSIM / LPIPS (fine structure).
- Offsets stay small (mean |offset| ≈ 0.0016 vs mean scale ≈ 0.01); 2–3 % of
  the components sit at the bound, slowly rising during training.

---

## 2026-10-14 · 015 with offsets 2.5 voxels

**Change.** Same as 015 with `MAX_OFFSET_VOXELS=2.5` (bound 0.0125).
Job 506, wandb `w9jgtj6y`.

| step | 015 (1.5 vox) | 2.5 vox |
|---|---|---|
| 1k | 19.08 | 19.60 |
| 4k | 20.64 | 21.10 |
| 9k | 21.85 | 21.86 |
| 15k | 22.23 / 0.780 / 0.381 | 22.36 / 0.782 / 0.378 |
| 20k | 22.36 / 0.783 / 0.378 | 22.38 / 0.783 / 0.377 |

**Findings.**
- No gain at 20k (+0.02 dB, within noise); the early lead at 4k was noise.
- The bound was not limiting: with 2.5 vox the offsets grow only slightly
  (mean |offset| 0.0020 vs 0.0016) and the saturated fraction stays ~2 %
  (1.9 % vs 2.2 %). Keep 1.5 vox.

---

## 2026-10-14 · 016 — Fourier positional encoding of the input points

**Change.** 015 (offsets 1.5 vox) + positional encoding of the input points
(`models/pos_encoding.py`, `scripts/016_train_edgs_muon_offsets_pe.sh`):

- center = scene origin (with `data.parser.normalize`, the median of the COLMAP
  points; augmentation rotates/scales about it) — no per-batch center;
- one isotropic divider `r` = 95th percentile of `|coord|`, computed **after**
  augmentation → `p = R x / r` (rotates with the cloud, invariant to the
  augmentation's scale). Bonsai: r95 = 3.56 normalized units, max `|p|` ≈ 46,
  0.22 % of points beyond 1.5 r;
- encoding `[p | sin/cos(2^k π p)], k < 4` = 27 channels;
- two injection points:
  - `input`: concatenated after the RoMa MLP, `[rgb | mlp(RoMa) | PE]`,
    LitePT in_channels 67 → 94 — job 504, wandb `pdbb1nad`;
  - `embed`: added after LitePT's stem through a zero-initialized
    Linear(27 → 36) — job 505, wandb `3gglxh35`.

| step | 015 | 016 input | 016 embed |
|---|---|---|---|
| 1k | 19.08 | **20.05** | **20.02** |
| 2k | 20.26 | 13.18 | 19.36 |
| 3k | 19.95 | 14.88 | 20.98 |
| 4k | 20.64 | 13.30 | 15.93 |

Both cancelled at ~4k (checkpoints up to step 3999 kept).

**Findings.**
- PE speeds up early training: +1 dB over 015 at 1k, both variants alike.
- Then **both collapse on eval** (input from 2k, embed at 4k) while the
  *training* PSNR stays healthy (~21.5, ahead of 015) and training-time scales
  are normal (max ≈ 0.1, same as 015).
- The collapse is a **train / eval mode mismatch**: the same step-1999
  checkpoint of `input` gives 12.86 dB rendered in eval mode but 20.65 dB in
  train mode (same weights, pose and inputs); `embed` 19.36 vs 20.35. The only
  mode-dependent layer is DropPath (`model.drop_path=0.3`, active only in the
  attention stages 3–4; no BatchNorm with `model.norm=layer`, dropouts 0).
- Hypothesis (not verified): with absolute position available, the deep
  branches learn position-specific corrections tuned to the stochastic
  (dropped, ×1/keep) training forward; with all branches on in eval they
  overshoot. Without PE (015) this doesn't happen. `embed` collapses later
  because its PE path starts at zero.
- Suspected amplifier: the unbounded raw-p tail (|p| up to ~46 entering the
  stem conv next to O(1) inputs) → tested in the next two entries.

---

## 2026-10-15 · 016 without raw p

**Change.** 016 `input` with `POS_INCLUDE_RAW=false`: only the 24 bounded
sin/cos channels (in_channels 91); the tail still wraps (period 2).
Job 509, wandb `as0lhhc3`. *Running.*

| step | 015 | 016 input (raw p) | 016 input, no raw p |
|---|---|---|---|
| 1k | 19.08 | 20.05 | 19.95 |
| 2k | 20.26 | 13.18 | **13.02** |

**Findings.**
- Collapses on eval at 2k exactly like 504, with a fully bounded encoding
  (all channels in [−1, 1]); training PSNR healthy (21.1 mean over 1.5k–2.2k),
  scales normal (max ≈ 0.1).
- → The unbounded raw-p tail is **not** the cause (nor a visible amplifier):
  any absolute positional input in `input` mode triggers the collapse. The
  drop-path train/eval mismatch remains the main suspect.

---

## 2026-10-15 · 016 with raw p, radial clamp at r98

**Change.** 016 `input` with raw p and `POS_CLAMP=98`: still normalized by r95,
but before encoding every point farther than the 98th-percentile distance is
projected radially onto that sphere (direction kept). 98 % of points are
unchanged, the farthest 2 % are clamped; the whole encoding is bounded by
r98 / r95 = 1.16 on bonsai (was ~46).
Job 511, wandb `9087lgtc`. *Running.*

| step | 015 | 016 input (raw p) | 016 no raw p | 016 clamp r98 |
|---|---|---|---|---|
| 1k | 19.08 | 20.05 | 19.95 | 20.07 |
| 2k | 20.26 | 13.18 | 13.02 | **20.68** |
| 3k | 19.95 | 14.88 | — | **14.30** |

**Findings.**
- Best of all runs at 2k (20.68), then collapses on eval at 3k; training PSNR
  healthy (21.2 mean over 1.5k–2.3k).
- The clamp **delays** the collapse by ~1k steps but doesn't prevent it: every
  bounded variant collapses. The tail is at most an accelerator, not the cause.

---

## 2026-10-15 · 016 with raw p, clamp r98, no drop-path

**Change.** As the previous entry (raw p, radial clamp at r98, `input`) with
`model.drop_path=0.0` (LitePT default 0.3), so the training and eval forward
are the same network. Tests the drop-path hypothesis directly against 511.
Job 512 (overrides `model.drop_path=0.0`, own `trainer.output_dir` /
`wandb.name` with `_dp0`), wandb `bgwgg2ah`. 509 (no raw p) cancelled to
free its slice.

| step | 015 | 511 (clamp, drop-path 0.3) | 512 (clamp, drop-path 0) |
|---|---|---|---|
| 1k | 19.08 | 20.07 | 20.13 |
| 2k | 20.26 | 20.68 | 20.79 |
| 3k | 19.95 | 14.30 | **21.10** |
| 7k | 21.57 | — | 21.70 |
| 11k | 21.73 | — | 20.97 |
| 15k | 22.23 / 0.780 / 0.381 | — | 22.20 / 0.779 / 0.384 |
| 20k | 22.36 / 0.783 / 0.378 | — | 22.34 / 0.783 / 0.380 |

**Findings.**
- No collapse at 3k, where 511 (identical except drop-path) collapsed:
  **drop-path is the cause** of the eval collapse. The eval data path
  (canonical pose, no grid jitter) is unchanged, so it is not the cause.
- +1.15 dB over 015 at 3k. 511 cancelled after its collapse.
- The lead is gone by ~7k; **20k equals 015** (22.34 vs 22.36). One dip at
  11k (20.97, recovered by 12k). PE with raw p + clamp only speeds up the
  start.

---

## 2026-10-15 · 016 without raw p, no drop-path

**Change.** 509's setup (sin/cos only, `POS_INCLUDE_RAW=false`, `input`) with
`model.drop_path=0.0`. Pairs with 509 the way 512 pairs with 511.
Job 513 (overrides, own `_dp0` output dir / wandb name), wandb `4tlh1xuf`.

| step | 015 | 512 (raw p + clamp, dp 0) | 513 (no raw p, dp 0) |
|---|---|---|---|
| 1k | 19.08 | 20.13 | 19.99 |
| 2k | 20.26 | 20.79 | 20.97 |
| 3k | 19.95 | 21.10 | 21.18 |
| 9k | 21.85 | 21.95 | 21.84 |
| 15k | 22.23 / 0.780 / 0.381 | 22.20 / 0.779 / 0.384 | 22.49 / 0.786 / 0.375 |
| 20k | 22.36 / 0.783 / 0.378 | 22.34 / 0.783 / 0.380 | **22.59 / 0.789 / 0.373** |

**Findings.**
- No collapse at 2k, where 509 collapsed — same conclusion as 512, for the
  encoding without raw p. +0.7 dB over 015 at 2k.
- **Best run so far at 20k**: +0.23 dB / +0.006 SSIM / −0.005 LPIPS over
  015, ahead at every eval from 13k on (+0.2–0.3). Training PSNR is higher by
  about the same amount (23.05 vs 22.77, mean of 19–20k), so it fits the scene
  better rather than generalizing better (eval views are of the same scene).
- vs 512 (differs only in raw p + clamp): +0.25 dB at 20k. The raw linear
  channels seem to hurt late in training; one seed each, so treat this as weak
  evidence.
- Confound: 513 differs from 015 in PE **and** drop-path. 512 (also dp 0)
  equals 015, which hints that dp 0 alone is not worth much, but that is not
  measured.
- Global PE is a scene-location input: the gain is not expected to carry over
  to chunk-local PE or to unseen scenes.

---

## 2026-10-15 · 017 — larger Gaussians, SH 3, no augmentation

**Change.** 513's setup (sin/cos PE without raw p, drop-path 0, offsets 1.5 vox)
with: hard scale bound `head.max_scale` 1.0 → 0.4 and the scale-tail penalty
off (in 012–016 the penalty, 0.01 · Σ excess over 0.1, kept every scale ≤ 0.1);
SH degree 3, one degree per 1000 steps (was degree 1 from 10k); no
augmentation (no rotation / tilt / scale, no voxel jitter). Tests whether the
size bound and the missing view dependence cause the underfit.
`scripts/017_train_edgs_bigscale_sh3_noaug.sh`, job 514, wandb `rg5ev00l`.

| step | 513 | 017 |
|---|---|---|
| 1k | 19.99 | 24.44 |
| 3k | 21.18 | 25.84 |
| 9k | 21.84 | 27.81 |
| 15k | 22.49 / 0.786 / 0.375 | 28.53 / 0.889 / 0.256 |
| 20k | 22.59 / 0.789 / 0.373 | **28.72 / 0.891 / 0.253** |

**Findings.**
- **+6.1 dB over 513** (+0.10 SSIM, −0.12 LPIPS); ahead by 4.5 dB already
  at 1k. Best run by far; the gap to MCMC (32.8) drops from ~10 to ~4 dB.
- Train PSNR 28.25 (mean 19–20k) vs eval 28.72: still no overfitting.
- The bound is used: scale_max sits at 0.4 and ~21k of 1M Gaussians are
  above 0.1 (scale_mean 0.009); opacity_mean 0.055; offsets saturate more
  (4.1 % vs ~2 %, mean |offset| 0.0030).
- Three changes at once (scale bound / tail penalty, SH 3, no augmentation);
  which one carries the gain is not measured. The early 1k lead points at the
  scale bound or no augmentation rather than SH (degree ≥ 1 only from 1k).
- ~1.41 s/step, 42 GB reserved on the 3g.71gb slice.

---

## 2026-10-17 · 018 — 017 recipe on 120 DL3DV scenes

**Change.** The 017 setup (EDGS + RoMa, Muon, offsets 1.5 vox, sin/cos PE without
raw p, drop-path 0, max_scale 0.4 without tail penalty, SH 3) trained on many
scenes with `core/trainer_dl3dv.py`, `scripts/018_train_dl3dv_edgs.sh`:

- fixed split `data/splits/dl3dv_133.json` (133 DL3DV benchmark scenes with
  EDGS features; 7 failed extraction): 120 train, of which 10 are `eval_seen`
  (5 bounded / 5 unbounded), and 13 `eval_unseen` scenes never trained on
  (7 / 6); both evaluated on every 8th view at images_4 (960×540);
- every scene scaled so its COLMAP points' r95 = 3.56 (bonsai's). Unscaled
  DL3DV scenes are ~2× larger, and one forward OOM'd a full H200 (smoke 765).
  After scaling the EDGS r95 is 3.0–6.2 (COLMAP r95 is a loose proxy);
- all valid EDGS points in RAM; a fresh random 1M (bounded) / 1.25M
  (unbounded) per micro-batch; one fixed subset per scene for eval;
- mild augmentation (z-rot ±30°, tilt ±2°, scale 0.9–1.1, jitter);
- 8 views × grad accum 8 = 64 views per update, LR 4e-4, 60k steps, SH
  degree +1 every 2000 steps; full H200, `expandable_segments`, CUDA cache
  emptied around eval.

Smoke test (lazy mode, 4 training scenes, 100 steps, job 766): ~7.5 s/step,
peak 77 GB allocated / 82 GB reserved; eval at step 100 seen 12.48 / unseen
12.56 dB (pipeline check only).

Jobs 767 + 768 (`RESUME=latest`, after 767), 72 h each, wandb `khuy5mzi`:
startup 4 min (107.7 GiB of points in RAM), ~8.0 s/step wall (7.4 s GPU),
~78–82 GB allocated / 103.5 GB reserved. **Cancelled at ~step 100**, first
the 5-scene check below.

---

## 2026-10-17 · 018 on 5 bounded DL3DV scenes (adaptation check)

**Change.** The 018 run restricted to the first 5 bounded training scenes of
the split (`TRAIN_ENVIRONMENT=bounded TRAIN_LIMIT=5`: 0569e83f, 06da7966,
073f5a9b, 08539793, 093ef327); eval_seen = these 5, eval_unseen = the 13.
Same settings as the 120-scene run (accum 8, LR 4e-4), 20k steps, eval every
1000, train images every 250 steps (wandb `e0jhbid0`). Checks that the DL3DV adaptation (loader,
scaling, points) trains like the Mip-NeRF runs. Job 769.

~6.8 s/step, 64–67 GB allocated / 71.5 GB reserved. At step 1000:

| | PSNR | SSIM | LPIPS |
|---|---|---|---|
| eval_seen (5 bounded) | 19.16 | 0.604 | 0.488 |
| eval_unseen (13) | 13.95 | 0.515 | 0.579 |

Train PSNR ~19 at step 1230. The seen scenes train normally, so the adaptation
works. Unseen is expected to be low with 5 training scenes. **Stopped at step
~1230** to start the 120-scene run.

Restart of the 120-scene run: jobs 770 + 771 (`RESUME=latest`, after 770),
72 h each, same config as 767/768, wandb `n9w7wldz`. Step 5: 6.8 s/step,
68 GB allocated / 97.5 GB reserved.

**Results** (job 770: steps 0–12k on one H200, then cancelled; job 790 resumed it on
2 x full H200 with DDP, finished 2026-10-21 15:10 UTC; ~3.7 s/step, 101 GB reserved at the
end), step 59999, PSNR / SSIM / LPIPS:

| | eval_seen (10) | bounded / unbounded PSNR | eval_unseen (13) | bounded / unbounded PSNR |
|---|---|---|---|---|
| 018 | 19.54 / 0.672 / 0.399 | 19.96 / 19.13 | 17.58 / 0.616 / 0.442 | 17.48 / 17.69 |

- Seen rises to the end (18.23 at 10k, 19.09 at 28k, 19.54 at 60k); unseen is flat at
  17.4–17.6 from ~4k on, so the gap grows from 0.2 to 2.0 dB.
- Seen: bounded +0.8 dB over unbounded; unseen: no difference.

---

## 2026-10-20 · 019c — input→head skip, per-pixel background, kNN views + frustum cull (10 scenes)

**Change.** On top of 018 (`scripts/019_train_dl3dv_edgs_skip.sh`, all new
options default off, so 018 is unchanged):

- **input → head skip** ("U-Net style"): LitePT's input `x0 = [rgb |
  feature-MLP(RoMa) | PE]` (before the stem, which has no identity path) goes
  to the head as well: `[out | GELU(Linear(x0 → 64))]` → hidden layer 128 +
  GELU → output linears (`head.skip=concat`, `head.hidden_dim=128`);
- **colour residual**: `sh0 = (rgb_in − 0.5)/C0 + Δ`, every Gaussian starts at
  its input colour instead of grey (`head.color_residual`);
- **per-pixel random background** behind training renders instead of one
  colour per view (`trainer.random_bkgd_mode=pixel`); eval still on black;
- **kNN views**: each micro-batch = the next view of the scene's shuffled
  order + its 7 nearest training views by camera center
  (`data.train_view_sampling=knn`);
- **frustum culling** of the input subset to the micro-batch's 8 views, 48 px
  (5 % of max(W, H)) margin on every side, PE radius from the unculled subset
  (`trainer.frustum_cull=subset`, `trainer.cull_margin=0.05`); eval uses the
  whole fixed subset;
- points drawn / culled / gathered in the loader workers (CPU) instead of the
  main process (`dl3dv.points_in_workers`).

Setup: the split's 10 `eval_seen` scenes (5 bounded / 5 unbounded,
`dl3dv.train_on=eval_seen`; eval_seen = them, eval_unseen = the 13), grad
accum 4 (32 views per update), LR 4e-4, 10k steps, eval every 500, per-pixel
background, kNN views, the same 500k random points drawn per micro-batch for
every scene, 3g.71gb slices (memory fraction 1.0). Three runs:

| run | skip + rgb residual | culling | job | wandb |
|---|---|---|---|---|
| R0 | – | – | 830 | `gkp90oeq` |
| R3 | ✓ | – | step in hold 808 | `fba6f624` |
| R4 | ✓ | subset (model gets the visible part of the 500k) | step in hold 807 | `8xdn5flo` |

R0 → R3: the skip + colour residual; R3 → R4: culling.

Memory on the slice: kNN + culling keeps only 73–88 % of the subset
(neighbouring video frames see almost the same region, and one view already
sees most of a bounded scene). Before settling on 500k: 1M / 1.25M and 1M for
all OOM'd at step 1 (> 68 GB); 650k fit (24–53 GB). At 500k, first steps:
R0 22–52 GB, R3 30–53 GB, R4 31–46 GB allocated (394–433k points after
culling); ~3.3–4.7 s/step. Failed / stopped attempts were deleted from wandb.

**Interim results** (checked 2026-10-21 01:45 UTC; R0 / R3 at ~5.7k steps,
R4 at ~7.5k). All healthy: no OOM / NaN, evals every 500, checkpoints saved.

| run | step | s/step (wall) | reserved | ETA (UTC, 10-21) |
|---|---|---|---|---|
| R0 (job 830), no skip | 5700 / 10k | ~4.5 | 53.4 GB | ~07:15 |
| R3 (hold 808), skip | 5685 / 10k | ~4.5 | 54.4 GB | ~07:15 |
| R4 (hold 807), skip + cull | 7495 / 10k | ~3.4 | 52.8 GB | ~04:00 |
| 790 (018 DDP, 120 scenes) | 49.4k / 60k | ~4.5 | – | ~15:00 |

R4 is faster because culling keeps only 56–88 % of the 500k points. Eval
means (PSNR / SSIM / LPIPS) at step 5499, the last step all three have
reached:

| run | eval_seen (trained on) | eval_unseen (13) |
|---|---|---|
| R0 | 19.76 / 0.656 / 0.420 | 15.77 / 0.553 / 0.519 |
| R3 | 19.88 / 0.669 / 0.396 | 16.61 / 0.571 / 0.487 |
| R4 | 19.36 / 0.662 / 0.402 | 16.64 / 0.570 / 0.485 |

eval_unseen PSNR over training:

| step | 499 | 1499 | 2499 | 3499 | 4499 | 5499 |
|---|---|---|---|---|---|---|
| R0 | 14.01 | 15.77 | 15.92 | 15.78 | 16.07 | 15.77 |
| R3 | 15.26 | 16.42 | 16.66 | 16.51 | 16.61 | 16.61 |
| R4 | 15.09 | 16.40 | 16.49 | 16.54 | 16.41 | 16.64 |

- Skip + colour residual (R0 → R3): **+0.85 dB unseen**, LPIPS better on both
  sets; the lead is there from step 500 on.
- Culling (R3 → R4): unseen the same, seen within step-to-step noise (R4 seen
  19.72 at 6999), ~25 % faster.
- All three: unseen flat after ~2k steps while seen keeps rising, the same
  pattern as job 790 (expected with 10 training scenes).

**Final results** (step 9999; R4 9.7 h, R0 / R3 12.8–12.9 h of wall time), PSNR / SSIM / LPIPS:

| run | eval_seen (10) | bounded / unbounded seen | eval_unseen (13) |
|---|---|---|---|
| R0 | 20.48 / 0.671 / 0.402 | 20.76 / 20.19 | 15.85 / 0.555 / 0.515 |
| R3 | 20.42 / 0.680 / 0.385 | 20.78 / 20.06 | 16.44 / 0.568 / 0.487 |
| R4 | 19.88 / 0.673 / 0.389 | 20.37 / 19.39 | **16.56** / 0.570 / 0.484 |

- Skip + colour residual (R0 → R3): **+0.59 dB unseen** (+0.85 at 5.5k), LPIPS −0.028
  unseen / −0.017 seen; seen PSNR equal (−0.06).
- Culling (R3 → R4): unseen +0.12 dB, but **seen −0.54 dB** (bounded −0.41, unbounded
  −0.67), the same −0.52 as at 5.5k: a real loss, not step-to-step noise as read at 7k.
  ~25 % less wall time.
- R4 is the base of 022 (its unseen over the first 3 of the 13: 17.79).

**Full run (120 scenes).** The R4 config (skip + colour residual, per-pixel
background, kNN views, culling) on the whole training split, otherwise as
018 / job 790 (1M / 1.25M points, 64 views per update, LR 4e-4, 60k steps,
eval every 2000), 2 × full H200, 700G RAM. The skip should give back the
per-point detail LitePT's voxel pooling merges away. Submitted 2026-10-21 as
jobs 831 + 832 (`019_submit.sh c-full-chain`, `RESUME=latest`, 832 after
831), pending for GPUs (starts when 790 ends, ~15:00 UTC). Compare with 790.

**Results.** 831 and 832 failed at startup (torchrun child error, 15 s each); resubmitted
as job 833 (2 d 4 h 56 min, finished 2026-10-23 20:35 UTC, ~2.9 s/step, 91 GB reserved),
wandb `cjd69r1w`. Step 59999, PSNR / SSIM / LPIPS:

| run | eval_seen (10) | eval_unseen (13) | unseen bounded / unbounded PSNR |
|---|---|---|---|
| 018 (790) | 19.54 / 0.672 / 0.399 | 17.58 / 0.616 / 0.442 | 17.48 / 17.69 |
| 019c full (833) | 19.64 / 0.680 / 0.382 | **18.11 / 0.632 / 0.421** | 18.64 / 17.49 |

- **Unseen +0.53 dB**, LPIPS −0.021: the 10-scene gain of the skip carries over to the full
  data. Seen +0.10.
- The gain is on bounded unseen scenes (+1.16); unbounded −0.20.
- Same plateau shape: unseen 17.98 at 10k, best 18.23 at 52k; seen still rising slowly.

---

## 2026-10-22 · 020 — sky sphere of fake points (bonsai)

**Change.** A sphere of extra "sky" points around the scene, so sky / far
background / everything without EDGS points can get Gaussians too; the network
decides (through opacity) where it needs them. Design: `docs/chunking_implementation_plan.md`
("Sky / background").

- **Extraction** (`edgs_extract_ref.py --sky`, same file as the points): sphere
  centred at the mean μ of the valid EDGS points, radius **4σ** (σ = √(tr Σ / 3)
  of one Gaussian fitted to them), 200k Fibonacci points; frustum cull with the
  training views (sky points no view sees are dropped); greedy set cover → the
  minimum set of views; each sky point's reference view = the chosen view where
  it is most central; rgb + the 104-d RoMa / DINO features sampled there exactly
  as for the points (occlusion ignored). Appended to the same PLY / features.npz
  with `is_sky`. All 7 Mip-NeRF scenes in `experiments/edgs_feat_sky/` (job 836,
  3–5 min per scene; bonsai: 118k of 200k kept, 23 of 255 views, 0.22 % of the
  valid points outside 4σ; stump 4.4 %, bicycle 3.3 %).
- **Training** (`input.sky=true`): the sky points go in with all the scene
  points, **same voxel grid (0.005)**, same forward and head; an `is_sky` flag
  as the last feature channel (into the feature MLP).
- **PE radius** (`input.pos_radius=sigma`, both runs): r = |μ| + 4σ of the
  scene points in the training frame (sky excluded) = 0.544 + 4 × 1.218 =
  **5.418** on bonsai: the 4σ sphere's farthest point from the origin, so every
  point incl. the sky has |p| ≤ 1 (r95 would put the sky at |p| ≈ 1.4 and wrap).

Setup: `scripts/020_train_bonsai_sky.sh` (+ `jobs/ffgsplat_020.slurm`),
019c's settings on bonsai: skip concat 64 + hidden 128, colour residual,
per-pixel background, kNN views (anchor + 7 nearest; bonsai as a one-scene
multi-scene setup), frustum cull 5 %, mild augmentation, Muon 4e-4, SH 3 every
2000, max scale 0.4, offsets 1.5 vox, Fourier PE F4 without raw p, drop-path 0,
LayerNorm. Points from `edgs_feat_sky/bonsai`: a fixed 1M subset of the scene
points (seed 0) in both runs, + all 118k sky points with sky. 20k steps, 8
views / step, eval every 1000, 3g.71gb slices.

| run | sky | job | wandb |
|---|---|---|---|
| 020-sky | ✓ | 855 | `su3k9soz` |
| 020-nosky | – (sky rows dropped, same scene points, same r) | 856 | `66dy9qni` |

Smoke tests (100 steps): per step ~575k points after culling of which ~24k sky;
sky opacity 0.10 → 0.17 and scale 0.010 → 0.019 by step 100 (the sky is being
used); ~0.9 s/step (→ ~5 h for 20k), 17 GB allocated / 33 GB reserved (sky) vs
22 GB (no sky).

**Results** (bonsai test views, 37 images; 855 5 h 18 min, 856 4 h 37 min):

| run | PSNR @20k | SSIM | LPIPS | best PSNR (step) |
|---|---|---|---|---|
| 020-sky | **24.95** | **0.820** | **0.324** | 24.97 (18k) |
| 020-nosky | 24.49 | 0.811 | 0.337 | 24.56 (11k) |

| step | 1k | 2k | 3k | 5k | 10k | 15k | 20k |
|---|---|---|---|---|---|---|---|
| sky | 22.07 | 23.05 | 23.65 | 24.32 | 24.84 | 24.82 | 24.95 |
| no sky | 20.78 | 21.91 | 23.17 | 23.95 | 24.37 | 24.52 | 24.49 |

- **The sky helps: +0.47 dB / +0.009 SSIM / −0.013 LPIPS at 20k**, ahead at
  every eval, largest early (+1.3 dB at 1k, +1.1 at 2k). No-sky flattens after
  ~11k and drifts down slightly; sky keeps creeping up to the end.
- Sky use at the end: ~26k of ~644k points per step after culling are sky;
  sky opacity mean 0.03 (scene 0.08), scale mean 0.18 — few, large, faint
  Gaussians, i.e. the network uses them as a soft background.
- Caveat: r = 5.418 came from the training subset after the outlier filter,
  not from all valid points the sphere was built from (r = 5.923), so the
  farthest sky points reach |p| ≈ 1.09 (slight Fourier wrap). Fixed for 021.

---

## 2026-10-23 · 021 — complexity-based point selection (bonsai, quantile rule)

**Change.** The 1M scene points of 020-sky drawn by image complexity instead of
uniformly; sky points all kept.

- **Complexity per point** (`scripts/021_complexity_maps.py` + `edgs_extract_ref.py
  --complexity_dir`): delentropy maps (imgvibecheck, kernel 32, stride 4, "same" padding,
  float32 TIFF, `datasets/mipnerf/<scene>/delentropy_k32s4_<factor>/`), sampled at each
  row's reference pixel (points and sky). Extraction to `experiments/edgs_feat_sky_cplx/`
  (jobs 857 + 858; PLY byte-identical to `edgs_feat_sky`, the extraction is
  deterministic). Delentropy saturates at 5.0 with 32 x 32 windows (log2(1024) / 2):
  bonsai median 4.62, p1 3.46, p99 4.99.
- **Selection rule** (`input.subset=quantile`, designed in `$WORK/viewers/complexity`,
  after `docs/claude_complexity_distrib.pdf` fig. 2): complexity -> rank q in [0, 1];
  keys = beta q + Gumbel; floor: in each of 50 equal-width complexity bins the
  min(100, available) top-key points; of the rest of the 1M, 5 % uniform and 95 % the
  largest keys (= without replacement with probability ~ exp(4 q)). Bonsai: rate per
  complexity decile (x uniform) 0.17 0.23 0.30 0.42 0.58 0.81 1.13 1.56 2.09 2.71; median
  complexity of the chosen points 4.939 vs 4.627 (training log = viewer).
- Discarded on the way: min-max weights exp(rho) (koalags, `input.subset=complexity`):
  the saturation + ~0 outliers squeeze rho into ~0.9-1 (p99 / p1 weight 1.1-1.4x); with a
  p1-p99 clip 2.7x but per-point weighting follows the histogram (fig. 1 behaviour at small
  budgets); per-bin quotas: steps / dips at the saturated bin. Job 871 / 872 (clip
  variant) cancelled before the first eval.

Setup: `scripts/021_train_bonsai_complexity.sh` with `SUBSET=quantile`
(+ `jobs/ffgsplat_021.slurm`), otherwise 020-sky (sky + is_sky flag, 019c settings,
20k steps, 8 views / step, 3g.71gb). Job 935, wandb `tnghdtvw`.

Caveat for the comparison with 020-sky (no matched random run, by choice): the PE radius
differs too. 021 uses r = |mu| + 4 sigma of all valid scene points = 0.545 + 4 x 1.345 =
**5.923** (the set the sky sphere was built from: sky at |p| <= 1); 020 used 5.418 from its
subset after the trainer's far-outlier filter (sigma is sensitive to those few points), so
in 020-sky the farthest sky points reach |p| ~ 1.09.

**Results** (bonsai test views, 37 images; job 935, 5 h 18 min):

| run | PSNR @20k | SSIM | LPIPS | best PSNR (step) |
|---|---|---|---|---|
| 020-sky (uniform 1M, r 5.418) | **24.95** | **0.820** | **0.324** | 24.97 (18k) |
| 021-quant (complexity 1M, r 5.923) | 24.56 | 0.816 | 0.335 | 24.81 (15k) |
| 020-nosky | 24.49 | 0.811 | 0.337 | 24.56 (11k) |

| step | 1k | 2k | 3k | 5k | 10k | 15k | 20k |
|---|---|---|---|---|---|---|---|
| 020-sky | 22.07 | 23.05 | 23.65 | 24.32 | 24.84 | 24.82 | 24.95 |
| 021-quant | 21.70 | 22.69 | 23.33 | 24.00 | 24.68 | 24.81 | 24.56 |

- **No gain from the complexity selection here: −0.39 dB vs 020-sky at 20k**
  (−0.2 to −0.4 at almost every eval; only at 15k level). It plateaus at ~24.7
  from 10k and is noisier late (24.56–24.81); final SSIM / LPIPS between
  020-sky and no-sky.
- Sky use similar to 020-sky (~25.5k sky points per step, scale mean 0.18),
  sky opacity a bit higher (0.049 vs 0.030); more points survive the cull
  (~776k vs ~644k per step at the last step; not investigated).
- Not separable from the PE-radius change (5.923 vs 5.418): a matched run
  (uniform subset on `edgs_feat_sky_cplx` with r = 5.923) would tell which one
  costs the 0.4 dB. Not run.

---

## 2026-10-23 · 022 — sky sphere on DL3DV (10 scenes, 3 unseen)

**Change.** 020's sky sphere in the DL3DV trainer (`core/trainer_dl3dv.py`, all
defaults unchanged for 019): with `input.sky`, every sky point of the scene goes
into every forward on top of the `points_bounded / unbounded` scene points (frustum
culled the same way), flag = last feature channel; `input.pos_radius=sigma`: fixed
r = |mu| + 4 sigma of all valid scene points (as 021). New `dl3dv.eval_unseen_limit`
(first N of the 13 eval_unseen scenes).

Setup: `scripts/022_train_dl3dv_sky.sh` (+ `jobs/ffgsplat_022.slurm`) = 019c's R4
(train on the 10 eval_seen scenes, 5 bounded / 5 unbounded, 500k points, grad accum
4, kNN views, cull subset 5 %, 10k steps, eval every 500) + sky + 4 sigma PE; points
from `edgs_feat_dl3dv_sky_cplx` (job 874; complexity not used, uniform subset);
eval_unseen = 07d9f972, 0a1b7c20, 26fd2335. 1 x full H200 (memory fraction 0.9).
Job 1011, wandb `5lv2mflh`. Sky-only (no matched no-sky run, by choice); R4 is the
nearest reference but differs in the PE radius (r95 there).

Smoke test (job 1010, `jobs/ffgsplat_022_smoke.slurm`, 3g.71gb):
`scripts/022_check_sky.py` on the 13 scenes: 60k–152k sky points per scene, **none
removed by the outlier filter** (sky extent 6–37 % of the 86-unit limit), sky max |p|
<= 1.000 everywhere (r 5.0–32.1), flag correct. 100 steps: ~430k points per step after
culling (~46k sky), sky opacity 0.10 → 0.20, 4.2 s/step, peak 63 GB allocated on the
slice (R4: 46) → moved to a full H200: 1.9 s/step, 35 GB allocated / 58 reserved
(first 20 steps), ~5.5 h for 10k + evals.

**Results** (step 10k; job 1011, 6 h 36 min on a full H200, ~1.9–2.2 s/step, 64 GB
reserved). R4 = 019c R4 at 10k; its unseen number recomputed over the same 3 scenes:

| run | eval_seen (10) | bounded / unbounded PSNR | eval_unseen (3) |
|---|---|---|---|
| 019c R4 (no sky, r95 PE) | 19.88 / 0.673 / 0.389 | 20.37 / 19.39 | 17.79 / 0.638 / 0.445 |
| 022 (sky, 4 sigma PE) | **21.39 / 0.699 / 0.363** | 21.52 / 21.26 | **18.09 / 0.638 / 0.439** |

Seen PSNR per scene (R4 → 022): 032dee9f 21.13 → 22.32, 165f5af8 20.20 → 20.72,
1de58be5 20.35 → 23.56, 2beaca31 20.16 → 21.26, 3bb3bb4d 22.12 → 22.79, 9fb0588f 19.84 →
20.99, a401469c 20.65 → 20.88, d904ae29 18.68 → 19.27, e78f8ceb 18.57 → 19.07, ff592398
17.08 → 22.99. Unseen: 07d9f972 19.65 → 20.18, 0a1b7c20 19.00 → 18.98, 26fd2335 14.73 → 15.11.

- **Seen +1.51 dB**, better on all 10 scenes; +1.02 without ff592398 (R4's 17.08 there
  is an outlier, R3 had 19.45). Also +0.96 over R3 (20.42). Unbounded gains more
  (+1.87) than bounded (+1.15), as expected from a sky.
- **Unseen +0.30 dB**, LPIPS −0.006, SSIM equal; 3 scenes only, within noise. Flat
  from step 500 (18.0 → 18.1, best 18.38 at 6.5k) while seen keeps rising: the same
  10-training-scenes pattern as 019c. 26fd2335 (unbounded) stays bad (15.1).
- Seen still rising slowly at 10k (21.38 at 9k), plateauing.
- Sky use at the end: ~39–45k of ~390–450k points per step are sky, sky opacity
  ~0.08–0.09 (scene ~0.08–0.14), sky scale ~0.22–0.25: denser use than on bonsai.
- Not separable from the PE change (4 sigma vs r95), and no no-sky run with the same r.

**Full run (120 scenes).** 022 (sky + 4 sigma PE) with the 019c full setup (job 833):
train split, 1M / 1.25M points, 2 x full H200 x grad accum 4 = 64 views per update,
LR 4e-4, 60k steps, eval every 2000 on the 10 eval_seen + all 13 eval_unseen; 96 CPUs,
700G, CUDA memory fraction 0.9. Submitted 2026-10-23 as jobs 1016 + 1017 (chained,
`RESUME=latest`; env overrides on `jobs/ffgsplat_022.slurm`). Baseline 833 at 60k:
seen 19.64 / 0.680 / 0.382, unseen (13) 18.11 / 0.632 / 0.421.

**Results** (job 1016 reached 60k: 2 d 12 h, ~3.4 s/step, peak 100 GB allocated / 103 GB
reserved per GPU; 1017 only resumed at step 59999 and exited; wandb `uu1pmhjd`), step 59999,
PSNR / SSIM / LPIPS:

| | eval_seen (10) | eval_unseen (13) | bounded / unbounded unseen PSNR |
|---|---|---|---|
| 833 (019c full, no sky, r95 PE) | 19.64 / 0.680 / 0.382 | 18.11 / 0.632 / 0.421 | |
| **022 full** | **20.59 / 0.691 / 0.372** | **19.03 / 0.641 / 0.412** | 19.20 / 18.84 |

- **+0.95 dB seen, +0.92 dB unseen** over 833: the sky + 4 sigma PE gain carries over to the
  full data and, unlike on 10 scenes, also to unseen scenes.
- Unseen plateaus early: 18.93 at 10k, 19.02 at 22k, 19.03 at 60k (oscillating ±0.15 in
  between, mostly unbounded scenes). Seen still creeping up at the end (+0.02 dB / 4k steps).
- Still underfits: train PSNR ~19.7 (last 10k steps) vs seen eval 20.6.
- Unseen per scene: 07d9f972 20.76, 0a1b7c20 21.05, 26fd2335 18.43, 2f3e1c0f 18.21,
  3b7529dc 19.70, 3bb894d1 19.57, 5c3af581 17.91, 6d81c5ab 14.93, 7a9f9766 19.67, ba55c875
  21.45, d3af8212 21.07, dafa9c7c 15.66, ef59aac4 18.98. Worst: 6d81c5ab and dafa9c7c (SSIM 0.33).
- On the 3-scene unseen subset used by the 10-scene runs: **20.08** (025: 18.84, 026: 18.93;
  see 026).

---

## 2026-10-23 · 023 — effective receptive field (for the chunk overlap; no training)

`scripts/023_receptive_field.py` (job 1012, `jobs/ffgsplat_023_rf.slurm`): for 32
random scene points (+ 8 sky points) per scene, the gradient of one random projection
of the point's predicted Gaussian w.r.t. every input point's features (query itself
excluded); C(d) = share of that influence from points within d (~ what a chunk face
with overlap d cuts away, to first order). 4 eval_seen scenes (1de58be5, 2beaca31
bounded; 032dee9f, 9fb0588f unbounded), their fixed eval subsets. Normalized frame
(voxel 0.005). JSON in `results/023_rf_{022,019c}.json`.

Share of the influence within d (median over the 32 scene-point queries):

| ckpt | scene | 0.025 (5 vox) | 0.1 (20 vox) | 0.32 | 0.64 | 1.28 | 2.56 | 95 % radius |
|---|---|---|---|---|---|---|---|---|
| 019c full, step 50k (1M / 1.25M) | 1de58be5 | 4 % | 7 % | 22 % | 53 % | 85 % | 99 % | 1.90 |
| | 2beaca31 | 25 % | 29 % | 40 % | 63 % | 90 % | 99 % | 1.60 |
| | 032dee9f | 29 % | 32 % | 42 % | 67 % | 91 % | 99 % | 1.63 |
| | 9fb0588f | 33 % | 38 % | 48 % | 66 % | 88 % | 98 % | 1.72 |
| 022, step 2k (500k + sky) | 1de58be5 | 2 % | 19 % | 42 % | 80 % | 95 % | 100 % | 1.31 |
| | 2beaca31 | 57 % | 68 % | 78 % | 90 % | 97 % | 100 % | 0.89 |
| | 032dee9f | 39 % | 46 % | 57 % | 89 % | 98 % | 100 % | 0.93 |
| | 9fb0588f | 72 % | 81 % | 88 % | 94 % | 99 % | 100 % | 0.73 |

- The trained model (019c) is **far from local**: the attention stages (3–4) bring
  most of the influence from 0.3–1.5 away; within 20 voxels only 7–38 %. The early
  022 checkpoint is more local (less trained: the far context is learned).
- Per point the influence falls ~100× from 0.01 to 0.1 and again ~10–100× by 1.28,
  but there are many more far points, so the far field adds up.
- Sky points take their influence from far (50 % only at 1.5–2.8): sparse
  neighbourhoods, the windows of 1024 points span large distances.
- For chunking an existing checkpoint, an overlap that keeps 90 % of the influence
  would be ~1.3 (256 voxels), i.e. cells of the scene's size: exact chunked inference
  is not affordable for 019c. First-order only; the real effect is measured by
  `scripts/023_chunk_eval.py` (chunked vs full renders, `jobs/ffgsplat_023_chunk.slurm`).

---

## 2026-10-24 · 024 — EDGS v2: RoMa matching + features at the image resolution (bonsai)

**Change.** Re-extraction of bonsai (images_2, 1559 x 1039) with new opt-in flags of
`edgs_extract_ref.py` (defaults = the old extraction), motivated by the 2D comparison in
`$WORK/viewers/roma_res` / the "Potential feature problems in RoMa" section of the 200 doc:

- matching: RoMa coarse at **560 x 840** (`--roma_coarse aspect`, 3:2 instead of a squashed
  560 x 560) + RoMa's **refinement pass at 1040 x 1560** (`--roma_refine native`; EDGS used the
  560 x 560 flow, bilinearly resized);
- features: VGG roma1/2/4 on the **native image** (`--feat_native`), DINOv2 at the native aspect
  (1036 x 1554, pos embed interpolated) with **patch stride 7** (`--dino_stride 7`): 147 x 221
  tokens instead of 40 x 40;
- new PCA basis `experiments/edgs_feat/pca/mipnerf7_native_s7_basis.npz` (7 Mip-NeRF scenes x 60
  training images, same 8/16/32/48 dims), job 1020;
- extraction `experiments/edgs_feat_sky_cplx_v2/bonsai` (job 1021, 468 s vs 265 s): 4,615,802
  valid of 4,620,257 (old: 4,601,358 of 4,618,184): **3.8x fewer points rejected** by the
  reprojection tolerance (4.5k vs 16.8k); uv colour check 0.017 (old 0.011, limit 0.05).

Training: `scripts/021_train_bonsai_complexity.sh` with `SUBSET=random` (uniform 1M + all sky =
020-sky's setup, 20k steps, 3g.71gb), only `input.edgs_dir` changed; job 1022, wandb `4vmz5m1n`.
Reprojection median 0.43 px (020/021: 0.51). PE radius |mu| + 4 sigma = **5.472** (sigma 1.229
vs 1.345 on the old points: fewer far outliers), i.e. close to 020-sky's 5.418, so the comparison
with 020-sky (24.95 dB) is nearly matched in r. ~0.85 s/step.

**Results** (finished 2026-10-24 05:40 UTC, 37 test views, step 19999):

| bonsai 20k | PSNR | SSIM | LPIPS | best PSNR |
|---|---|---|---|---|
| 020-sky (old features, job 855, `su3k9soz`) | 24.95 | 0.820 | 0.324 | 24.97 @ 18k |
| **024 (v2)** | **25.07** | **0.837** | **0.306** | 25.08 @ 18k |

- SSIM +0.010…+0.018 and LPIPS −0.012…−0.022 at **every** eval (1k–20k): consistent gain in
  structure / perceptual quality.
- PSNR level: −0.17…+0.19 dB through the run, +0.11 at the end; behind mid-run (5k–12k), ahead
  from 13k on.
- One scene, one seed; the test at scale is the DL3DV v2 extraction (job 1127, trim 0.75 % sigma).
- Added to the 200 doc (roma-res section, "Result: bonsai with v2 features", `RUN_DATA.romav2`).

---

## 2026-10-24 · 025 — EDGS v2 on DL3DV (10 scenes, 3 unseen) vs 022

**Change.** Same as 022 (job 1011: R4 setup + sky 4σ, PE radius |mu| + 4σ, 10k steps, one
full H200), only the input:

- extraction `experiments/edgs_feat_dl3dv_sky_cplx_v2_trim` (job 1127, all 133 scenes, ~272 s
  each, 271 GB): RoMa coarse 560 x 994 (native aspect, no refine pass), VGG on the native
  960 x 540 image, DINO at the native aspect with stride 7, PCA `dl3dv140_native_s7_basis.npz`;
- sky sigma **trimmed** (`--sky_sigma_mode trim --sky_trim 0.0075`: drop the 0.75 % farthest
  from the per-axis median, then mean / std). The plain std blew up on far mis-triangulations
  (v2-std 165f5af8: PE radius 91, run 1079 cancelled); MAD was too tight (15–37 % outside on
  Mip-NeRF outdoor), trim 1 % 2.3–4.7 % outside. Over the 133 scenes: sigma 0.12–0.87x the old
  one (median 0.58), points outside the sphere median 4.2 % (old 1.2 %), max 7.9 % (ff592398);
  colour check median 0.024 (old 0.015), 4 scenes > 0.045 (c37109a5 0.051);
- `input.sigma_from=sky`: PE mu / sigma from the stored sphere (new option in
  `data/edgs_points.py`), so r = the sphere's radius in the training frame.

PE radii 4.20–7.94 (022: 5.00–32.06; 26fd2335 32.06 → 7.94, 032dee9f 16.08 → 7.49). Sky points
117k per seen scene on average (022: 105k). Job 1261, wandb `miw6hbr3`, ~1.7–2.2 s/step,
~58 GB reserved early on.

**Results** (finished 2026-10-24 20:44 UTC, 6 h 31 min), step 9999, PSNR / SSIM / LPIPS:

| | eval_seen (10) | eval_unseen (3) |
|---|---|---|
| 022 (1011) | 21.39 / 0.699 / 0.363 | 18.09 / 0.638 / 0.439 |
| **025** | 21.38 / 0.700 / 0.360 | **18.84** / 0.647 / 0.431 |

- Seen: a tie (−0.01 dB, SSIM / LPIPS marginally better); per scene −0.21…+0.26 dB, no pattern
  by bounded / unbounded. The bonsai v2 gain in SSIM / LPIPS (+0.017 / −0.018) does not show
  up on DL3DV at 960 x 540.
- Unseen +0.75 dB comes **entirely from 26fd2335**: 15.11 → 17.43 (+2.33 dB, LPIPS 0.604 → 0.566),
  the scene whose PE radius was 32.06 with the old sigma and is 7.94 now. 07d9f972 −0.04,
  0a1b7c20 −0.05. So the gain is most likely the robust sigma (PE scale), not the features.
- 025 is ahead on unseen from the first eval (19.0 vs 18.0 at 500 steps), again from 26fd2335.
- Next to separate the two: old features + trimmed sigma (needs a re-extraction of the sky /
  sigma only, or a sigma override computed from the old points).

---

## 2026-10-24 · 026 — wider backbone + decoder blocks (10 scenes, 30k steps)

**Finding.** The decoder never had blocks: `ModelConfig.dec_depths` stayed at LitePT's
`(0, 0, 0, 0)` since the scaffold (a45d6fd), so `dec_conv=True` did nothing and every
decoder stage was `Linear(coarse) + Linear(skip)` (+ norm / act). The finest stages were also
narrow (36 / 72 ch, stem 91 → 36). All runs underfit (025: train PSNR ~21.1 vs seen eval
21.4; 1016: ~19.3 vs 20.0), and the v2 features tied with the old ones in 025.

**Change** (overrides on 025's command, same data: v2_trim + `input.sigma_from=sky`):
`input.feature_mlp_dim` 64 → 128 (stem input 155), `model.enc_channels` (64, 128, 192, 384,
504), `model.enc_num_head` (4, 8, 12, 16, 21) (head dim 24: LitePT's 3D RoPE needs a multiple
of 6; 384 / 12 crashed, smoke job 1262), `model.dec_depths` (1, 1, 1, 1) conv blocks,
`model.dec_channels` (128, 128, 192, 384), `model.dec_num_head` (4, 4, 8, 16), `head.skip_dim`
128 (`hidden_dim` 128). 17.9M Muon + 10.3M AdamW params (025: 11.2M + 1.95M). Smoke (job 1263,
60 steps + eval): ~91 GB reserved, ~3.4 s/step (025: ~58 GB, ~2.1 s).
**30k steps** (`NUM_STEPS=30000`; LR schedule stretched over 30k, so its 10k point is not
directly comparable to 025's end), eval every 500, one full H200, 48 h limit; job 1264,
wandb `vkzauv9t`.

**Results** (finished 2026-10-26 04:48 UTC, 31 h 25 min, ~3.5 s/step, peak 91 GB allocated /
94 GB reserved), PSNR / SSIM / LPIPS:

| | eval_seen (10) | eval_unseen (3) |
|---|---|---|
| 025, 10k | 21.38 / 0.700 / 0.360 | 18.84 / 0.647 / 0.431 |
| 026, 10k (of 30k) | 21.68 / 0.718 / 0.336 | 19.17 / 0.652 / 0.416 |
| **026, 30k** | **22.61 / 0.738 / 0.315** | 18.93 / 0.658 / 0.417 |
| 022 full (1016), 60k, 120 scenes | 20.59 / 0.691 / 0.372 | **20.08** (same 3 scenes) |

- **Seen +1.23 dB** over 025 (+0.30 at the same step count), better on all 10 scenes:
  032dee9f 22.38 → 24.22, 165f5af8 20.77 → 21.45, 1de58be5 23.82 → 25.89, 2beaca31 21.13 →
  22.57, 3bb3bb4d 22.58 → 24.19, 9fb0588f 20.88 → 22.02, a401469c 20.97 → 21.78, d904ae29
  19.19 → 20.56, e78f8ceb 19.20 → 20.52, ff592398 22.85 → 22.94. Train PSNR ~22.5 (last
  5k steps) ≈ seen eval: the underfitting gap of 025 (21.1 vs 21.4) is gone.
- **Unseen does not improve**: 19.32 at 1k (best), 18.7–19.2 from 2k on, 18.93 at the end
  (+0.09 over 025, within noise). Per scene: 07d9f972 20.20, 0a1b7c20 19.23, 26fd2335 17.35.
  Bounded unseen 19.71, unbounded (26fd2335 only) 17.35.
- The extra capacity goes into the 10 training scenes. The full run with the narrow model
  and old features is +1.15 dB better on the same 3 unseen scenes (20.08: 07d9f972 20.76,
  0a1b7c20 21.05, 26fd2335 18.43): scene count matters more for generalization than width.
  Not a clean comparison (1016: 1M / 1.25M points, old features + old sigma, 60k steps x 64
  views).
- Next: the wide model on the full data (bf16; memory check at 1M / 1.25M points, job 1352).

---

## 2026-10-26 · 027 — wide model on the full data, bf16 (120 scenes, 60k steps)

**Why.** 026 fixed the underfitting on 10 scenes (seen +1.23 dB) but not unseen (18.93),
while the narrow full run (1016) reached 20.08 on the same 3 unseen scenes: generalization
needs the scene count. 027 = 026's model on 1016's setup.

**Change** vs 1016 (022 full): 026's model (`input.feature_mlp_dim` 128, `model.enc_channels`
(64, 128, 192, 384, 504), `enc_num_head` (4, 8, 12, 16, 21), `dec_depths` (1, 1, 1, 1),
`dec_channels` (128, 128, 192, 384), `dec_num_head` (4, 4, 8, 16), `head.skip_dim` 128), the
v2_trim features + `input.sigma_from=sky`, and **`trainer.amp=bf16`** (new option: autocast
on the model forward; spconv runs fp16, predictions cast back to fp32). Rest as 1016: train
split, 1M / 1.25M points + all sky, 2 x full H200 x grad accum 4 x 8 views = 64 views per
update, LR 4e-4, 60k steps, eval every 2000 on 10 eval_seen + 13 eval_unseen. Three changes
at once vs 1016 (width, features, sigma).
Note: 027's input is **not** 1016's: v2_trim features (native-res VGG, DINO stride 7) and
trimmed sky σ vs 1016's old features (DINO stride 14 at 560×560) and σ from all points.
At 50k: seen 20.21 / unseen 18.74 vs 1016's 20.55 / 19.02 (−0.3 dB). 028 separates the two.

Memory check (job 1352, 1 H200, 40 steps on 4 training scenes at full points): bf16 72 GB
allocated / 76 GB reserved, ~2.5 s/step; fp32 98 / 105 GB, ~5.6 s/step (bf16: −27 % memory,
2.2x faster). Submitted with `jobs/ffgsplat_027_submit.sh` (96 CPUs, 700G, 72 h, one job;
expected ~45 h).

**Results** (job 1353, finished 2026-10-28 21:32 UTC, 2 d 6 h; ~3.2 s/step, 107 GB reserved
per GPU, wandb `1084uxfo`), step 59999, PSNR / SSIM / LPIPS:

| | eval_seen (10) | eval_unseen (13) | unseen bounded / unbounded PSNR |
|---|---|---|---|
| 1016 (022 full) | 20.59 / 0.691 / 0.372 | 19.03 / 0.641 / 0.412 | 19.20 / 18.84 |
| **027** | 20.28 / 0.677 / 0.388 | 18.80 / 0.632 / 0.425 | 18.96 / 18.61 |

- **−0.31 dB seen, −0.23 dB unseen** vs 1016, behind at every eval from 2k on (−0.6 / −0.3
  at 2k, −0.3 / −0.2 to −0.4 after): the wide model does not help on the full data with
  this input. Not separable from the features / σ change (→ 028).
- Unseen plateau as 1016: 18.59 at 10k, 18.80 at 60k (best).
- Unseen per scene vs 1016: 07d9f972 20.51 (−0.26), 0a1b7c20 20.60 (−0.45), 26fd2335 18.59
  (+0.17), 2f3e1c0f 18.08 (−0.13), 3b7529dc 19.00 (−0.70), 3bb894d1 18.97 (−0.60), 5c3af581
  18.26 (+0.35), 6d81c5ab 15.07 (+0.14), 7a9f9766 19.55 (−0.12), ba55c875 21.05 (−0.40),
  d3af8212 20.52 (−0.55), dafa9c7c 15.73 (+0.08), ef59aac4 18.42 (−0.57).
- On the 10-scene runs' 3 unseen scenes: 19.90 (1016: 20.08, 026: 18.93).

---

## 2026-10-28 · 028 — wide model + bf16 on 1016's input (120 scenes, 60k steps)

**Why.** 027 trails 1016 by ~0.3 dB (seen and unseen) but changes width, features, σ and
precision at once. 028 = 027 with 1016's input, so 028 vs 1016 isolates width + bf16 and
028 vs 027 isolates v2_trim features + sky σ (jointly).

**Change** vs 027: `input.edgs_dir=edgs_feat_dl3dv_sky_cplx` (old features, as 1016) and
`input.sigma_from=points` (default, as 1016). Everything else as 027. Submitted with
`jobs/ffgsplat_028_submit.sh` (job 1410, queued behind 027).

**Status: incomplete (node failures).** Job 1410 ran twice:

- 1st start 2026-10-29 03:00 UTC (wandb `nlmg3ej9`): reached ~10.8k steps, then the node
  failed (wandb silent from 12:03, Slurm `NODE_FAIL` 2026-10-30 12:52). Checkpoints
  `step_003999` … `step_009999` are from this run.
- Requeued by Slurm 2026-10-30 14:23 (wandb `2ejke9nd`): **started from scratch** (the
  submit has no `RESUME`, and `RESUME=latest` looks in the 022 script's output dir, not
  `trainer.output_dir`), overwrote `step_001999`, got SIGTERM at step ~2960 (16:56), then
  hung until the 72 h `TIMEOUT` (2026-11-03 10:19).

Eval so far (PSNR, seen / unseen), same steps as 1016 and 027:

| step | 1016 | 027 | 028 |
|---|---|---|---|
| 2k | 18.32 / 18.16 | 17.69 / 17.83 | 17.49 / 17.45 |
| 4k | 19.17 / 18.70 | 18.83 / 18.50 | 18.35 / 18.03 |
| 6k | 19.37 / 18.77 | 18.99 / 18.62 | 19.01 / 18.35 |
| 8k | 19.58 / 18.83 | 19.19 / 18.63 | 19.05 / 18.22 |
| 10k | 19.70 / 18.93 | 19.40 / 18.59 | 19.20 / 18.28 |

At 10k: 19.20 / 0.646 / 0.425 seen, 18.28 / 0.615 / 0.453 unseen. 028 is not ahead of 027
(−0.2 / −0.3 at 10k), so far nothing points to the v2 input as the cause of 027's gap; too
early to conclude. Resume from `step_009999.pt` with an explicit `RESUME=<path>` when the
nodes are back.

---

## 2026-11-04 · 029 — where the all-scenes models fail (analysis, no training)

Inference-only analyses of 018 (`n9w7wldz`, no skip / no sky) and 1016 (`uu1pmhjd`, 022
full) on the 13 eval_unseen + 10 eval_seen scenes. Scripts `scripts/029_error_by_distance.py`,
`029_export_ply.py`, `029_voxel_collapse.py`; viewer `$WORK/viewers/distance`
(`prep_distance.py`); predicted Gaussians as PLYs in `experiments/029_gaussians/<run>/`.

**Error by distance from the scene centre.** Every pixel binned by the 3D point it shows,
from a z-buffer of all valid EDGS points (independent of the model, so the bins are the same
for every checkpoint), distance |x| in frame units (every scene has COLMAP r95 = 3.56);
"empty" = no EDGS point behind the pixel. Steps 2k → 60k, PSNR pooled over the scenes:

| band (pixel share) | 018 unseen @60k | 018 Δ unseen / seen | 1016 unseen @60k | 1016 Δ unseen / seen |
|---|---|---|---|---|
| \|x\| < 1 (45 %) | 17.92 | +0.55 / +3.16 | 18.71 | +0.80 / +1.90 |
| 1–2 (34 %) | 17.07 | +0.42 / +2.36 | 17.87 | +0.69 / +1.96 |
| 2–4 (17 %) | 16.39 | +0.49 / +2.47 | 17.20 | +0.71 / +2.67 |
| 4–8 (1.3 %) | 16.13 | +1.40 / +1.13 | 16.72 | +0.90 / +2.97 |
| > 8 (0.6 %) | 17.38 | +1.18 / +2.28 | 18.00 | +0.57 / +2.40 |
| empty (2.5 %) | 8.75 | −0.61 / +5.78 | 20.91 | +0.23 / +7.30 |

- The hypothesis "unseen scenes keep improving at the centre but not far away" does not hold:
  on unseen scenes every band gains only +0.4–0.9 dB (018: up to +1.4 in the sparse far bands),
  nearly all of it before 10k; on seen scenes every band keeps improving (+1.1–3.2). The
  seen / unseen gap grows at every distance.
- PSNR does fall with distance (unseen 1016: 18.7 at the centre → 16.7 at 4–8). The worst
  pixels are the **empty** ones: 8.8 dB on unseen scenes without the sky sphere (and dropping
  during training), **20.9 dB with it** (1016).
- Per-image PSNR reproduces W&B within ±0.03 dB (both runs, seen and unseen).

**Points that share a voxel** (two unseen scenes, step 60k, fixed eval subsets; voxel 0.005 as
LitePT's grid): 4.9–5.2 % of the points share a voxel in the bounded scene (07d9f972, max 5
per voxel), 27–28 % in the unbounded one (ef59aac4, max 17). Within-voxel spread relative to
the median random-pair distance (0 = identical):

| | 018 bounded / unbounded | 1016 bounded / unbounded |
|---|---|---|
| x0 (input) | 0.34 / 0.33 | 0.28 / 0.32 |
| stem output | 0.42 / 0.63 | 0.37 / 0.51 |
| LitePT output | 0.24 / 0.41 | 0.19 / 0.29 |
| sh0 (colour) | 0.18 / 0.46 | 0.19 / 0.36 |
| identical voxels | 0 % | 0 % |

- Points in the same voxel do **not** get the same embedding: the stem (SubMConv3d) keeps each
  point's own features at the kernel centre; LitePT's output is closer inside a voxel (the
  pooled context is shared) but never identical, through the decoder's finest skip (E1
  features per point). Even 018 (no input → head skip) predicts different Gaussians for them,
  so the skip's gain (019c) is not a fix for collapsed voxels.
- Two forwards on identical input differ at **every** point (median |Δ LitePT output|
  0.17–0.38), single-voxel points included: the non-determinism is not from duplicate points.
  Likely cause (not verified): `GridPooling(shuffle_orders=True)` reshuffles the serialization
  orders on every forward, eval included, which changes the attention windows. Its effect on
  eval PSNR is small (±0.03 dB above).

---

## 2026-11-11 · 030 — sky points with sh0 only (120 scenes, 60k steps)

**Why.** The sky sphere's points are a far background; a view-dependent colour on them is
not wanted. 030 lets the sky carry only its view-independent colour.

**Change** vs 028: `head.sky_sh0_only=true`. The sky rows' `shN` (flag = last input channel)
is set to zero after the head, in `_forward_backward` and `eval_scene`
(`Trainer._sky_sh0_only`), so it is neither rendered nor given a gradient; their `sh0`,
opacity, scale and rotation train as before, and scene points are unchanged. Everything
else as 028. Submitted with `jobs/ffgsplat_030_submit.sh` (job 1582, from scratch).

**Results** (job 1582, 2026-11-12 08:38 → 11-14 11:38, wandb `6bt8g9hj`), step 59999, PSNR / SSIM / LPIPS,
with 028's final (job 1573, resumed from `step_009999.pt` with an explicit `RESUME`, wandb `nlmg3ej9`):

| | eval_seen (10) | eval_unseen (13) | unseen bounded / unbounded PSNR |
|---|---|---|---|
| 1016 (022 full) | 20.59 / 0.691 / 0.372 | 19.03 / 0.641 / 0.412 | 19.20 / 18.84 |
| 027 | 20.28 / 0.677 / 0.388 | 18.80 / 0.632 / 0.425 | 18.96 / 18.61 |
| 028 | 20.34 / 0.677 / 0.389 | 18.46 / 0.626 / 0.432 | 18.53 / 18.39 |
| 030 | 19.96 / 0.673 / 0.394 | 18.31 / 0.622 / 0.434 | 18.47 / 18.13 |

- 028 vs 027 (v2_trim + sky sigma vs old input): seen +0.06, **unseen −0.34**: the v2 input helps
  unseen; it is not the cause of 027's gap. 028 vs 1016 (width + bf16, never separated): −0.25 / −0.57.
- 030 vs 028: −0.38 seen, −0.15 unseen, mostly unbounded (−0.26 vs −0.06 bounded; 26fd2335 17.77 →
  16.68): the sky needs some view dependence (it sits at a finite radius, so shN likely fakes parallax).
- All six 120-scene runs are in their final unseen order by 20k (1016 > 027 > 028 > 030 > 019c > 018):
  20k screens rank like 60k runs; unseen moves ±0.15 between evals.

---

## 2026-11-17 · 031 — clean points, voxel 0.01, offsets 3 vox, cluster views x 32 (120 scenes, 200k steps)

**Clean points (DA3 depth check).** DA3MONO-LARGE depth for every DL3DV image (`scripts/da3_mono_depth_dl3dv.py`,
jobs 1685–1701, `<scene>/gaussian_splat/da3mono/*.tif`, 1008 x 574 float32, 109 GB), per-image affine fit
z = a d + b to the COLMAP sparse points, then every v2_trim EDGS point is compared with the aligned DA3
depth at its reference pixel (`scripts/da3_point_check.py`, no EDGS rerun; best of the 3 x 3 pixels,
DA3 blurs edges). Strict filter (`experiments/edgs_da3_check_t08-16/<scene>/point_check.npz`, `keep`):
|z / DA3 − 1| ≤ 0.08 inside r 0.5 of the sky sphere, ramping to 0.16 at r 0.75, points behind their
reference camera dropped. Median 60 % kept (5.6–91 %); 12 scenes end below 1.25M points (8fdc5130 0.24M,
56452d9c 0.41M) and use all they have. The error grows outward (07d9f972: 3–5 % median inside 0.5 R,
10–12 % at 0.5–1 R, 28 % outside), and far EDGS points are deeper than DA3 (+14 % median). Scenes where
DA3 aligns badly (fit error > 10 %: 18 of 133) are reflective / tiny-baseline scenes whose points are
genuinely bad (viewer + `edgs_da3_check_t08-16_k3`, an adaptive per-image tol, rescues mostly haze and
ray-shaped fans) → strict kept. Viewer: `$WORK/viewers/da3_clean` (sliders for tol / ramp / max r).
Before the filter: 0.1–1 % of "valid" points lie behind their own reference camera; points fan out
along camera rays in every scene.

**Voxel size** (`scripts/voxel_stats.py`, `experiments/voxel_stats/*.json`, 133 scenes, clean points,
one training forward of 1M / 1.25M in the training frame): at LitePT's 0.005 a forward has 1.15
points / voxel, 77 % of points alone, 35 % of voxels with no occupied 3 x 3 x 3 neighbour, and the
first pools shrink the cloud only x1.41 / x1.78 (x3.6 only at 0.08): the first stages act per point.
Density varies ~5x across scenes despite COLMAP-r95 normalization (8-NN spacing 0.0047–0.024, p10–p90);
the voxel giving 2 points / voxel equals the scene's 8-NN spacing within ±5 % (a density-normalized
grid would equalize occupancy — not done yet). Cleaning removes the floaters that stay isolated at
every scale (raw: ~12 % isolated voxels even at 0.3; clean: ~0). Chosen: **0.01** (≈ median 8-NN
spacing 0.0116, ~2 points / voxel, 20 % isolated).

**Change** vs 1016, all in the living config `jobs/ffgsplat_031_submit.sh` (CHANGES block; new changes
go there): (1) v2_trim extraction, (2) `input.sigma_from=sky`, (3) `input.point_mask_dir` = the strict
DA3 masks (new loader option, `data/edgs_points.py`: scene rows and the mu / sigma points), (4)
`trainer.point_grid_size=0.01`, (5) offsets 3 voxels = `head.max_offset=0.03` (4x 1016's 0.0075;
watch `offset_sat_frac`, cap 4 vox), (6) `data.train_view_sampling=cluster` (new: training cameras
k-means'd by centre + look point into 32 clusters, one random view from each per forward,
`core/trainer.py view_clusters`) with `data.train_batch_size=32`, (7) 4 x full H200, grad accum 1 →
128 views per update (1016: 64), fp32, LR 4e-4, **200k steps**, eval every 4000, save every 5000.

Memory test (jobs 1742–1745, 1 H200, 4 scenes, full points, 20 steps x 2 forwards): 16 views fp32
31 GB (39 reserved) 1.56 s/step; 16 bf16 23 GB 1.01 s; **32 fp32 32 GB (39) 1.78 s**; 32 bf16 29 GB
1.37 s. 1016 used ~100 GB / GPU: the 0.01 grid makes the deeper stages much smaller. Culling keeps
~100 % with cluster views (kNN: 56–88 %). bf16 still untested on its own (028 confounds it).

Job 1746 (4 scenes x 32 views per update, LR 4e-4, warmup 5 %) was cancelled after 8 min: too few
scenes per update and a 10k-step warmup. Final settings (CHANGES 7b–9): **grad accum 2 → 8 scenes x 32
views = 256 views per update** (each micro-batch is one scene; 1016: 8 scenes x 8 views), **LR 5.5e-4**
(sqrt scaling on views per scene, rounded down: views of one scene are correlated), **opacity reg 0.01 →
0.001**, **warmup 2k steps** (`optimizer.warmup_pct=0.01`; OneCycle 0.1 x LR → LR, cosine to 0.01 x LR).
Loss check before relaunch: per-view loss / num_views, micro-batches x 1 / accum, all-reduce / world
size → the update's gradient is the mean over all its views; the opacity reg is applied once per
forward; grad clip 1.0 practically never hits (grad norm 0.1–0.3); Muon and AdamW share the LR.
**Job 1747** (submitted 2026-11-17; RAM 1000G — the node caps one job at 1 TiB, `MaxMemPerNode`).
Many changes at once vs 1016: a gain can't be attributed; ablations (grid, offsets, views) after.

**Status (2026-11-19).** 1747 was cancelled at its step_014999 checkpoint (verified, backup in
`experiments/ckpt_backup/031_1747/`) and resumed as **job 1765** (same wandb run `btbdet71`) with 64 CPUs
(12 loader workers / rank) and 800G: same 2.1 s/step, RAM ~400 GiB (1747: ~600). Inference on the 10k /
30k / 50k / 70k checkpoints, 23 eval scenes (`viewers/infer_031`, `prep_infer.py`, jobs 1786 / 1787):

| step | eval_seen PSNR | eval_unseen PSNR | scene offset mean / p95 (vox) | sky offset mean (vox) | sky at ±3 vox | median max scale | mean opacity |
|---|---|---|---|---|---|---|---|
| 10k | 21.11 | 19.15 | 0.45 / 1.14 | 1.58 | 0.0 % | 0.0100 | 0.10 |
| 30k | 21.71 | 18.98 | 0.51 / 1.32 | 2.14 | 3.1 % | 0.0108 | 0.09 |
| 50k | 21.95 | 18.94 | 0.53 / 1.35 | 2.32 | 6.5 % | 0.0111 | 0.10 |
| 70k | 22.19 | 18.79 | 0.56 / 1.48 | 2.54 | 10.4 % | 0.0110 | 0.10 |

(offsets / opacity: unseen; scale: mean of unseen and seen medians.) Seen keeps improving, unseen drifts
down slowly. The rising `offset_abs_mean` is mostly the **sky** offsets running into the tanh cap
(scene points ~0.1 % saturated). **Scales stay at their constant init** (median 0.011 vs
`init_scale` 0.01) although the point spacing spans ~18x across scenes, and the mean opacity stays at
its init 0.1 with ~45 % of Gaussians below 0.05. Per-parameter LRs: vanilla GS gives every Gaussian
attribute its own Adam LR (means 1.6e-4 x scene_scale decayed 100x, scales 5e-3, quats 1e-3, opacities
5e-2, sh0 2.5e-3, shN 2.5e-3/20); here every attribute comes from output layers sharing one LR
(AdamW 5.5e-4 on the GS head and the offset head) → 032.

## 2026-11-19 · 032 — per-point kNN reference scale + spacing input + init opacity 0.25 (10-scene screens)

**Question**: does starting every Gaussian at its point spacing (instead of a constant 0.01) fix the
scales that 031 never learns, and does it help unseen PSNR?

**Change** (all new options, off by default; 031 / 1765 unchanged):
- **10. `head.scale_ref=knn`**: log-scale = residual on the point's reference scale,
  `log s = log max_scale + logsigmoid(gain·raw + logit(s_ref / max_scale))`, scale bias init 0, so at
  zero head output s = s_ref exactly. s_ref = RMS distance to the 3 nearest neighbours in the scene's
  full clean cloud (sky among sky; as `simple_trainer.py`'s init), precomputed per scene by
  `scripts/032_knn_scale_ref.py` (`experiments/knn_scale_ref_032/<scene>/knn.npz`, the trainer's own
  `_load_points`, checked by count + checksum on load), x (N_scene / N_forward)^(1/3) for the random
  1M / 1.25M subset (spacing ~ density^(-1/3); needs `frustum_cull` none / subset), x the augmentation
  scale; capped at max_scale / 2. Carried as an extra fp16 column of `scene.feat` (after the sky flag)
  through sampling / culling / loader workers and split off before the model
  (`Trainer._split_scale_ref`). `head.scale_gain` (raw scale x gain ≈ gain x LR on the scales) exists,
  kept at 1.
- **10b. `input.scale_ref_feature=true`**: the same value as a network input, log(s_ref / grid) (~ -2..2),
  one more channel before the sky flag, through the feature MLP: the network sees the local density.
- **11. `head.init_opacity` 0.1 → 0.25** (sigmoid slope 2.1x larger; the scale gradient ~ opacity).
  Opacity has no cap besides the sigmoid (and gsplat's 0.99 alpha clamp); only `opacity_reg` pushes it
  down. Open whether 031's ~0.1 mean is an equilibrium of redundant overlapping points (many
  Gaussians per ray, `1 - (1 - a)^N`) or an init effect: if C's mean falls back to ~0.1 it is the former.
- Full 4-GPU config: `jobs/ffgsplat_032_submit.sh` (031 + 10, 10b, 11; waits for 1765's GPUs).

kNN spacing (job 1788, 23 scenes): e.g. 032dee9f median 3-NN RMS 0.0048 in the full cloud → 0.0060 in
a 1.25M forward (p95 0.030), sky 0.054 — vs 031's constant 0.01 for every Gaussian.

**Setup** (`jobs/ffgsplat_032_small_submit.sh`, one 3g.71gb slice each): train on the split's 10
eval_seen scenes, eval on them + the 13 unseen, 031's recipe otherwise (clean points, grid 0.01, offsets
3 vox, 32 cluster views, opacity reg 0.001, warmup 1 %), grad accum 2 → 64 views / update, LR 4e-4,
20k steps, eval every 2000.

| run | change | job | wandb |
|---|---|---|---|
| A | baseline = 031 recipe | 1789 | `59lcg6x7` |
| B | + 10 + 10b (init opacity 0.1) | 1791 | `vcpll4pr` |
| C | + 10 + 10b + 11 | 1790 (after 1788) | `jwwsnjhr` |

**Results** (all three finished 2026-11-19, ~19 h each; eval means over 10 seen / 13 unseen scenes):

| run | seen PSNR 2k → 20k | seen LPIPS 20k | unseen PSNR 2k → 20k | unseen LPIPS 20k | unseen bounded / unbounded 20k |
|---|---|---|---|---|---|
| A | 20.94 → 23.26 | 0.292 | **18.22** → 17.55 | **0.443** | 17.44 / 17.68 |
| B | 20.99 → 23.33 | 0.290 | 18.17 → 17.41 | 0.448 | 17.37 / 17.46 |
| C | 20.99 → 23.33 | 0.290 | 18.11 → 17.46 | 0.446 | 17.45 / 17.48 |

Training stats (means over step windows): opacity A 0.108 → 0.141 (1–2k) → 0.119 (19–20k); C 0.194 (first
200 steps) → 0.150 → 0.121; B 0.094 → 0.149 → 0.125. Mean scale: A 0.011 → 0.023, B 0.015 → 0.023,
C 0.013 → 0.022. Step time 3.3 s, ~36 GB reserved for all three.

- **kNN scale reference + spacing input (B vs A): small but real, and opposite on seen / unseen**
  (re-checked 2026-11-22 per scene, paired over all 10 evals). Seen: +0.08 dB at 20k, better on **10 / 10**
  scenes, positive at 9 of 10 evals. Unseen: −0.14 dB, negative at **all 10 evals** (−0.05 … −0.21),
  carried by a few scenes that lose in B *and* C (so not noise): ef59aac4 −0.71 / −0.86, 3bb894d1
  −0.63 / −0.39, 26fd2335 −0.52 / −0.51 (all unbounded), d3af8212 −0.29 / −0.76; others gain up to
  +0.37. Code path re-read (split of the column, augmentation scale, eval path, model residual): active
  and as intended; at step 0 C's mean scale is 0.019 vs A's 0.011. A reaches the same *mean* scale on its
  own (0.011 → 0.023); whether its *per-point* scales follow the spacing is not measured (needs inference).
  Noise floor: A vs B mean seen PSNR swings ±0.1 dB between neighbouring evals; no repeated seed run.
- **Init opacity 0.25 (C vs B): no effect.** The mean opacity falls back to ~0.12 within 2k steps in
  all runs → **~0.12 is an equilibrium**, not an init effect (most likely many overlapping Gaussians per
  ray; the per-ray overlap is not measured). Seen identical, unseen +0.05 dB.
- **All three overfit from the first eval.** Unseen PSNR is best at 2k steps and falls ~0.7 dB to 20k
  while seen rises ~2.3 dB; the same pattern as 031 (below). With 10 training scenes this is expected,
  but the change under test does not alter it.
- Suggested (not decided): do not add 10 / 10b / 11 to the living config; the full 032 config stays unlaunched.

**031 final (job 1765, 200k steps, finished 2026-11-22).** eval_seen PSNR 21.23 (16k) → 21.80 (40k) →
22.38 (100k) → 22.74 (200k), LPIPS 0.333 → 0.297; eval_unseen **19.08 at 16k, the best of the run**, →
18.92 (40k) → 18.60 (100k) → 18.33 (200k), LPIPS 0.394 → 0.401. (The 10k inference gave 19.15.) Unseen
falls monotonically after the first ~15k steps: the model memorizes its 120 training scenes instead
of learning transferable reconstruction.

---

## 2026-11-24 · 034 — live image features: DINOv3 ConvNeXt-T on each point's reference view (10-scene screen)

**Change vs 033s fz1000** (Utonia-tiny, PCA normals, camera_ground up; job 1904): the
image stream no longer reads the stored 104-d EDGS RoMa/DINO blocks (`input.features=[rgb]`,
nothing loaded from `features.npz`'s `feat`). Instead (`input.image_source=convnext`):

- Each point keeps its EDGS reference view and pixel (`ref_cam` → parser index, `ref_uv`),
  carried as 3 extra fp16 columns of `feat` and split off before the model.
- Per micro-batch: the distinct reference views of the forward's points (~165–185 of the
  scene's views) minus the step's 32 target views are read from the scene's JPEG package
  (`$WORK/datasets/dl3dv_mm`, q95, `jobs/dl3dv_convert/convert_scene.py`), decoded on the
  GPU (nvjpeg) and encoded by DINOv3 ConvNeXt-T stem + stages 1–2 (pretrained distilled,
  1.24M params; RF 76 / 224 px). Per point, bilinear at `ref_uv`: [RGB | LN(stride 4, 96) |
  LN(stride 8, 192)] = 291 ch + a 'no view' flag (points whose reference view is a target:
  zeros, no target-pixel leak). Chunks of 32 views, each one gradient checkpoint.
- ConvNeXt on AdamW at LR × 0.1, frozen for the first 1000 steps. Image MLP 1 + 292 → 128 → 128.
- Code: `models/image_encoder.py`; hooks in `core/trainer.py` (`_image_features`,
  `_split_ref`, optimizer group, freeze), `core/trainer_dl3dv.py` (ref columns),
  `data/edgs_points.py` (config, ref outputs). Submit: `jobs/ffgsplat_034_small_submit.sh`.

**Cost (smoke tests 2072 / 2073, 3g.71gb):** frozen ~4.8 s/step, trainable ~9–10 s/step
(033s: ~2–3 s), ~19 GB reserved. The run (job 2074) is on a full H200 (frozen ~3–5 s/step).

**Run:** job 2074, `034s_cnxt_s12_lr0.1fz1000_uto_tiny_u1_upcg_dl3dv10seen_acc2x1_lr4e-4_20000`.
Results: pending (compare with 033s fz1000 eval_seen / eval_unseen, best and final).

Runs on 2 full H200s, 1 scene per GPU (= 033s's 2 scenes per update): job 2075 (widths as above,
`..._acc1x2_...`) and job 2077, **balanced wide** (`BAL=1`, `..._bal384`): image MLP 293 → 512 →
512 → 384 (`input.image_stream_out`, new), geometry Utonia hypercolumn 256 + skip 128 = 384, head
MLP 768 → 512, so both streams enter the head at the same width (~41 GB reserved per GPU).


**034s results (2075 narrow / 2077 bal384 vs 033s fz1000, 20k steps, 10 seen / 13 unseen):** seen PSNR
23.58 / **24.33** vs 22.88 (LPIPS 0.283 / 0.258 vs 0.295); unseen 17.65 / 17.65 vs **17.96** (LPIPS 0.428 /
0.424 vs 0.405), 3 of 13 unseen scenes better than 033s; at 2k the three tie on unseen (18.34 / 18.20 /
18.33). Live ConvNeXt fits the training scenes better and overfits faster; the balanced wider head adds
only seen PSNR. Stream ablation 20k (unseen): no image 14.3 / 14.1, no point 12.3 / 11.7 (033s: 10.7 /
11.5): both streams used. Step time 2.7 / 2.9 s vs 3.1.

**034f (job 2083, 2026-11-25):** 2077's bal384 model from scratch on the 120 train scenes with 031's
setup: 4 x full H200 x accum 2 (8 scenes / update), LR 5.5e-4 (encoders x 0.1, frozen 1000 steps),
60k steps (= 2077's ~4k samples per scene), eval every 4000, ablation every 20k, image chunk 32.
`jobs/ffgsplat_034_full_submit.sh`, 64 CPUs / 256G (smoke 2082: 115 GiB peak RSS, 9 GiB points per rank,
41 GB GPU reserved, 2.9 s/step frozen, startup ~4 min). Reference: 031 best unseen 19.08 (16k).

Predictions (written 2026-11-25, before any eval; checked by `jobs/tools/034f_compare.py`):
| metric | 031 same step | predicted |
|---|---|---|
| unseen PSNR best | 19.08 (16k) | 18.9 – 19.5, peak later (20k–40k) |
| unseen PSNR 60k | 18.79 | 18.8 – 19.3 |
| unseen LPIPS 60k | 0.393 | 0.38 – 0.40 |
| seen PSNR 60k | 22.01 | 22.5 – 23.5 |
| seen LPIPS 60k | 0.312 | 0.27 – 0.30 |
- seen clearly above 031 (~+1 dB, capacity); unseen about even with 031, ~50 % chance to beat 19.08;
- unseen declines after its peak more slowly than 031's;
- stream ablation: zeroing the image stream costs less on unseen than on seen;
- step time unfrozen ~5.8 s (> 7 s = over 5 days); fail signal: unseen < 18.7 at 16k.
Results: pending.

---

## 2026-11-26 · DL3DV-1K: image packages + EDGS points for 979 scenes (data prep, no training)

**Set:** DL3DV-1K (960P batch 1K, benchmark scenes excluded), 981 scenes → **979**:
7103edc1 excluded (480 × 270), 48aaed5a dropped (COLMAP frames 385–394 have camera
centres ~1e16; only such scene, scan in `datasets/dl3dv_1k_mm/pose_outliers.json`).
Split `data/splits/dl3dv_1k.json`: all 979 in `train`, no eval scenes, environment /
category "unknown" (no labels in the 1K metadata).

**How it differs from the 133 benchmark scenes that 034f (2083) trains on:**

| | 133 benchmark (2083) | 1K |
|---|---|---|
| source images | `datasets/dl3dv/<h>/gaussian_splat/images_4`, PNG, already undistorted by DL3DV | `datasets/dl3dv_1k/<h>/gaussian_splat/images_4`, PNG 960 × 540, **still distorted** (OPENCV) |
| cameras | PINHOLE, principal point as given (e.g. cy 270.13) | undistorted by us, principal point forced to the centre (`centered_undistort_K`, alpha 0, no crop, focal +~0.9 %) |
| JPEG package | `datasets/dl3dv_mm` (8.3 G), q95, no remap | `datasets/dl3dv_1k_mm` (54 G), q95, **undistorted** frames |
| EDGS | `edgs_feat_dl3dv_sky_cplx_v2_trim`: v2_trim + RoMa/DINO features (`--feat_native --pca_basis`) | `edgs_1k_slim`: **same v2_trim settings** but `--no_features --slim_ply` (x, y, z, f_dc, opacity only) |
| depth / complexity | DA3MONO-LARGE, delentropy k32 s4 (kept on disk) | same, computed on a temporary undistorted copy, then deleted |
| DA3 point check | t08-16 | t08-16, `--slim` (`keep` only, no `clean.ply`) |
| normals | `normals_033_up` (033_normals, PCA, camera_ground) | `normals_1k_up`, same script / settings |

- The 1K points can't be used with the stored-feature input (`input.features` with RoMa/DINO
  blocks), only with `input.features=[rgb]` + `input.image_source=convnext` (as in 034).
- `trainer_dl3dv.py`: the feature basis is only needed when feature blocks are on, so slim
  1K scenes can be mixed with the 133.

**Pipeline** (`$WORK/jobs/dl3dv_convert/`, `$WORK/jobs/dl3dv1k_points/`):

1. `convert_1k.slurm` → `convert_scene.py` (package) + `018_colmap_to_json.py` + `check_pkg.py --cpu`.
2. `check_1k_gpu.slurm` → `check_pkg.py --gpu` (trainer's `_image_pkg` + nvjpeg on every frame).
3. `process_scenes.slurm` → `process_scene.sh`: export undistorted copy → DA3 → delentropy →
   EDGS slim → DA3 check. 12 jobs on MIG slices (2205–2216), plus retry 2218.
4. `pilot_verify.slurm` (2217): normals for every scene, then the trainer's loader on every
   scene, then `report.py`.

**Fixes found along the way:**

- **Principal point:** the first pilot had a reprojection error of 1.9–2.4 px (benchmark ~0.8 px)
  because the undistorted principal point was ~2 px off-centre, and EDGS assumes it centred.
  - Fixed with `centered_undistort_K` in both `data/datasets/colmap.py` and the converter.
  - The Parser no longer crops after undistortion (`ParserConfig.undistort_crop=False`, the
    default). This has no effect on the PINHOLE benchmark scenes.
- **`colmap.json`** was missing, so the loader failed; it is now written in the conversion step.
- **EDGS `corr_init.py`:** k-means returned 179 camera clusters instead of 180 on scenes with
  near-duplicate poses (02edaedb, 02881907). The loop now runs over the clusters actually
  returned, which gives identical output elsewhere.
- **Package checks:**
  - The GPU check now judges by mean difference (> 3 levels) instead of max-pixel difference;
    nvjpeg and libjpeg differ by up to 74 levels on single pixels, ~0.33 on average.
  - 4 fine-texture scenes (e8b9171c, 67a3df27, c098e7ee, 10e39f37) reach only 34.9–37.9 dB
    against the PNGs at q95 (< 38). Accepted.
  - The converter hung once (e3c1102f); that scene was rebuilt.

**Result (report of job 2217, 2026-11-26 12:26):**

- **Loader:** 979 / 979 scenes OK.
- **Packages:** 975 pass every check; the other 4 are the low-PSNR scenes above, accepted.
- **Reprojection error at load:** median 0.57 px, p95 1.08, max 1.9 (f5d7c37d); 75 scenes are
  above 1 px. The benchmark is ~0.8 px.
- **Points kept by the DA3 check:** median 56 %, p5 26 %, p95 79 % (133: 59.6 / 26.8 / 82.0).
  - 56 scenes are below the benchmark's p5.
  - Lowest: fbb7b6b3 7 %, 7919a94a 10 %, 53df39a4 11 %, eb4dd961 12 %.
- **DA3 alignment error:** median 0.035, p95 0.148.
  - Worst: fbb7b6b3 0.74, 7919a94a 0.52, c84c7dd4 0.46, b45c04e8 0.34, ba8cdeaf 0.32.
  - These are candidates for an exclusion list.
- **Points per forward:** median 2.47 M (0.36–4.34 M).
- **Time per scene:** ~424 s, of which EDGS 355 s; ~9.5 h for the whole set on 12 slices.
- **Disk:** points 188 G + DA3 check 4.3 G + normals 14 G + packages 54 G. The source PNGs
  (`datasets/dl3dv_1k`) are 309 G.

**Open before training on 1K:**

- **Done 2026-11-26: `data.image_source=pkg`** (default `png`). Training targets and eval
  ground truth both come from the q95 package (`input.image_pkg_dir`), decoded with nvjpeg
  on the GPU; the loader workers read no image (`DatasetConfig.load_images=False`,
  `Trainer._batch_pixels`). Check `jobs/tools/check_image_source.py` (job 2222, one 133 and one
  1K scene, 32 train + 32 val views): K, c2w and size identical to the PNG path; package vs
  PNG 42.3–43.5 dB (133) / 44.0–44.9 dB (1K), mean |diff| 1.0–1.2 levels; 32 views in ~30 ms
  on the GPU vs ~0.55 s in a PNG worker. Found on the way: `Parser.imsize_dict` can be 1 px
  short (959 × 539 on 032dee9f, int() of a float ratio), so the package path uses
  `Parser.image_hw` (the files' size). Evals with `pkg` are against the JPEGs, so not directly
  comparable to the PNG numbers of 2083 and earlier.
- Previously (before `image_source=pkg`), training targets came from PNG, for the 133 too, 2083 included:
  - `Dataset.__getitem__` in `colmap.py` reads with `imageio` in the loader workers.
  - The JPEG packages feed only the ConvNeXt reference views (`Trainer._image_features`).
  - For 1K this is worse: each target costs a PNG read (~12 ms) plus a `cv2.remap`
    undistortion (~5 ms) on the CPU.
  - Reading targets from the already-undistorted packages (nvjpeg on the GPU) would remove
    both, and the 309 G of PNGs would then only be needed for re-processing.
  - Cost: targets become q95 JPEGs (~41–45 dB against the PNGs; 35–38 dB on the 4
    fine-texture scenes). Eval should stay on PNG for comparability.
- **Environment labels:** the 1K scenes have none, so every scene gets the unbounded 1.25 M
  points-per-forward budget.
- **One dataset root:** `DL3DVConfig` reads a single root, so training on 1K with eval on the
  133 needs a change.

---

## 2026-11-27 · 034f overfitting analysis (no training) + 036 balanced config (implemented, not launched)

**Question**: 034f's unseen PSNR peaks at 12k and falls while seen keeps rising: where does it
overfit, and what limits the unseen scenes?

**Analysis** (`scripts/analysis/overfit_034f.py`, jobs 2255-2257 on MIG slices, results
`experiments/overfit_034f/`; 10 seen + 13 unseen scenes, checkpoints 5k..40k, EARLY = 10k, BASE = 40k;
means below over 22 scenes, ff592398's TTO finished after the table):
- **Trajectory**: unseen 19.38 (5k) → 19.17 (40k), best at the first checkpoint; seen 21.58 → 23.11.
  All 13 unseen scenes fall from their peak (−0.1 … −1.0 dB).
- **Ceiling (test-time optimisation of the Gaussians from BASE's prediction on the scene's train
  views, 0.8 L1 + 0.2 SSIM, no densification)**: unseen 19.17 → 23.94 (300 steps) → 25.46 (3000);
  seen 23.11 → 24.39 → 24.99. The unseen scenes' own points support ~25.5 dB: the network, not
  the point set, is the bottleneck (seen is within ~1.9 dB of its ceiling).
- **Error split at BASE**: holes (alpha < 0.5) 0.3 % of the unseen squared error; sky 15 % of the
  error on 9 % of the pixels; the rest is scene content.
- **Rollback / transplant of single module groups between EARLY and BASE**: every rollback lowers
  unseen (best: offset_head −0.03); head_mlp / utonia_decoder / image_mlp break the model (−3 … −5 dB).
  The modules are co-adapted: memorisation is not located in one of them. Pretrained ConvNeXt or
  Utonia encoder put back: −4.5 / −4.7 dB unseen.
- **Drift EARLY→BASE (‖Δ‖/‖w‖)**: head_mlp 0.55, image_mlp 0.52, head 0.35, utonia_decoder 0.34,
  utonia_encoder 0.23, convnext 0.06.
- **Gaussians**: 52 % (seen) / 58 % (unseen) of the scene Gaussians have opacity < 0.05; scale p95
  grows 0.062 → 0.080 (seen). Training log: scale_num_big 84k → 104k per forward, scale_max at the
  0.4 cap, offset_sat_frac 0.06 % → 0.6 %, grad_norm ~0.4 (the global clip at 1.0 is rarely active),
  weight decay 1e-9.
- Stream ablation (trainer, unseen): no image 13.4 (20k) → 11.6 (40k); no point 9.2 → 9.2.

**036 balanced config** (all new options, off by default; `jobs/ffgsplat_036_bal_submit.sh` = the living
config of this line, base 034f + a CHANGES block; from scratch on the 120 scenes):

| setting | 034f | 036 |
|---|---|---|
| output head | one Linear, 56 outputs | `head.split`: one Linear per type, own optimizer group |
| LR × (scales / quats / opacities / sh0 / shN / offsets) | 1 / 1 / 1 / 1 / 1 / 1 | 2 / 0.5 / 3 / 1 / 0.25 / 2 (`optimizer.head_lr_mult`) |
| shN gradient into the shared features | unlimited | ≤ sh0's (`head.shn_trunk_cap`) |
| grad clip 1.0 | global | per optimizer group (`optimizer.grad_clip_per_group`) |
| offset bound | 3 voxels | max(3 voxels, 8 % of the distance to the reference camera); sky 3 voxels (`head.offset_bound_frac`) |
| init opacity | 0.1 | 0.25 |
| scale | constant init 0.01 | `head.scale_ref=knn` + `input.scale_ref_feature` (032's) |
| weight decay, head_mlp / image_mlp weights | 1e-9 | 0.005 (`optimizer.fusion_weight_decay`) |
| sky box | sky sphere points + sky flag | none (`input.sky=false`) |

Before the first run: `jobs/prep_036_nosky.slurm` (CPU) remakes the PCA normals and the kNN scales for
the points without the sky rows, in 034's up-aligned frame (`experiments/normals_036_nosky`,
`experiments/knn_scale_ref_036_nosky`); the loader's count / checksum check rejects 033's and 032's files.

New logs: `train/gradnorm/<group>`, `train/trunk_grad/<output group>` (gradient norm into the shared
features), `train/shn_trunk_scale`, `train/shn_weight_norm`, `train/offset_bound_mean`,
`train/offset_bound_used`. With Utonia, `input.scale_ref_feature` now reaches the model (image stream,
before the sky flag); before it was dropped by `_utonia_input`.

Caveats: 032 found kNN scale ref −0.14 dB on unseen and init opacity 0.25 without effect (10-scene
screens, LitePT); kept here by decision. Without the sky box eval renders over black, so sky pixels
count as error: PSNR on the unbounded scenes is not comparable with 034f's (bounded scenes are).
Nine changes at once: a result cannot be attributed to
one of them (the per-group logs show which group's behaviour changed). Code untested (no job run
yet). Viewer / analysis scripts that call the model directly do not pass `offset_bound` yet.

10-scene screen first (decided 2026-11-28): `SMALL=1 bash jobs/ffgsplat_036_bal_submit.sh` = job 2077's
recipe (034s bal384: train on the 10 eval_seen, 20k steps, eval every 2000, 2 full H200 x 1 scene, LR 4e-4;
`SLICE=1` for one 3g.71gb slice x accum 2), prep with `SMALL=1 sbatch jobs/prep_036_nosky.slurm` (23 scenes).
Baseline 2077, bounded scenes only (sky): unseen 17.97 (2k) → 17.54 (10k) → 17.27 (20k); seen 21.97 → 24.25
→ 24.81. `DRY=1` prints the run name and settings without submitting.

1K setup: `FULL1K=1 bash jobs/ffgsplat_036_bal_submit.sh` = 034k's data (1099 train scenes: 120 benchmark
+ 979 DL3DV-1K; merged roots, `data/splits/dl3dv_1k133.json`, scene cache built at the first start for
this config's key) with 034f's update (4 x H200 x accum 2, LR 5.5e-4, 60k), run name `036k_…_dl3dv1k133`;
prep with `FULL1K=1 sbatch --time=24:00:00 jobs/prep_036_nosky.slurm` (1112 scenes; existing files skipped).

Decision point: eval_unseen at 20k vs 034f's 19.35 / 19.42 / 19.43 / 19.40 / 19.32 (4k … 20k); because
of the sky, compare the bounded-scene means (034f prints "bounded PSNR" per eval).
Results: pending (not launched).

---

## 2026-11-28 · 036s — first 10-scene run (job 2272) + change 10 (Utonia grid 0.04) + change 11 (perceptual loss, off)

**Change 10, Utonia token grid 0.01 → 0.04** (`backbone.grid_size`, `UTONIA_GRID` in
`jobs/ffgsplat_036_bal_submit.sh`). Coordinates keep their scale; only Utonia's voxelisation changes
(stages 0.04 … 0.64). Medians over 133 scenes: 142k voxels at stage 1 instead of 601k (~7 points per
voxel), stage 4 sees 3.4 attention patches instead of 52, stage 5 is under one patch (global attention).
`trainer.point_grid_size` stays 0.01.

**Prep:** normals + kNN scales without sky rows for all 1112 scenes (`jobs/prep_036_nosky.slurm`,
`experiments/normals_036_nosky`, `experiments/knn_scale_ref_036_nosky`).

**Smoke test (job 2271, 10 steps, one 3g.71gb slice):** passed. 36 GB reserved, 4.5 s/step with frozen
encoders, 63k–144k Utonia voxels, offset bound mean 0.10–0.15, opacity 0.25 → 0.12 within 10 steps,
offset-head gradient norm 0.97 at step 10 (clip is 1.0). One earlier attempt (2270) failed with a
normals/points checksum mismatch on scene 1de58be5 that did not reproduce; the error now prints both
checksums.

**Run (job 2272):** `SMALL=1 SLICE=1`: 10 eval_seen scenes, one 3g.71gb slice, accum 2, LR 4e-4, 20k
steps, eval every 2000, changes 1–10 on. Baseline = job 2077 (034s bal384, same scenes and steps, with
sky): unseen 18.20 (2k) → 17.65 (20k), seen 24.33 at 20k.

**Sky caveat (corrects the 2026-11-27 entry):** bounded scenes are NOT comparable with sky runs either.
The sky sphere covered 5–7 % of the pixels in bounded scenes (windows, far background), 10–14 % in
unbounded ones. If those pixels render empty (8.8 dB, as in the 029 analysis), the estimated PSNR cost
is −2.0 / −2.4 dB unseen (bounded / unbounded) and −3.8 / −6.0 dB seen. So 2272's raw PSNR is expected
around 16.0–16.3 unseen and 17.6–18.5 seen even if the scheme changes nothing. To judge the scheme:
curve shape (does unseen still fall after the first eval), the new monitors, and a PSNR over non-sky
pixels with the same mask for both runs (not implemented yet).

Results: pending (job 2272 running).

**Change 11, VGG-19 perceptual loss (implemented, OFF, untested).** ReSplat (cvg/resplat) trains with
L1 (weight 1.0; its config calls it `mse`) + 0.5 × a VGG-19 perceptual loss (L1 on the image and on
five VGG-19 feature layers, MatConvNet weights, average pooling; not LPIPS), no SSIM and no Gaussian
regularisers; its depth-smoothness term (0.01) is only used in its init stage. Ported as
`models/perceptual_loss.py`; `trainer.perceptual_lambda` (default 0 = off, network not built),
`trainer.perceptual_half_res`, `trainer.perceptual_weights` (default: the `.mat` in
`GitHub/resplat/pretrained`). Added on top of our loss: 0.8 L1 + 0.2 SSIM + λ × perceptual, logged as
`train/perceptual`. In the 036 config: `PERC_LAMBDA=0.5` turns it on (adds `_perc0.5` to the run
name), `PERC_HALF=true` for half resolution. Before the first use: the `.mat` needs scipy to read; if
the image has none, convert once with `python -m models.perceptual_loss <in.mat> <out.pt>` in the
resplat venv. Cost estimate (not measured): 50–100 ms and 2–3 GB per rendered view at 960×540.

> **REMINDER (2026-11-28, from the user): turn the perceptual loss ON in the runs after 2272**
> (`PERC_LAMBDA=0.5`). It is off only so that 2272 stays a clean test of changes 1–10. Check this
> before every new launch.

## 2026-11-28 · 036k — 036 balanced on DL3DV-1K + benchmark (job 2279, 4 x H200) + scene cache + speed bench

**Launch.** 2083 (034f, 120 scenes) cancelled at step 56,885 / 60,000 (curve flat: last 10k steps
seen 23.29 -> 23.34, unseen 19.11 -> 19.09; last checkpoint `step_054999.pt`; 2084's comparison report
in `experiments/034f_compare/report.md`). 036k = `FULL1K=1 CPUS=48 MEM=256G EVAL_EVERY=1000
SAVE_EVERY=1000 bash jobs/ffgsplat_036_bal_submit.sh`: changes 1–10 of 036 (as 2272), 1099 train
scenes (120 benchmark + 979 DL3DV-1K, `data/splits/dl3dv_1k133.json`, merged symlink roots), eval on
the same 10 eval_seen + 13 eval_unseen every 1000 steps, checkpoint every 1000, 4 x H200 x accum 2
(8 scenes x 32 views per update), LR 5.5e-4, 60k, both encoders frozen 1000 steps. **Perceptual loss
OFF** (change 11; the user launched it "as it is" after the reminder). No sky: PSNR is not comparable
with 2083 / 034f; compare with 2272 (same scheme, 10 scenes). A first launch (2278) was cancelled
after 78 s by the user to raise the eval frequency.

**Scene cache (new, `dl3dv.cache_dir`, `core/trainer_dl3dv.py`).** Startup with 1112 scenes took
~40 min (Parsers + points built in 12 GIL-bound threads). Now each scene's Parser and final points
are written once to `experiments/scene_cache/<config hash>/<scene>` (built in fork processes, the
ranks split the scenes; `scripts/035_build_scene_cache.py` for a CPU prebuild) and read back with the
points memory-mapped (shared page cache, not one copy per rank). 1112 scenes: build 87 s on 96 CPUs
(034k key) / 214 s in-job (036k key, 2 ranks x 16 procs), read 20 s. Checked identical to the old
loader on 5 scenes (points, eval subsets, cameras, K, scene scalars). `CACHE_VERSION` must be bumped
by hand when the loading code changes what it makes.

**Smoke tests (3g slices, gloo).** 2273 (frozen), 2274 (encoders from step 0: 41.5 GB / slice),
2277 (current code, 48 CPUs / 256 GB, unfreeze at step 10: peak RSS 68 GB, ~5.5 cores used). All OK.
2279 frozen steps: 2.6–2.9 s on 4 x H200 (2083: 3.1 s).

**Speed bench (`scripts/036_speed_bench.py`, jobs 2275 / 2276, one 3g slice, 2 micro-batches).**
Baseline 8.4 s / step: ConvNeXt backward ~5 s, ConvNeXt forward 1.2 s, render + loss 0.8 s, Utonia +
head fwd/bwd ~1.2 s. Same-gradient options give almost nothing: 8 views per rasterization call
1.03x, channels_last / cudnn benchmark / chunk 64 ~0, bf16 slower (11.6 s) and gradients 5.6 % off;
no grad checkpointing OOMs even estimated on a full H200 (~105 GB extra). The only lever is ConvNeXt
training: every 2 steps 1.4x, every 4 steps 1.8x, frozen 2.5x (Utonia frozen: no gain). Resolution
options were dropped (user: do not change the resolution). New switches (defaults = old behaviour):
`trainer.time_sections`, `trainer.render_views_per_call`, `input.image_encoder_every`,
`backbone.update_every`, `input.image_encoder_checkpoint / _channels_last / _compile / _input_scale`,
`trainer.low_res_until`, `trainer.cudnn_benchmark`; the frozen ConvNeXt now runs without a graph.
036k uses none of them.

**Predictions (2026-11-28, before the first eval).** Anchor: 2083 (034f, 120 scenes, with sky) minus
the 036 offset measured on the 10-scene recipe (2272 vs 2077 at 2k / 4k: unseen -0.92 / -1.00 dB,
bounded unseen -0.50 / -0.71, seen -0.60 / -0.34, unseen LPIPS +0.028 / +0.027), i.e. "036 at 120
scenes" ~ unseen 18.35 at 4k, 18.45 at 12k; then +0.0 to +0.8 dB from 120 -> 1099 scenes (10 -> 120 gave
+1.2 with the same model, assumed diminishing). Visits per scene by 60k: ~440 (2083 peaked at ~800).

| metric | prediction |
|---|---|
| unseen PSNR at 4k | 18.2 – 18.6 |
| unseen PSNR at 12k | 18.4 – 18.9 |
| unseen PSNR best | 18.7 – 19.4, reached after 30k (most likely in the last third) |
| unseen PSNR at 60k | within 0.15 dB of its best (no decline: the main prediction) |
| unseen bounded PSNR best | 19.0 – 19.6 (2083: 19.51) |
| unseen LPIPS best | 0.37 – 0.40 (2083: 0.366) |
| seen PSNR at 60k | 21.2 – 22.2 (2083: 23.34; less repetition per scene) |
| seen - unseen gap at 60k | 2.5 – 3.5 dB (2083: 4.2) |
| step time | frozen 2.1–2.2 s (measured); trainable 4.5 – 5.5 s; ~3.6 days incl. 60 evals |
| job RAM | 120 – 190 GB (limit 256) |

Fail signal: unseen peaks before 20k and is > 0.2 dB below its peak by 30k -> data is not the
bottleneck. Caveat: no 036 run on 120 scenes exists, so data and scheme are not separated; only
13 unseen scenes (noisy, ~0.1 dB).

**Interim (2026-11-29, step 15k, 20.7 h).** 4.96 s / step incl. evals (end ~Dec 2). Unseen PSNR
18.02 (1k) -> 19.10 (2k) -> 19.38 (4k) -> 19.53 (8k) -> 19.63 (11k) -> 19.60 (15k): above every
prediction so far (4k: 18.2–18.6 predicted; 12k: 18.4–18.9 predicted, got 19.60; "best" 18.7–19.4
already exceeded) and above 2083's best (19.43 with sky) without sky; bounded unseen 19.68–19.75 vs
2083's 19.51. Gain slowing: +0.43 dB 2k->8k, +0.10 8k->14k, flat 11k–15k (19.60–19.63), no decline;
unseen LPIPS still improving (0.376 at 9k -> 0.371). All 13 unseen scenes up since 1k (+0.8 to +2.5).
Seen 19.24 -> 20.67, still rising (+0.40 over 9k->15k); seen - unseen gap 0.14 (2k) -> 1.07 (15k);
train (mostly 1K scenes) - unseen +0.35 (was -0.83 at 1k). ~109 visits per scene so far. On the 12
scenes of the ReSplat comparison: 19.42 vs ReSplat feed-forward 23.21 (-3.8 dB; 2083 best: -4.0).

**Status (2026-12-02, step 52.5k, LR already 3e-5).** Unseen PSNR 19.71 (20k) -> 19.70 (30k) -> 19.78
(40k) -> 19.78 (50k) -> 19.77 (52k): flat since ~20k (±0.08 dB over 32k steps), no decline. Seen 21.48
(52k), gap 1.72 dB (predicted 2.5–3.5 at 60k: lower). Against the predictions: unseen best 19.78 above
the 18.7–19.4 range; seen within 21.2–22.2. Viewer of step 46999: `viewers/infer_036k` (entry below).
Planned: cancel before 60k to free the 4 H200 for 037kb (needs the user's go; last checkpoint kept).

## Reference · ReSplat on our test frames (run 2026-11-23, logged 2026-11-28)

`experiments/resplat/ours_protocol_ctx32/report.md` (was missing from this log): pretrained ReSplat
(cvg/resplat, DL3DV 512x960), targets = our test split (every 8th COLMAP frame, 39–55 per scene),
context = 32 frames spread over the scene; scored on the 512x960 centre crop (ours on 540x960).
22 of our 23 eval scenes (07d9f972 is not in ReSplat's set). Feed-forward only (refine 0):

| scenes | ReSplat refine 0 PSNR / LPIPS | refine 4 | 2083 (034f) at 12k | 2083 at 56k |
|---|---|---|---|---|
| seen (10) | 23.56 / 0.217 | 24.96 / 0.194 | 22.30 / 0.300 | 23.34 / 0.279 |
| unseen (12) | 23.21 / 0.241 | 24.44 / 0.217 | 19.21 / 0.377 | 18.85 / 0.378 |

So on seen scenes 2083 is within 0.2 dB of feed-forward ReSplat (but trained on those scenes); on
unseen scenes it is 4.0 dB behind (best 2083 checkpoint) with a much worse LPIPS. ReSplat's official
benchmark protocol (first 60 frames, 8 ctx / 8 interleaved targets, `dl3dv960_ctx8_tgt8_refine4`)
gives 26.5 / 28.0 on the same scene groups: not comparable with ours. 036 runs have no sky, so their
PSNR against ReSplat (which renders the sky) is biased low.

## 2026-11-29 · 037 — image-level augmentation (implemented, not trained) + augmentation viewer

**Why.** Each scene's input is a fixed pool (its EDGS points, colours, reference views / pixels); the
random point subset (median 52 % per forward) and the 3D similarity augmentation only thin / move
it. 2279's seen - unseen gap opens slowly (0.14 -> 1.07 dB by 15k). Goal: make every visit look
different photometrically.

**What.** `data/image_augment.py`, config section `augment_image.*` (own top-level section: the DL3DV
scene-cache key is unchanged, checked). One global per-pixel colour draw per micro-batch, applied
identically to the point RGB (P), the reference views (I) and the targets (T): exposure (linear
light), white balance, gamma, contrast about a fixed 0.5 pivot, saturation, hue (YIQ), grayscale,
channel swap. Per reference view (I only): exposure / WB jitter, blur, noise, cutout (1–3 boxes of
0.5–3 % of the view each, ~50x50 to ~125x125 px at 960x540; first version up to 25 %, made smaller
at the user's request), JPEG re-compression. (An in-plane rotation of the reference views with remapped uv was implemented, then
dropped the same day at the user's request: no rotation / roll / zoom.) All random draws
happen before the encoder (ConvNeXt's gradient checkpoints recompute identically); train only (eval /
ablation evals get no `aug`). No zoom / crop / target roll (user: no resolution changes). Presets
`A` (global photometric + per-view exposure jitter) and `B` (A + blur, noise, cutout, JPEG); `AUG_IMG=A|B` in `jobs/ffgsplat_036_bal_submit.sh`.

**Checks** (`scripts/037_test_image_augment.py`, 2279 step 15k weights, 3g slice, final version
without rotation): all pass. Zero strength = identity (colour function, views, encoder features);
P / I consistency |sampled RGB at uv - point RGB| 0.0338 with the global colour draw vs 0.0427 without
(another random scene than the first run's 0.0177 / 0.0208); micro-batch loss off / A / B 0.1697 /
0.1839 / 0.1975 (PSNR 18.01 / 17.33 / 16.70 for a model not trained with it), finite gradients. Cost:
preset B on 180 reference views 0.29 s per micro-batch (~+0.6 s on a ~5 s step); A is colour only.

**Viewer.** `scripts/037_augment_viewer.py` (viser), `jobs/augment_viewer.slurm` (2g slice, port 8090,
newest 2279 checkpoint): per micro-batch of a scene (23 eval + 30 DL3DV-1K scenes), points in 3D
coloured by raw / augmented RGB / ConvNeXt stage-1 or stage-2 PCA (no aug / aug) / feature change /
reference view, reference + target cameras, reference view original | augmented with both feature
maps (PCA fitted without augmentation) and |dF| (viridis), target original | augmented; preset, every
field, seed. Uses the trainer's own code paths. Not trained yet: A / B screens need a go.

## 2026-11-29 · 038 — full-resolution stem of the image stream (implemented, not trained) + field-of-view viewer

**Why (user).** Per point the image stream has RGB at the pixel, stage 1 (stride 4) and stage 2
(stride 8), but no full-resolution feature. Like a U-Net skip, a small conv stem at stride 1 (no
downsampling) is passed straight to the last layer: its map is sampled at the point's exact pixel
and concatenated with the stage-1 / stage-2 features, which already carry the context. No decoder,
no upsampling of the stage maps.

**Field-of-view viewer first** (`scripts/038_rf_viewer.py`, `jobs/rf_viewer.slurm`, port 8091): per
picked point the reference view with 1 px / 5x5 / 76 / 224 px boxes and crops, the effective receptive
field |dF/dI| of stage 1 / stage 2, the point's track over all views (visibility = 20th-percentile depth
per 1/4-res cell of the scene's points, 3 % tolerance; a plain minimum failed: stray points occlude
everything) and its pixel colour vs viewing angle. First point (032dee9f, a column): effective RF
(square holding 50 % / 90 % of |dF/dI|) stage 1 12 / 30 px, stage 2 54 / 114 px (theoretical 76 /
224); visible in 129 of 319 views (114 train, 15 eval) over 0–35 deg from the reference direction;
luma 0.41–0.89 across them (part may be visibility errors: check the tiles).

**What** (`models/image_encoder.py` `FullResStem`, flags `input.image_encoder_fullres` /
`_fullres_ch` (32, default since 2026-11-30: user) / `_fullres_depth` (2) / `_fullres_norm` (true), `FULLRES=1` = change 13 in
`jobs/ffgsplat_036_bal_submit.sh` (`FULLRES_CH`, `FULLRES_DEPTH`, `FULLRES_NORM`), run tag `_fullres32`):
conv3x3(3->ch) GELU conv3x3(ch->ch) at stride 1 on the full-resolution normalised view (5x5 px
receptive field), sampled at the point's pixel, then a per-point LayerNorm over the ch channels whose
gain starts at 0, appended after the 291 channels (before the no-view flag): 291 + ch + flag. The
LayerNorm puts the stem's channels at unit scale like the stages' LN-ed 288 (raw, they start at 0
and stay small next to them); its zero gain keeps the level at exactly 0 at init (`_norm=false`: raw,
last conv zero-init instead). 2,800 parameters at ch 16, 10,208 at ch 32; main AdamW group (not the
ConvNeXt x0.1 group), trainable during the stages' freeze; the chunk checkpoint also covers it. Off =
the model before: same modules / state dict, 2279's checkpoints load strictly, cache key unchanged.

**Checks** (`scripts/038_test_fullres.py`, 2279 step 16k config, 3g slice, jobs 2305 raw / 2306-2307 LN
ch 16 and ch 32): all pass: strict load with the flag off; cache key `ada5d707379f` with and without;
with it on, the first 291 channels are bit-equal to the flag-off encoder's (same stage weights), the new
ones exactly 0 at init, every parameter in exactly one optimizer group, the zero-init parameter (LN gain,
or the last conv when raw) gets a gradient with the stages frozen (step 0) and trainable (step 20000).
Cost per micro-batch (forward + backward; with the flag on only the stage weights are loaded, the rest
is random, so the losses differ; run-to-run noise ~0.05 s):

| | stages frozen (step 0) | stages trainable |
|---|---|---|
| stem off | 1.84–1.86 s, 36.7 GiB | 4.32–4.36 s, 37.5 GiB |
| ch 16, raw | 2.54 s, 37.5 GiB | 4.52 s (+5 %), 39.4 GiB |
| ch 16, LN | 2.53 s, 37.5 GiB | 4.53 s (+5 %), 39.4 GiB (+1.9) |
| ch 32, LN | 2.83 s, 37.8 GiB | 4.83 s (+11 %), 39.7 GiB (+2.2) |

The LayerNorm is free. With the stages frozen the stem makes the chunk checkpoint necessary, so the
stage forward runs twice (hence +0.7-1.0 s). For 036k on 4 x H200 roughly 5.0 -> 5.25 (ch 16) / 5.55
(ch 32) s per step once ConvNeXt trains (scaled, not measured). Not trained yet.


**Debug monitors** (2026-11-30, `trainer.log_debug_grads`, off by default; on for new launches of
`jobs/ffgsplat_036_bal_submit.sh`, `LOG_DEBUG=false` to drop; not in 2313): every 50 steps (`log_debug_every`, `LOG_DEBUG_EVERY`), `fullres/*` =
the stem's gradient norm (after the all-reduce, before clipping; all, convs, LN), its LN gain |mean| /
|max| and bias, and the image MLP's first-layer mean column norm per input level (rgb / stage1 / stage2 /
stem: how much the MLP weighs the stem); `lossgrad/*` = norms of the weighted l1 / ssim / perceptual
gradients on the render of the first view (autograd.grad to the render only), their cosines and the
perceptual share of the total. Check: `scripts/038_test_debug_logs.py` (2g slice, 2312's smoke config,
8 views / 300k points / encoder chunk 8 for memory, fresh weights): all pass; loss identical with the
monitors on, parameter gradients within gsplat's run-to-run noise (max relative 4.6e-2 vs 3.5e-2 off /
off: atomics). First reading (random init, one view, half-res bf16 perceptual at 0.5): gradient norms on
the render l1 6.4e-4, ssim 2.9e-3, perceptual 5.5e-3; perceptual share of the total 0.72; cos(perc,
l1 + ssim) 0.16, cos(l1, ssim) 0.32.
---

## 2026-11-30 · 037 run — perceptual loss (half res, bf16) + augmentation A + full-resolution stem, 120 scenes, two 3g slices (jobs 2313 → 2317, done)

**What.** First training run of 036's changes 11-13 together, on the 120 benchmark train scenes
(`dl3dv_133.json`, eval on the 10 eval_seen + 13 eval_unseen), with 2272's update (2 scenes per update,
LR 4e-4, 20k steps, encoders frozen 1000 steps):
`BENCH120=1 SLICE=1 NGPUS=2 GRAD_ACCUM=1 PERC_LAMBDA=0.5 PERC_HALF=true PERC_BF16=true AUG_IMG=A FULLRES=1
NUM_STEPS=20000 EVAL_EVERY=1000 SAVE_EVERY=1000` in `jobs/ffgsplat_036_bal_submit.sh` (new mode `BENCH120`:
the 120 scenes through FULL1K's merged roots and scene cache `ada5d707379f`, loads in 2 s). 2 x 3g.71gb
(gloo), grad accum 1, views per render call 1. Perceptual loss 0.5 (VGG-19) on top of 0.8 L1 + 0.2 SSIM,
computed on the half-size images with the VGG under bf16 autocast (new `trainer.perceptual_bf16` /
`PERC_BF16`; the feature differences and the loss stay fp32); augmentation A (global colour on points /
reference views / targets alike + per-view exposure / WB jitter; no blur / noise / cutout / JPEG); stem
32 ch + LayerNorm. Run `037_..._fullres32_augA_perc0.5hbf16_..._dl3dv120_acc1x2_lr4e-4_20000`.

**Earlier starts / smoke tests** (30 steps unless noted):
- 2308: 1 slice, accum 2, augmentation B, perceptual full res fp32, encoders frozen: ~9 s / step, 35 GiB
  (38.8 reserved), eval of the 23 scenes ~1.5 min.
- 2309: the same with both encoders trainable from step 0: 11.9-14.5 s / step (mean ~13.3), 37 GiB (40.8
  reserved), ~16 GB RAM. 2272 (same update, none of the three changes) trains at ~8.3 s / step.
- 2310 (B, 1 slice, cancelled after step 90 to use A) and 2311 (A, 1 slice, cancelled at start: too slow).
- 2312: the final setup (2 slices, half-res bf16 perceptual, A), encoders trainable from step 0: 5.3-7.4 s /
  step (mean ~6.8), 32.8 GiB per rank (38.6 reserved), eval over two ranks fine. ~2x faster than 2309
  (slices and perceptual settings changed together, not separated). Expected duration ~1.6-1.7 days.

**Caveats.** The other 120-scene runs (019-034f) used 60k steps at 8 scenes per update (2083: 4 x H200),
so this run is not comparable step for step with 034f, and there is no control run (same recipe without
the three changes): a difference to 034f cannot be attributed to them.

**Restart.** 2313 stopped after step 1000; 2317 resumed from its `step_000999.pt` with the 038 debug
monitors on (`fullres/*`, `lossgrad/*`, every 50 steps). Finished 2026-12-01 08:08 (exit 0).

**Results** (13 eval_unseen / 10 eval_seen, PSNR):

| step | 2k | 4k | 6k | 10k | 11k (best unseen) | 20k |
|---|---|---|---|---|---|---|
| unseen | 18.46 | 18.79 | 18.89 | 18.85 | **18.89** | 18.82 |
| seen | 18.93 | 19.85 | 20.29 | 20.83 | — | 21.43 |
| seen − unseen | 0.47 | 1.06 | 1.40 | 1.98 | — | **2.61** |

Final (20k): unseen 18.82 / SSIM 0.646 / LPIPS 0.372 (bounded 19.24, unbounded 18.33); seen 21.43 /
0.716 / 0.307.

**Findings.**
- Unseen is flat from ~4k (18.8-18.9) while seen keeps rising: with 120 scenes (≈333 visits per scene
  at 2 scenes x 20k) the run memorizes; the three changes add fitting, not generalization.
- Perceptual loss dominates the loss (share ~0.80); the cosine between its render gradient and L1+SSIM's
  is ~0.15 (they barely agree). Global grad norm ~1.5; per-group clipping active from ~2k (ConvNeXt
  group on 38 % of steps, Utonia encoder AdamW 28 %).
- Full-resolution stem is used: its LayerNorm gain grew 0 → 0.13 mean (max 0.44); image-MLP column
  norms of the stem channels 1.29 vs 0.91-1.01 for the ConvNeXt stages.
- Opacity mean 0.105.

---

## 2026-11-30 · 039 — Muon on every weight it can take (tested 2026-12-01; first used in run 2372)

**Why (user).** Muon covered only the hidden Linears (image MLP 2-3, head MLP, Utonia's attention / MLP
Linears: ~3.9M params); the rest went to AdamW by default, including Utonia's sparse-conv kernels (most
of its 6.27M AdamW params) and ConvNeXt (1.24M, AdamW at x0.1).

**What** (`optimizer.muon_extend`, off by default; `MUON_EXTEND=1` = change 14 in
`jobs/ffgsplat_036_bal_submit.sh`, run tag `_muonX`): Muon also on the Utonia hypercolumn projections
(new), the image MLP's first layer (in fusion_muon, wd 0.005), Utonia's sparse-conv kernels (CPE; group
`encoder_conv_muon` at muon_lr x backbone.lr_mult), ConvNeXt's pointwise Linears + the stage-2
downsampling conv (`convnext_muon` at muon_lr x image_encoder_lr_mult), the full-resolution stem's convs
after the first (`muon_conv`). Conv kernels are orthogonalized as the matrix [out, prod(rest)] (new Muon
group key `muon_flatten`; before, a >2-D tensor was orthogonalized per trailing 2-D slice, which no group
used); the layout is checked at build time (spconv [out, k, k, k, in], FILTER_HWIO=False). Stay on
AdamW: input layers (Utonia embedding, ConvNeXt patchify stem, the stem's first conv), the GS head
outputs, depthwise convs, norms / gains / biases. Off = the groups as before.
Check script: `scripts/039_test_muon_extend.py` (groups off = 2317's; every parameter in one group; one
real step finite with the guard silent; flattened polar factors vs the exact one by SVD).

**Check (2026-12-01, job 2370, 2g.35gb, `jobs/039_test_muon_extend.slurm`: 037's step-19999 config with
`backbone.name=utonia_small`, 300k points, 8 views; 2369 failed on a missing `PYTHONPATH` entry).**
10 / 11 PASS: groups with the flag off as in 2317 (AdamW 30 / Muon 0; Utonia AdamW 199 / Muon 74;
ConvNeXt AdamW 62); flag on, every parameter in exactly one group; + Utonia convs 14 (24.98M), ConvNeXt
13 (1.18M), stem convs 1 (9.2k); gradients reach all new groups; one optimizer step finite, guard silent
(peak RMS 0.9997); polar factors orthogonalized (Utonia CPE [432, 11664], ConvNeXt downsampling
[192, 384], random 5-D tensor: 100 % of directions above the floor in [0.7, 1.3]).
FAIL: "flattened Muon weights moved by a small step" (relative change min 0, max 6.7e-5). Likely the
stem's hidden conv: with a freshly built model the stem's LayerNorm gain is 0, so its conv gets a zero
gradient on the first step (expected, not a bug; not verified by name). Left on AdamW with the flag:
~0.13M params (biases, norms, input layers, GS head outputs, depthwise convs).

---

## 2026-12-01 · 037k — 037's recipe + Utonia-small + DL3DV-1K (1099 scenes) + Muon on everything (job 2372, running)

**Why.** 037 memorizes its 120 scenes (unseen flat at 18.8 from 4k, gap 2.6 dB at 20k); 2279 (1099
scenes) generalizes better but the network is the limit (034f TTO: 25.5 dB reachable). User: more data,
bigger point backbone, Muon on every weight.

**What.** Exactly 037 (2317) with three changes:
1. Data: the 1099 train scenes (`FULL1K=1`, `dl3dv_1k133.json`), same 10 + 13 eval scenes.
2. Point backbone: Utonia-small (`UTONIA=small`, new switch in `jobs/ffgsplat_036_bal_submit.sh`;
   official pretrained `utonia_small.pth`: stages 36/72/144/288/432, 37.25M params vs tiny 9.33M);
   hypercolumn → 256 as before. ConvNeXt-T from the DINOv3 weights as before.
3. `MUON_EXTEND=1` (039).
Command: `FULL1K=1 SLICE=1 NGPUS=2 GRAD_ACCUM=1 LR=4e-4 UTONIA=small MUON_EXTEND=1 FULLRES=1 AUG_IMG=A
PERC_LAMBDA=0.5 PERC_HALF=true PERC_BF16=true NUM_STEPS=20000 EVAL_EVERY=1000 SAVE_EVERY=1000 TAG=037k`.
2 x 3g.71gb (gloo), 2 scenes per update, LR 4e-4, 20k steps (40k scene samples, ≈36 visits per scene vs
≈333 in 037), encoders frozen 1000 steps. 32 CPUs / 256G (1099 scenes = 75.7 GiB of points in RAM). Run
`036k_..._fullres32_augA_muonX_perc0.5hbf16_cnxt_uto_small_bal384_dl3dv1k133_acc1x2_lr4e-4_20000_037k`
(prefix `036k` = the submit script's FULL1K tag).

**Submit-script switches added** (`jobs/ffgsplat_036_bal_submit.sh`, backup
`backups/ffgsplat_036_bal_submit.sh.pre_utsmall_20261130`): `UTONIA=tiny|small|base`, `VIEWS=`,
`GRES_OVERRIDE=`, extra `key=value` overrides passed through.

**Smoke tests / starts.**
- 2343 (Utonia-small, 2g.35gb, 8 views): OOM (32.5 GB slice). Built the Utonia-small scene cache
  (`d05bc8d38626`, key includes `backbone.name`).
- 2368 (this run without Muon-extend): cache completed for all 1112 scenes (~80 GB more), 38 GiB reserved
  with encoders frozen; cancelled by the user (smoke tests must be separate and ≤ 30 steps).
- 2371 (30-step memory smoke, 1 slice, 120 scenes, Muon-extend, encoders trainable from step 10):
  **39.1 GiB reserved** (37.4 GiB peak allocated) of ~67, ~5 s / step.
- 2372: cache read in 21 s; ~37.5 GiB reserved, 3.3-6 s / step at the start; expected ~35-40 h.

**Caveats.** Three changes at once: a gain over 037 cannot be attributed to one of them. Memorization
watch: 2279 at the same 40k scene samples (its step 5k) had seen − unseen 0.51 dB, 037 reached 1.06 dB
by 4k; a gap ≥ ~1 dB by 4k with unseen flat = memorizing (options then: Utonia drop-path 0.1 with a
train / eval-mode render check (016's collapse), augmentation B, Utonia LR x0.05, longer freeze).

**Interim (2026-12-02, step 7k, ~5.6 s / step → end ≈ Dec 2 22:00 UTC).** No memorization so far:

| step | 999 | 1999 | 2999 | 3999 | 4999 | 5999 | 6999 |
|---|---|---|---|---|---|---|---|
| unseen | 17.61 | 18.68 | 19.14 | 19.07 | 19.29 | 19.40 | 19.45 |
| seen | 16.89 | 18.54 | 19.11 | 19.14 | 19.58 | 19.62 | 19.74 |
| seen − unseen | −0.72 | −0.14 | −0.03 | 0.07 | 0.29 | 0.22 | 0.29 |

Gap 0.07 dB at 4k (037: 1.06), unseen still rising. Peak allocated after unfreezing: typically 37–40 GiB
per 3g slice, max 58.4 GiB so far (largest scenes); reserved up to 64 GiB. Overall grad norm > 1.0 in
322 of the last 400 logged steps (clip 1.0 is per group).

---

## 2026-12-01 · 036k inference viewer (analysis tool, no training)

`viewers/infer_036k` (copy of `infer_034f` + the 036 per-point offset bound: offsets shown as a fraction
of each point's bound max(3 vox, 8 % of the reference-camera distance), stats in voxels + bound p50 /
p95). Data: `STEPS="046999" sbatch jobs/viewer_infer036k_prep.slurm` (2g.35gb, ~3 min for the 23 eval
scenes, ~0.8 GB per step; PSNR equals the training log's eval, e.g. 0a1b7c20 22.27 vs 22.263). Served by
`jobs/viewers_http.slurm` → http://localhost:8765/infer_036k/. 2279 at step 46999, weakest unseen:
6d81c5ab 15.47, dafa9c7c 15.60, 2f3e1c0f 18.27; 0a1b7c20: median offset 0.6 vox of a median bound
11.5 vox, 2.1 % saturated. (2279 at 49999: unseen 19.78, seen 21.47.)

---

## 2026-12-02 · 037kb — 037k + Utonia-base + encoders' LR x 0.3 + 4 scenes per update (job 2379, running)

**What.** 2372's recipe (037k) with three changes: (1) Utonia-base (137.25M params, `utonia.pth`; stages
54/108/216/432/576, depths 3/3/3/12/3; small = 37.25M, 36…432, 2/2/2/6/2); (2) pretrained encoders' LR
x 0.3 instead of x 0.1 (Utonia and ConvNeXt: 1.2e-4 after unfreezing at step 1000); (3) 4 scenes per
update (2 full H200 x grad accum 2, NCCL) instead of 2. Main LR 4e-4, 20k steps (80k scene samples,
≈73 visits per scene), eval / save every 1000, 32 views, everything else = 2372. Model ≈140M in total.
`jobs/ffgsplat_037kb_submit.sh` (`MODE=smoke` = 30-step memory smoke on 1 H200, 120 scenes, encoders
trainable from step 10, no eval / saves / wandb; default = the run). Run name
`037kb_…_ug0.04_elr0.3-0.3_fullres32_augA_muonX_perc0.5hbf16_cnxt_uto_base_bal384_dl3dv1k133_acc2x2_lr4e-4_20000`.

**Submit-script switches added** (`jobs/ffgsplat_036_bal_submit.sh`; backup
`backups/ffgsplat_036_bal_submit.sh.pre_jobtag_20261202`): `JOB_TAG_OVERRIDE=` (run-name prefix; here `037kb`
instead of FULL1K's `036k`), `UTO_LR_MULT=` (Utonia LR multiplier, was hard-coded 0.1; non-default
encoder multipliers add `_elr<uto>-<img>` to the name). 2372's command still yields its old name.

**Scene cache.** Key of `backbone.name=utonia` = `2278e06c2e30` (key = sha1 of `key.json`, first 12 hex);
created as a hardlinked copy of the Utonia-small cache `d05bc8d38626` (files byte-identical; the keys
differ only in `backbone.name`), so no extra space and no rebuild.

**Expected memory** (from 2372, small, 1 scene per GPU: 35 GiB frozen, 37–40 typical, max 58.4 GiB after
unfreezing): base adds ≈1.1 GB weights / grads / Muon state and ≈2.25x the stored Utonia activations
(+4–6 GiB) → ≈43–47 GiB typical, ≈65–70 GiB on the largest scenes; fits a full H200, too tight for 3g.

**Caveats.** Three changes vs 2372 at once (size, encoder LR, batch): a difference cannot be attributed to
one. Needs the 4 H200 that 2279 holds (2279 plateaued: unseen 19.70–19.78 since 20k). Watch: unseen still
rising > 0.2 dB / 2k at 15–20k → undertrained (next: 30–40k); seen − unseen ≥ ~1 dB with unseen flat →
memorizing. Results: pending.

**Launch (2026-12-02).** 2279 cancelled at step 52.5k (last checkpoint `step_051999.pt`). Smoke 2378 (1 H200,
120 scenes, encoders trainable from step 10, 30 steps): exit 0; **peak 40.4 GiB allocated / 43.9 GiB reserved**
(frozen: 28.8 / 31.2); 3.1–3.6 s per scene-step once trainable; Utonia groups = Muon 44.81M (attention / MLP)
+ 92.30M (24 sparse-conv kernels) + AdamW 0.14M = 137.25M (all of it in the optimizer). Run **2379** (2 x H200,
accum 2): cache `2278e06c2e30` read in 20 s; frozen steps 3.9–4.1 s, 35.5 GiB allocated. Expected ≈6.5–7 s per
step after unfreezing → ≈38–40 h incl. evals (end ≈ Dec 3 afternoon UTC).

**Decisions behind the settings (discussion 2026-12-02).**
- Encoders' LR x 0.3: the x 0.1 multiplier dates from the small encoders and was never tuned; with
  ≈36–73 visits per scene the run is far from memorizing, so the pretrained parts can move faster.
- Main LR kept at 4e-4 (never swept; inherited): with Muon's moonlight scaling (update RMS ≈ 0.2 x LR per
  element whatever the shape) a wider matrix already gets a larger total change at the same LR, and the
  per-group clip at 1.0 is hit often at 2 scenes per update. 2 → 4 scenes would allow ≈1.4x (≈5.5e-4, the
  8-scene value of 034f / 036k); left at 4e-4 so that the encoder LR is the only LR change.
- 4 scenes per update, not 8: 8 on 2 GPUs = accum 4 (≈4x the time per step) and 160k scene samples in
  20k steps (≈145 visits per scene, 2279's regime where the gap reached 1.2 dB at 20k with Utonia-tiny).
- 32 rendered views kept: one view per k-means camera cluster already covers each scene (≈11 % of its
  ≈270–300 train views), views of a scene are correlated, and the update's noise is dominated by the
  2–4 scenes drawn. 64 views would cost ≈+15–30 % per step (render + loss = 0.8 s of 8.4 s in the speed
  bench, plus the perceptual loss) and almost no memory (16 → 32 views: +1 GB in test 1742).
- 20k steps: the encoders are pretrained (adapted, not learned from scratch) and bigger models are
  usually more sample-efficient; 80k scene samples = 2x 2372's. Stopping a longer cosine schedule early
  would leave the LR undecayed, so a longer run (30–40k) only if unseen is still rising at 15–20k, or
  right away if the smoke shows < ~6 s / step.

---

## 2026-12-02 · Reference · parameter counts (Utonia sizes, ReSplat)

Counted from the checkpoint files' tensor shapes on the login node (no torch; Utonia-small's count
matches the 37.25M the trainer logs).

| model | params | detail |
|---|---|---|
| Utonia-tiny (`utonia_tiny.pth`) | 9.33M | channels 18/36/72/144/216, depths 2/2/2/6/2 |
| Utonia-small (`utonia_small.pth`) | 37.25M | channels 36/72/144/288/432, depths 2/2/2/6/2 |
| Utonia-base (`utonia.pth`) | 137.25M | channels 54/108/216/432/576, depths 3/3/3/12/3, heads 3/6/12/24/32; pretrained with drop path 0.3 (ours 0) |
| ReSplat-base (DL3DV 512x960, 8 views) | 223.98M | depth predictor 106.38M (of which monocular ViT-B 86.58M), point transformer `encoder.pt` 96.95M, refinement (update module / error attention / head / feature / projections) 14.6M, Gaussian regressor + head 5.4M, other projections 0.6M |
| ours, 037k (Utonia-small) | ≈39.8M | Muon 39.65M + AdamW 0.15M with Muon-extend; ConvNeXt stages 1–2 1.25M |
| ours, 037kb (Utonia-base) | ≈140M | Utonia ≈98 % of it |

Our point side with base (137M) would exceed ReSplat's (97M); the whole model stays ≈0.6x ReSplat, the
gap being ReSplat's ViT-B image side (vs our 1.3M ConvNeXt part + stem).

---

## 2026-12-02 · DL3DV-2K downloaded + plan for 2K / 3K + storage audit (data, no training)

**Download.** `sbatch jobs/dl3dv_download/dl3dv_download.slurm 2K` (job 2377, CPU, 8 workers): 1000
scenes in the 2K batch, 20 benchmark scenes skipped, **980 ok / 0 bad**, 287 GB, 98 min (the HF rate
limit sets the pace). Output `datasets/dl3dv_2k/<hash>/gaussian_splat/{images_4, sparse/0,
transforms.json}` + `status.json` / `DONE`. Not yet converted / pointed / merged.

**Plan** for 2K + 3K (≈1,955 usable scenes): `docs/plan_dl3dv_2k3k.md` (checklist: script changes to
the 1K pipeline, commands per step, timings, pitfalls). Pipeline per batch: download → usable list →
JPEG packages + checks → EDGS slim points + DA3 check (≈6.2 min per scene per slice ≈ 100 slice-hours
per 1000 scenes) → merged symlink roots + split `dl3dv_2k133.json` → normals + kNN → scene cache.

**Storage per scene** (measured on DL3DV-1K): raw 313 MB, EDGS slim 195, scene cache 77 (per key),
JPEG packages 55, normals 13, kNN 9, DA3 check 4 → ≈0.67 GB; ≈0.66 TB per 1000 scenes, 1.33 TB for
2K + 3K vs 1.2 TB free on 2026-12-01 → 2K end to end first, then cleanup + 3K. Raw PNGs must stay
(the Parser checks every COLMAP image exists, `data/datasets/colmap.py:316`).

**Scene-cache audit.** The cache is the DL3DV loader's, not Utonia's (Parser + final EDGS points per
scene; startup in seconds instead of ~40 min, points memory-mapped and shared by ranks / workers). Its
key includes `backbone.name`, so the tiny (`ada5d707379f`) and small (`d05bc8d38626`) caches are
**byte-identical** (key.json differs only in the name; means / feat compared) = 85 GB duplicated.
Third key `9bd065a65ddf` (88 GB) = 034k's, unused now. Cleanup candidates (not done; need the user's
OK): `9bd065a65ddf`, `ada5d707379f` → hardlinks after 2279 ends, `normals_1k_up` (14 GB, 034k only).
Fix for the future: drop `name` from `bb_keys` in `TrainerDL3DV._cache_key` (with a one-off rename).

**Processing (2026-12-02).** Pipeline scripts take the batch now (defaults = 1K; backups
`backups/dl3dv_pipeline_pre2k_20261202/`): `SRC` / `OUT` / `PKG` overrides in `convert_1k.slurm`,
`check_1k_gpu.slurm`, `process_scene.sh`; `submit_all.sh` takes `BATCH`, `SLICES` (incl. full `h200`), `DEP`
(the 1K-only verify step is skipped for other batches); `prep_036_nosky.slurm` and
`ffgsplat_036_bal_submit.sh` (FULL1K) take `SPLIT_NAME` (default `dl3dv_1k133`; run names unchanged). New:
`jobs/dl3dv_convert/make_scenes_ok.py` (980 / 980 usable), `jobs/dl3dv_merge.py` (links + split; dry run OK).
Convert array 2380: 0 failures, 53 GB, ≈2 s per scene; CPU checks 964 ok + 16 borderline (min JPEG PSNR
37.1–38.0 dB vs the 38 threshold, or K off by 1–5e-6; kept, as 1K's 5). GPU decode check 2414 running.
Points jobs 2391–2400 (2 x H200, 4 x 2g, 4 x 1g, one claim dir): ≈4 min per scene on a full H200
(undistort 13 s, DA3 55 s, delentropy 13 s, EDGS 160 s, DA3 check 8 s), ≈10 h for the batch.

---

## 2026-12-02 · 040 — plain pyramid image encoder + geometry → image cross-attention over the levels (implemented, not trained)

**Why.** The image stream is crucial (stream ablation), but it comes in pieces:
- a full-resolution stem (038) plus ConvNeXt stages 1–2;
- three separate per-point samples, each with its own norm, plus raw rgb, concatenated (323 + flag);
- no /2 level, and nothing coarser than /8;
- an image MLP that applies the same recipe to every point, so the geometry has no say in which image scale is read.

034f's TTO ceiling (25.5 vs 19.2 dB) and the drift of `image_mlp` / `head_mlp` point at the network,
not the data. ConvNeXt's backward is ~5 of 8.4 s per step (speed bench). Diagram:
https://claude.ai/artifact/6X7dRJmALakc7zwiTt2btr (views: now / control / proposed).

**1. `input.image_encoder_arch=plain`** (`models/image_encoder.py` `PlainImageEncoder`). One chain of
3×3 convs (pad 1), trained from scratch. Level k has stride 2^k and channels
`input.image_encoder_plain_channels` (default 32 / 64 / 96 / 192 / 256 / 256 at /1 … /32).
- Each level: conv3×3 (stride 1 for L0, 2 otherwise) → LN → GELU → conv3×3 s1 → + the first conv's activation → LN → GELU.
- Per point: the raw bilinear sample of every level at `ref_uv`, concatenated: 896 channels, no rgb, no per-point norm (the fusion normalises each level).
- Unchanged from today: view chunks with one gradient checkpoint each, and exact zeros for no-view points.
- No frozen phase: `image_encoder_freeze_steps` / `_every` / `_lr_mult` / `_pretrained` / `_weights` are unused with plain.
- Optimizer: main groups (AdamW lr). With `muon_extend`, every conv except the first goes to Muon flattened (`muon_conv`), like the 038 stem.
- Rejected with `image_encoder_fullres` or `_input_scale` ≠ 1. Still needs `image_source=convnext`, which now means "live encoder on the reference views".
- Estimates (formula, not measured): ≈ 2.9 M params, ≈ 23.6 G MACs per 960×540 view (today ≈ 21 G), theoretical RF ≈ 190 px at L5 (today 224 at stage 2).

**2. `input.image_stream_fusion=geo_xattn`** (`models/image_fusion.py` `LevelCrossAttention`). Replaces the image MLP.

```
t_k = Linear_k(LN_k(level sample k)) + e_k           6 tokens x 256 (e_k: learned level embedding)
q   = Linear(LN([g | extra]))                        g = point stream (Utonia hypercolumn 256 + skip 128)
2 x { q = q + CrossAttn(LN(q), LN(T));  q = q + MLP(LN(q)) }   8 heads x 32, MLP 256 -> 512 -> 256
img = Linear(LN(q))                                  256 -> image_stream_out (384)
-> fusion_norm, [g | img] -> head MLP (unchanged)
```

- Flags: `image_stream_xattn_dim` 256, `_heads` 8, `_layers` 2, `_mlp_ratio` 2, `_self_layers` 0 (optional self-attention over the 6 tokens first), `_chunk` 131072, `_checkpoint` true.
- Only points with a view enter the attention, in point chunks, each a gradient checkpoint. No-view points get a learned vector (`noview`, zero at init), so there is no fully masked softmax.
- `extra` = the `input.features` channels before the encoder's (none in 036/037).
- Works with the ConvNeXt encoder too, with levels [rgb 3, stage 1 96, stage 2 192 (+ stem)]: `arch=convnext` + `geo_xattn` is the control that isolates the fusion from the backbone.
- Optimizer: the hidden Linears go to Muon. The level projections (they read the image features) stay on AdamW unless `muon_extend`. All of its Linears join `fusion_weight_decay`, as the image MLP did.
- ≈ 1.1 M params. Einsum attention: 1 query against 6 keys, so flash attention would not help.

**Backward compatibility.**
- Defaults (`convnext`, `concat`) build exactly the model before. No new modules or state-dict keys: `model.image_xattn` is None, and the ConvNeXt encoder only gained a plain-list attribute `level_channels`. Old checkpoints load strictly.
- All new flags start with `image_encoder_` / `image_stream_`, so the DL3DV scene-cache key is unchanged.
- `scripts/analysis/skip_vs_backbone.py` assumes `image_mlp`, so it does not support geo_xattn models.
- Backups of the edited files: `backups/pre040_20261202/`.

**Memory estimate, image side, per 1 M points, fp32, 32-view chunks** (shapes only, ±30 %; the smoke gives the real peak):

| | Today | 040 |
|---|---|---|
| encoder recompute peak per view chunk | ≈ 27 GB | ≈ 23 GB (L0 alone ≈ 12.7) |
| per-point features kept for backward | ≈ 1.3 GB | ≈ 3.6 GB (896 ch) |
| image MLP vs cross-attention activations | ≈ 11 GB | ≈ 4 GB (chunked, checkpointed) |

**Risks.**
- Scratch vs pretrained has never been measured here.
- 12.4 of the 23.6 G MACs run at /1 and /2: memory-bandwidth bound, and with no frozen phase steps may be slower than today.
- Expect `IMG_CHUNK=16` on 3g slices.
- The comparison is confounded (two changes at once), hence the `convnext` + `geo_xattn` control.

**Files.**
- New: `models/image_fusion.py`, `scripts/040_check_image_stream.py` (shapes, no-view zeros, gradients to all levels / projections / query, checkpoint and chunk equivalence, ConvNeXt state dict unchanged, `--bench` time and peak memory at 32 views + 1 M points), `jobs/check_040.slurm`, `jobs/ffgsplat_040_submit.sh` (037kb's recipe, FULLRES=0 + the two flags; `MODE=smoke` = 30 steps on 1 H200).
- Edited: `models/image_encoder.py`, `models/point_model.py`, `core/trainer.py`, `data/edgs_points.py`.
- Only `py_compile` and the submit script's `DRY=1` have run: **not run on a GPU yet**.
**Smoke (job 2421, 2026-12-02; 2 x H200, Utonia-base, 120 scenes, 30 steps):** completed, no errors, eval + save fine.
- Optimizer printout as planned: `fusion_muon` 1.87 M, plain convs 11 in `muon_conv` (2.91 M), Utonia unchanged.
- Peak allocated per GPU: **60.5 GiB** (reserved 63.6) vs **40.4 GiB** (43.9) in 037kb's smoke 2378. So the estimate's direction was wrong: the image side costs **~+15–20 GiB** more, not less. Likely cause: the full-resolution levels (L0 /1, L1 /2) recomputed in fp32 per 32-view chunk (+ LayerNorm2d permute copies). Not profiled.
- Step time after step 10: **3.7–4.7 s** vs 3.1–3.6 s (≈ +20 %). Before step 10: 3.7 vs 1.8 s, because the plain encoder has no frozen phase.
- Fits a full H200 with room to spare. On a 3g.71gb slice the peak is too close to the limit; use `IMG_CHUNK=16` there.
- The smoke tests memory and stability only (unseen PSNR 13.7 at step 29 says nothing about quality).

**Run: job 2422** (launched 2026-12-02 ~12:25 UTC). 037kb's layout: DL3DV-1K split `dl3dv_1k133`, 2 x H200, accumulation 2 (4 scenes per update), LR 4e-4, Utonia-base x 0.3, 20k steps, eval / save every 1000. PERC_LAMBDA=0.5 and MUON_EXTEND=1. Compare with 2379 (037kb) step for step.

- The 040 run name still shows `_cnxt_` / `elr…-0.1` from the 036 tag builder; the `040` prefix identifies it.

---

## 2026-12-03 · 041 — spatial neck (Utonia's patch attention, no conv, 1.29 M) instead of the head MLP (implemented, not run)

**Why.** After the fusion every point is decided on its own (head MLP 768 → 512 + six Linears): no point
sees another point's fused feature. 034f's TTO ceiling points at the network. Design discussion
2026-12-03 (paper Stage 2, the user's schema `docs/ffgsplat_proposed_schema.pdf`); the user chose
Utonia's own blocks for the neck. Diagram: https://claude.ai/artifact/6X7dRJmALakc7zwiTt2btr
(updated 2026-12-04 to 041 as implemented).

**1. `head.neck=utonia`** (`models/spatial_neck.py` `UtoniaNeck`; needs a Utonia backbone,
`input.image_stream_fusion=geo_xattn`, `head.hidden_dim=0`). One residual stream of width
`input.image_stream_xattn_dim` (288) from the fusion's query to the heads:

```
h0 = Linear(LN([g | extra]))                      g = Utonia hypercolumn 256 + skip 128
2 x cross-attention over the 6 image-level tokens (040)   -> h [N, 288]; no view: h0 + learned vector
v  = mean of h per 0.04 voxel (Utonia's grid)     [Nv, 288]
x  = Linear 288 -> 120 (v)                         the neck's own width, 4 heads x 30
L G L G L on x:  L = 2 attention blocks: x += Attn(LN x) (Utonia's SerializedAttention: patches of 1024 voxels,
                     3-D RoPE, flash); x += MLP(LN x) (120 -> 240 -> 120). NO convolution.
                 G = voxels of each 0.32 cell (8^3 voxels) -> one token (Linear, max, LN, GELU), 2 blocks over all tokens
                     (one patch of 8192), x += Linear(LN(token))[cell]
h  = h + Linear 120 -> 288 (x - x_in)[voxel];  LN(h) -> six output Linears (scales 3, rotation 6, opacity 1, sh0 3, shN 45, offsets 3)
```

- Removed with the flag: image output projection 256 → 384, the [g | img] concat and its two LayerNorms,
  the head MLP. `LevelCrossAttention(out_channels=None)` returns the state for every point.
- Width: Utonia's 3-D RoPE needs width / heads to be a multiple of 6, so 256 is not possible with 8 heads;
  288 = 8 x 36 (240 = 8 x 30 is the cheaper option). RoPE reads the coordinates x 7.5 (0.3 rad per voxel at
  the top frequency; tokens x 1).
- Voxel = Utonia's (`backbone.grid_size`, 0.04; user's choice 2026-12-04, first written at 0.01): the
  submit script takes `NECK_GRID` from `UTONIA_GRID` and keeps the G cells at 0.32 (stride 8). Per forward
  (133 scenes): median 142k voxels (p90 260k, max 377k) instead of 601k at 0.01, so about 4x fewer rows
  (memory and time of the neck); 7.3 points per voxel and only 7 % of points alone in theirs (42 % at
  0.01), so almost every point shares its neck update with neighbours on top of its own h. The grid is
  anchored at the cloud's minimum, so the voxels have Utonia's size but not its exact boundaries.
- Each Block and each G stage is one gradient checkpoint; orders shuffled once per forward (as Utonia).
- No conv, narrow neck (user, 2026-12-04: "no conv... just the attention"; the paper's neck is ~1.3 M). First
  written with Utonia's full `Block` at width 288: 30.2 M parameters, 74 % of them in the ten 3^3 sparse-conv
  kernels. Now `head.neck_conv=false` (blocks = Utonia's `SerializedAttention` + `MLP` only), `head.neck_dim=120`,
  `head.neck_heads=4`: one block 0.117 M, ten blocks 1.165 M, pooling / read-back 0.059 M, Linear in / out
  0.069 M = **1.29 M** (formula). `neck_conv=true` + `neck_dim=0` gives the 30 M version back.
- Optimizer: neck Linears → Muon (qkv → `muon_qkv`); the non-qkv ones are in `fusion_weight_decay`.
- Stream ablation with the neck: "image" = no point reads its image (h = h0 + the no-view vector),
  "point" = g zeroed before the query (coordinates still reach the neck).

**2. `head.rot_param=frame6`.** The rotation head predicts 6 numbers: n = normalize(input normal + Δn),
t = a fixed tangent + Δt made orthogonal to n, R = [t | n x t | n] → unit quaternion. At zero output the
Gaussian's z axis is the input PCA normal (e_z where the normal is missing).

**3. `head.offset_sigma_mult=4`.** Offset bound = min(4 x the point's kNN spacing, the 036 bound).

**Backward compatibility.** Defaults (`neck=none`, `rot_param=quat`, `offset_sigma_mult=0`) build the model
before: no new modules or state-dict keys, same init order; flags live in `head.*`, so the scene-cache key
is unchanged. Backups: `backups/pre041_20261203/`.

**Files.** New: `models/spatial_neck.py`, `scripts/041_check_neck.py` (+ `jobs/check_041.slurm`: neck,
fusion state mode, frame6, flag off = pre-041 model, init = input cloud, `--bench` at 1.13 M points),
`jobs/ffgsplat_041_submit.sh` (2422's recipe + the flags; `MODE=smoke` = 30 steps on 1 H200; switches
`NECK_DIM / _WIDTH / _HEADS / _CONV / _STAGES / _LOCAL_DEPTH / _GLOBAL_DEPTH / _GRID / _GLOBAL_STRIDE / _PATCH / _POOL`, `ROT_PARAM`,
`OFFSET_SIGMA`). Edited: `models/image_fusion.py`, `models/point_model.py`, `core/trainer.py`.

**Smoke (job 2447, 2026-12-04; 1 x H200, Utonia-base, 120 scenes, 30 steps, no-conv neck 120 wide):** completed,
exit 0, 4 min 39 s. Trainer printout: neck 1.29 M params, no conv kernels; fusion 1.71 M (288 wide); optimizer
groups as designed (`muon` 15 matrices of which the neck's 10 fused qkv; `fusion_muon` 2.54 M = fusion + the
neck's other Linears). Peak allocated **51.3 GiB** (reserved 58.3) vs 60.5 (63.6) in 040's smoke 2421; step
time once Utonia trains 4.2–4.9 s vs 3.7–4.7 s. Neck voxels = Utonia's count (49k–351k per forward), tokens
831–10.7k (one logged step above the 8192 patch). Offsets: bound mean 0.03–0.08 (2422: ~0.15), 4–13 % of it
used, none saturated in 30 steps. `gradnorm/head_quats` ~0.001 (frame6 head: near-isotropic Gaussians at the
start). Memory / stability only; the check job (`jobs/check_041.slurm`) has not run. Memory: 2422 peaks at 98.6 GiB allocated on its
largest steps (median 45); with 0.04 voxels and width 120 the neck's rows are small (median 142k x 120):
estimated +2–4 GiB, unmeasured. Three changes at once (neck, rotation, offset bound).

---

## 2026-12-04 · DL3DV-2K merged + 041 config for it (data + config, nothing run)

`python3 jobs/dl3dv_merge.py --batch 2k --base dl3dv_1k133 --out dl3dv_2k133`: 978 of the 980 2K scenes have
points + DA3 check (missing 1ca90e62, d26afc87); 3912 symlinks into the merged roots; new split
`data/splits/dl3dv_2k133.json`: train 2077 (120 benchmark + 979 1K + 978 2K), same 10 eval_seen + 13
eval_unseen. GPU decode check 2414: 0 failed. Config: `jobs/ffgsplat_041_2k_submit.sh` = the 041 run on this
split (MEM 384G; refuses to submit while normals / kNN are missing). Still to do for the 978 new scenes:
normals + kNN (`FULL1K=1 SPLIT_NAME=dl3dv_2k133 sbatch --time=24:00:00 jobs/prep_036_nosky.slurm`), scene
cache (built at the first start). At 20k steps the 2K run gives ~38 visits per scene (1K: ~73).

**Prep + launch (2026-12-04).** Normals + kNN for the 978 new scenes: job 2448 (132 CPUs, 44 scenes in
parallel), 28 min, 2090 / 2090 each, no failures. **Run: job 2449** = `bash jobs/ffgsplat_041_2k_submit.sh`
(041 model with all three changes: no-conv neck 1.29 M, frame6 rotation, offset bound 4 sigma; 2 x H200,
4 scenes per update, LR 4e-4, 20k steps, eval / save every 1000, PERC_LAMBDA=0.5, MUON_EXTEND=1). Startup:
scene cache for the 978 new scenes built in-job in 194–198 s (2 ranks x 16 processes), 2090 scenes read in
43 s, 142.4 GiB of points memory-mapped. First steps: 43 GiB allocated, ~8.5 s / step with Utonia frozen.
No 041 run on the 1K split exists, so against 2422 this changes model and data together.

**Relaunch with perceptual weight 0.2 (2026-12-04, user).** 2449 cancelled at step ~70 (no checkpoint);
**job 2450** = the same run with `PERC_LAMBDA=0.2` (run name `…_perc0.2hbf16_…_dl3dv2k133_…`). Why: in 2422
(weight 0.5) the perceptual term's gradient on the render is ~2.4x that of L1 + SSIM together (norms
6.0e-3 vs 0.64e-3 and 2.2e-3; `lossgrad/perc_share` 0.80–0.83, cosine with L1 + SSIM 0.15), stable over
16k steps; 0.2 makes the two about equal. Untested choice: no pair of runs differs only in this weight.
Against 2422, 2450 now changes model, data and the loss weight.

**Back to 0.5 (2026-12-04, user).** 2450 cancelled at step ~75 (no checkpoint); **job 2451** = the same run
with the default `PERC_LAMBDA=0.5` (as 2422). So 2451 differs from 2422 in the model (041) and the data (2K)
only. The 0.2 question stays open (untested).

**Predictions for 2451 (written 2026-12-04 at step ~465, before any eval).** Anchor: 2422 (040, 1K) unseen
18.21 / 19.28 / 19.71 / 20.20 / 20.41 at 1k / 2k / 4k / 10k / 16k, seen 21.63 at 16k (gap 1.22), expected to
end near 20.45 / 21.7. Early train PSNR of 2451 is +1.0 dB over 2422 (steps 100–300, standard error 0.33).

| metric at 20k | prediction |
|---|---|
| unseen PSNR | 20.5 – 21.0 (most likely ~20.7) |
| unseen LPIPS | 0.315 – 0.325 |
| seen PSNR | 21.0 – 21.6 (below 2422: ~38 visits per scene instead of ~73) |
| seen − unseen | 0.5 – 0.8 dB |
| unseen at 1k / 2k | 18.5 – 19.1 / 19.4 – 19.8 (early lead mostly kept at 1k, shrinking after) |

Fail signals: unseen at 4k not above 2422's 19.71 → the early lead was scene mix / speed only; `offset_sat_frac`
rising past ~10 % → the 4-sigma offset bound is holding it back. Model, data and scene mix are confounded.

---

## 2026-12-05 · bf16 image encoder (speed, implemented + smoke-measured, not trained)

**Why.** Where 2470's ~9.2 s / step goes (2 micro-batches per GPU, so ~4.6 s each): the plain image encoder
(~160 full-resolution reference views per micro-batch; forward, checkpoint recompute, backward) is ~45 % of
a micro-batch, the largest single cost. Mostly memory-bound per-pixel work (LayerNorm2d permutes, GELU) at L0 / L1.

**`input.image_encoder_bf16`** (plain encoder only; default off; `models/image_encoder.py`): convs under bf16
autocast, `LayerNorm2d` kept in bf16 (`low_precision`; PyTorch still accumulates the statistics in fp32);
per-point samples interpolated in fp32; the maps' gradients summed in fp32 (`_RowsF32`, one fused gather of the
4 bilinear corners). Weights / optimizer fp32; Utonia, fusion, neck untouched. No new weights, scene-cache key
unchanged. Checks (`scripts/bf16enc_check.py`): sampling forward bit-identical; map gradient error vs fp32
1.7e-3 (plain bf16 accumulation: 8.8e-3 at L5, ~49 points per pixel); features within 0.6 % (L0) – 2.3 % (L5)
of fp32; worst parameter-gradient cosine 0.9991. Launch default: `IMG_BF16=1` in `jobs/ffgsplat_041_submit.sh`
(so also the 2K config); `IMG_BF16=0` = fp32 as 2470.

**Smokes** (`jobs/smoke_bf16enc_041.sh`, 041 recipe, 1 x H200, 120 scenes, 30 steps, section timers; medians of
steps 11–29, one micro-batch; scene order differs per job, so not paired):

| job | encoder | s / step | encoder fwd | model bwd | peak alloc / reserved GiB |
|---|---|---|---|---|---|
| 2488 | fp32 (= 2470) | 4.13 | 0.63 | 2.36 | 51.5 / 55.7 |
| 2489 | bf16 | 3.70 | 0.50 | 2.03 | 42.1 / 43.9 |
| 2490 | bf16 + channels_last | 3.68 | 0.49 | 2.02 | 46.1 / 47.2 |
| 2491 | + chunk 64 | 3.72 | 0.49 | 2.04 | 45.9 / 54.3 |
| 2492 | + torch.compile (chunk 64) | 3.12 | 0.23 | 1.71 | 54.8 / 68.5 |

- bf16: −0.43 s per micro-batch (−10 %), −9 GiB peak; expected ~0.9 s per 2470-like step. channels_last ~0,
  chunk 64 no gain (more memory): the chunk size is not the bottleneck. Render + loss is 0.48 s at 32 targets.
- torch.compile: fastest (−25 %) but **not used**. At chunk 32 the compiled backward failed a stride assert after
  the dynamic recompile (2493; fixed with static shapes + chunks padded to multiples of 8); then NaN encoder
  gradients in training (`gradnorm/adamw` and `muon_conv` NaN at step 0 of 2494 and step 14 of 2495), the next
  forward's NaN features breaking the neck's max-pool argmax ("scatter gather index out of bounds"). Not
  reproduced on random inputs (`scripts/bf16enc_compile_repro.py`: all padded sizes, matches eager). Kept
  behind `input.image_encoder_compile` (marked experimental), off everywhere.
- Quality of bf16 vs fp32 not measured (smokes are time / memory only).

Backups: `backups/pre_bf16enc_20261205/`. Check / repro jobs ran inside the held allocation 2477.

---

## 2026-12-05 · WSD LR schedule (warmup–stable–decay) instead of OneCycle — run 2497 (training)

**Why.** In the 1K runs, unseen PSNR stopped improving at ~8–12k steps (~30–45 visits per scene). The late
gain of the 20k runs coincides with the cosine's LR fall rather than with the extra steps:

| run | unseen 8k → 20k | seen 8k → 20k | seen − unseen @20k |
|---|---|---|---|
| 2422 (040) | 19.97 → 20.40 | 20.68 → 21.76 | 1.36 |
| 2379 (037kb) | 19.80 → 19.99 | 20.53 → 21.38 | 1.39 |
| 2279 (036k, 52k steps) | 19.53 → 19.71 (19.77 at 52k) | 20.16 → 20.90 (21.48) | 1.71 |

So the cosine spends most of its steps at a decaying LR, starting right after the warmup. 2470 (041, 2K) is
still at +0.15 dB unseen per 1000 steps at 6k with a seen − unseen gap of 0.26. WSD holds the peak LR and
puts the decay at the end: Hägele et al. 2024 (constant + cooldown matches cosine, 1−sqrt beats linear, a
cooldown of ≤20 % is enough) and MiniCPM's WSD. The stable checkpoints can later be branched into short decays.

**Implementation** (flags, defaults = OneCycle as before):
- `optimizer.schedule=wsd`, `warmup_steps`, `decay_frac`, `decay_shape` (1-sqrt | linear | cos) and
  `encoder_ramp_steps` (Utonia groups ramp 0 → 1 after `backbone.freeze_steps`).
- `core/lr_schedule.py` (pure Python; `python core/lr_schedule.py 20000` prints the curve) and
  `Trainer._build_wsd` (LambdaLR).
- The resume path no longer assumes OneCycle's group keys.
- `SCHED=wsd` switch in `jobs/ffgsplat_041_submit.sh` (WARMUP_STEPS 1000, DECAY_FRAC 0.325, ENC_RAMP 500).

**Curve, 20k steps:**
- Warmup 0–1k from 4e-5 to 4e-4, constant 1k–13.5k, then 1−sqrt decay 13.5k–20k to 4e-6.
- The decay goes through 2.0e-4 at 15.1k, 1.2e-4 at 16.75k and 5.7e-5 at 18.4k.
- Utonia (×0.3) is frozen until 1k, then ramps to 1.2e-4 by 1.5k.
- Mean LR over the run: 0.76 × peak, against ~0.51 × for the OneCycle of 2470.

**Smoke 2496** (30 steps: warmup 10, ramp 10, decay from step 20):
- The logged LR followed the curve exactly (4e-5 → 4e-4 → 4e-6), and the Utonia ramp was applied.
- 51.4 GiB reserved, against 55.7 for smoke 2488. No errors.

**Run 2497** = 2470's arguments plus the schedule only:
- fp32 image encoder, 2K split, `dl3dv.max_radius_mult=5`, perceptual loss 0.5, MUON_EXTEND=1.
- 2 × H200, 4 scenes per update, 20k steps, 4-day limit.
- `results/041_…_20000_wsd_rcut5`; job `ffgs_041_wsd_rcut5`.
- Compare it with 2470 (OneCycle) at equal steps. Expect 2497 to lag behind 2470 around 10–13k, when 2470's
  LR is already low, then to overtake it during its decay (13.5k–20k).

**Run 2498** = 2497 + `input.image_encoder_bf16=true`:
- On 2 × 3g.71gb slices (`SLICE=1`, `trainer.dist_backend=gloo`: the slices are on different physical GPUs).
- `trainer.cuda_memory_fraction=1.0` (a slice has 69.75 GiB, measured).
- 6-day limit; `results/041_…_20000_wsd_bf16_mig_rcut5`.
- **Memory is borderline:** 2470 (fp32) peaks at 74.3 GiB reserved, with 604 of 1330 logged steps above 66.3; bf16
  saves ~8–12 GiB, giving an estimated peak of 62–66 GiB. The trainer has no OOM handling.
- Also the first test of the bf16 encoder's quality: 2498 vs 2497 differ in the encoder precision and the
  hardware (slices + gloo) only.

A 40k variant (constant until 27k, decay 27k–40k) is the same switch with `NUM_STEPS=40000`; not launched.
Backups: `backups/pre_wsd_20261205/`.

---

## 2026-12-05/06 · all-bf16 model + bf16 image features + dynamic loss scaling (2498 OOM) — run on 2 × 3g.71gb (training)

**Why.** Run 2498 (bf16 encoder on 2 × 3g.71gb, see the WSD entry) ran out of memory at step ~1575. The failing
allocation was 864 MiB = 131072 × 6 × 288 × 4 B, one fusion chunk. Peak memory follows the neck's token count
(occupied 0.32 cells): 25.3k tokens → 64.7 GiB, 17.4k → 60.1 GiB, typical steps 42–47 GiB. The 120-scene smokes
never exceed 11.4k tokens, so they did not show it.

**Flags** (all default off; submit switches in `jobs/ffgsplat_041_submit.sh`):
- `input.image_stream_xattn_bf16` (`XATTN_BF16=1`): the geo_xattn fusion blocks under bf16 autocast.
- `head.neck_bf16` (`NECK_BF16=1`): the neck's blocks under bf16 autocast.
- `backbone.bf16` (`UTO_BF16=1`): Utonia + hypercolumn under autocast. spconv has no bf16, so the sparse
  convs run in **fp16**.
- `input.image_stream_feat_bf16` (`FEAT_BF16=1`): the per-point image features (encoder samples [N, 896] +
  no-view flag, the fusion's image-level chunk inputs, their gradients) stored in bf16 instead of fp32. The
  fusion's query stays fp32; its extra point channel (scale_ref) is rounded to bf16 by the concat (~0.5 %).
  Needs `IMG_BF16=1 XATTN_BF16=1`.
- `trainer.loss_scale` (auto | on | off; auto = on with `backbone.bf16`): dynamic loss scaling, because fp16
  gradients of the sparse convs can underflow. The render loss stays fp32 on detached Gaussian leaves; the
  model backward is seeded with leaf grads × scale (init 65536). After the all-reduce the gradients are unscaled
  and checked (`torch._amp_foreach_non_finite_check_and_unscale_`); inf / nan → update skipped (LR schedule
  advances), scale halved; ×2 after 2000 clean updates. Guards: scale floor `loss_scale_min` 1.0; 100
  consecutive skips (`loss_scale_max_skips`) stop the run. `loss_scale` and `skipped_steps` go to wandb
  (`train/`). Not saved in checkpoints (restarts at 65536 on resume).
- With all flags off the code path is unchanged (independent review).

**Smokes** (30 steps, 1 × 3g.71gb, WSD warmup 10 / ramp 10, Utonia trainable from step 10, perceptual 0.5;
`mem_gib` = per-step peak allocated):

| job | scenes | flags | peak alloc / reserved GiB | max neck tokens | s / step | loss scale / skips |
|---|---|---|---|---|---|---|
| 2504 | 120 | IMG + XATTN + NECK + UTO bf16 | ~42.5 / 43.3 | ~11k | ~5.3 | (none) |
| 2505 | 120 | + FEAT_BF16 + loss scaling | ~32.3 / 33.1 | ~11k | ~5.3 | 65536 / 0 |
| 2506 | 5 worst of 2K | same as 2505 | **50.4 / 51.3** | **60.6k** | 5.6–6.7 | 65536 / 0 |

- 2504 → 2505 at matched steps (same scenes and point counts): −6.3 to −10.2 GiB from FEAT_BF16.
- 2506 uses `data/splits/dl3dv_memtest_worst5.json`: the 5 train scenes with the most 0.32 cells / Utonia
  voxels in the 042 audit (a4e84d38, f0e9cce7, 8f00c4af, e8b9171c, bb98074d). Per-step tokens (up to 60.6k)
  exceeded the audit's full-scene maximum (54.4k), so the audit is not an upper bound; not investigated.
  Peak 50.4 GiB vs 69.75 GiB per slice. 2498 peaked at 64.7 GiB with 25.3k tokens.
- An independent review of the FEAT_BF16 + loss-scaling code (read-only) found no blockers; its should-fix
  items (wandb logging of the scale, skip guards) are applied.
- Untested: the fp16 range of Utonia's sparse convs over a long run (visible as skipped steps in wandb).
  Quality of the bf16 model vs fp32 not measured.

**Run** `ffgs_041_wsd_allbf16_mig_rcut5` = 2498 + `XATTN_BF16 FEAT_BF16 NECK_BF16 UTO_BF16` (loss scaling on):
2K split, `dl3dv.max_radius_mult=5`, WSD 20k, perceptual 0.5, MUON_EXTEND=1, 2 × 3g.71gb (gloo), accum 2,
`cuda_memory_fraction=1.0`, 6-day limit; `results/041_…_20000_wsd_allbf16_mig_rcut5`. Compare with 2497
(fp32, 2 × H200, same schedule): differs in precision and hardware only.

Backups: `backups/pre_xattnbf16_20261205/`, `backups/pre_featbf16_20261205/`, `backups/pre_lossscale_20261205/`,
`backups/pre_lsguard_20261206/`.

---

## Open questions / next

- 040 running as job 2422 (control `convnext` + `geo_xattn` not run).
- 041 (spatial neck, implemented, not run): `sbatch jobs/check_041.slurm`, then
  `MODE=smoke bash jobs/ffgsplat_041_submit.sh`, then the run; each needs a go.
- **Next launch: perceptual loss on** (`PERC_LAMBDA=0.5`, change 11 of 036; see the 2026-11-28 entry).
- ~~Next run: Muon on everything~~ → checked (2370) and on in 037k (2372).
- Plan from 2026-11-30 (not started): diagnostics on 2279 (TTO colour vs geometry, track-colour oracle,
  Utonia receptive field, speed bench), then 120-scene screens of (1) multi-view track aggregation per
  point, (2) model size (fusion blocks, Utonia-small, ConvNeXt stage 3), (3) Utonia grid 0.02 / kNN
  point conv; keep a change at ≥ +0.3 dB unseen.
- 037kb (Utonia-base) running as job 2379 (smoke 2378 passed).
- LR screen on Utonia-small (cheap, slices): main LR 8e-4 and encoders x 0.3, 2–4k steps each, unseen at
  2k / 4k vs 2372 (18.68 / 19.07). Then optionally 64 rendered views.
- DL3DV-2K: script edits + steps 2–7 of `docs/plan_dl3dv_2k3k.md`; cleanup decisions before 3K.
- Scene-cache key: drop `backbone.name` (identical caches per Utonia size).

- Longer-term goal: chunked reconstruction with chunk-relative PE — see
  `docs/chunking_plan.md`.
- drop-path off for 016 → jobs 512 / 513: confirmed as the fix. Final: 512
  = 015, 513 = +0.23 dB. Open: how much of that is drop-path 0 alone (a 015
  at `drop_path=0` baseline was considered and not run); whether 015 itself
  loses something to drop-path in eval mode (not measured).
- All bonsai runs end with train PSNR ≈ eval PSNR + 0.4 (~22.8 vs ~22.4):
  the model **underfits** the training views, it does not overfit. The
  10 dB gap to MCMC (32.8) is capacity / representation (Gaussian count and
  placement, SH 1), not generalization. The old run with MCMC means as input
  reached 28.75, pointing at point placement / coverage.
- Untried option: `input.pos_norm=layer` (LayerNorm over the PE channels).
- The RoMa MLP's output is unnormalized (no norm after its last Linear); its
  range during training has not been measured.
- LitePT is not deterministic run to run for identical inputs: every point
  changes between two forwards, also points alone in their voxel (029), so not
  duplicate points per voxel. Likely `GridPooling(shuffle_orders=True)`
  reshuffling the attention orders on every forward, eval included — not
  verified (check: same forward with `shuffle_orders=False`).
