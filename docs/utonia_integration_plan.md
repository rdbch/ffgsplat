# Utonia in the ffgsplat pipeline — integration plan

Written 2026-11-19. Status: **plan only**, nothing below is trained yet. Measured facts are marked
(measured); everything else is a proposal or an assumption to check.

## Why

031 at 70k steps: eval_seen PSNR keeps rising (21.1 → 22.2), eval_unseen drifts down (19.15 → 18.79).
The model fits its 120 training scenes but does not learn geometry that transfers. A point encoder
pretrained on many scenes is the most direct lever on that.

[Utonia](https://pointcept.github.io/Utonia/) (Pointcept, ICML 2026) is a self-supervised PTv3 encoder
(successor of Sonata / Concerto) trained jointly on indoor, outdoor, object and **video-lifted** point
clouds, robust to missing colour / normals. Video-lifted clouds are the closest thing to our EDGS points.
Weights are CC-BY-NC 4.0 (research only; matters for anything industry-facing).

## What we know (measured, scene 07d9f972, 3.08M clean points, 2g.35gb slice)

| | value |
|---|---|
| install | runs next to torch 2.11.0+cu128 with no change to the venv: spconv 2.3.8 in `$WORK/.venvs/sonata_extra` (`--target --no-deps`), `torch_scatter` replaced by a shim (`GitHub/sonata_ffgs/shim`), repo in `GitHub/Utonia` |
| model | 137M parameters (our LitePT is far smaller), encoder only, 5 stages, RoPE |
| input | `coord`, `color` (0–255), `normal`; grid 0.01; z-up; video-demo convention: scene height scaled to 3 units |
| output | 1224 numbers per point = stages 3 + 4 + 5 concatenated; constant inside a stage-3 cell (4 × the grid = 0.04 scaled units) |
| cost | 3.08M points → 2.45M voxels, 5.7 s per forward, 12.5 GiB peak (inference, fp32 features kept at stage 3) |
| PCA | 32 components keep 79 % of the variance (3 keep 39 %) |

Scripts: `GitHub/sonata_ffgs/{test_ptv3.py, ptv3_features.py}`, jobs `jobs/ptv3_feat_test.slurm`,
`jobs/ptv3_features.slurm`; viewer `viewers/sonata_pca` (Sonata / Utonia switch, PCA and similarity).

## Open questions to settle first (cheap, no training)

1. **Scene scale.** Utonia has no metric input from us; the video demo normalizes height to 3. For
   unbounded scenes with tall / far background this shrinks the scene and coarsens the features.
   Check: features at 2–3 scales (height → 3, r95 of the cameras → fixed, our training frame × k) in the
   viewer on 2 bounded + 2 unbounded scenes; pick one rule for all scenes.
2. **What the features separate on our data.** Similarity mode in the viewer on the 23 eval scenes:
   do surfaces / objects / vegetation / floaters group, also in unbounded scenes?
3. **Normals.** We estimate them (16-NN PCA, oriented to the nearest camera, 15 s / scene on CPU).
   Utonia supports zero normals: compare features with / without (cosine similarity per point). If close,
   drop the normals (simpler, and no CPU step in an online variant).
4. **Sky sphere.** Sky points are fake geometry. Default: do not give them to Utonia; their Utonia
   feature = zeros (the sky flag already tells the model).
5. **Full cloud vs the forward's subset.** Features of the full clean cloud (3M) vs of a 1M random
   subset: how different are they for the same points? Decides whether precomputing on the full cloud is
   valid for training on subsets (it is how RoMa features are used today, but those are per point).
6. **Resolution.** Stage-3 cells are ~4 voxels wide: the features say *what* a region is, not where the
   surface is inside it. Optionally concatenate stages 1–2 as well (`range(4)` upcast: finer, wider).

## Three ways to integrate (increasing cost)

### Level 1 — frozen, precomputed, as one more input block (start here)

Utonia runs once per scene offline; its features become a per-point block next to RoMa.

- **Precompute** (`ptv3_features.py`, extended): per scene, full clean cloud → Utonia → stage-3 features
  → **one shared PCA basis for all scenes** (fit once on a sample of training-scene cells, stored like
  `pca/dl3dv140_native_s7_basis.npz`) → 32 (try 16 / 64) components per point, fp16, row-aligned with the
  loaded points (same count + checksum check as `knn.npz`). ~200 MB per scene at 32 dims → ~27 GB for 133
  scenes. ~1 min per scene on a 2g slice → all scenes in ~10 min with 12 shards.
- **Loader**: new feature block `utonia` in `data/edgs_points.py` (`FEATURE_BLOCKS`, standardized by its
  global std like the RoMa blocks), loaded from `dl3dv.utonia_dir`; `input.features=[rgb,roma1,…,utonia]`.
  It travels through sampling / culling like every other feature column; sky rows get zeros.
- **Model**: nothing new — the block goes through the existing feature MLP (its input width grows).
- **Augmentation**: the features were computed un-augmented; our augmentation (rotation ≤ tilt, scale
  0.9–1.1, mirror) changes the cloud slightly but not what a region *is*, so the mismatch is small.
- **Cost in training**: none (a few more input channels). No new dependency in the training job.

Screen (small split, 20k steps, one 3g slice each, against run A of 032):
`A` baseline · `U1` = A + utonia block · `U2` = U1 without the RoMa blocks (does Utonia replace or add?).
Decision gate: eval_unseen PSNR / LPIPS at 20k. If U1 ≥ A + ~0.2 dB → Level 2; if flat → stop here or
revisit scale / stages (open questions 1 and 6).

### Level 2 — frozen Utonia inside the forward (online)

Same features, but computed on the forward's own points (the 1M / 1.25M subset, augmented), so they are
consistent with what LitePT sees and need no storage.

- Utonia (frozen, `torch.no_grad`, bf16 if it tolerates it) runs on the subset before LitePT; its
  stage-3 features are gathered to the points and enter either as input (as Level 1) or **at the matching
  LitePT stage** (project + add at the encoder stage with the same cell size — features of 4-voxel cells
  belong at stage 3, not at the input).
- Needs spconv / the shim in the training environment (`PYTHONPATH`, no venv change) and the coordinate
  mapping training frame → Utonia frame per scene (rotation to z-up + the scale rule from question 1).
- Cost: + one Utonia forward per micro-batch. Measured 5.7 s for 3M points on a 2g slice; expect ~1–1.5 s
  for 1M on a full H200 vs our 2.1 s step with 2 micro-batches → roughly **2× slower steps**, + ~10 GiB.
  That is the price to weigh against Level 1's result.
- Only worth it if Level 1 helps *and* question 5 shows subset features differ from full-cloud ones.

### Level 3 — Utonia as (part of) the backbone, fine-tuned

- **3a. Replace LitePT's encoder** by Utonia's PTv3 encoder (pretrained), keep our decoder + GS head +
  skip. Input stem: Utonia's takes 9 channels (coord, colour, normal); our RoMa features enter through a
  zero-initialized side projection added after the stem (as our PE `embed` path) so the pretrained
  function is intact at step 0.
- **3b. Fine-tuning recipe**: frozen for the first k steps (decoder / head warm up), then unfreeze with a
  lower LR (0.1 ×) and layer-wise decay, or LoRA on the attention (cheap, keeps the pretrained features).
  Muon grouping must be redone for the PTv3 linears.
- **Cost**: 137M parameters with gradients on 1M+ points and 32 views. Memory and step time are unknown
  and likely several times ours → measure first (memory test as jobs 1742–1745) before any run; may need
  fewer points per forward, bf16, or gradient checkpointing (`grad_checkpoint` exists for LitePT blocks).
- Grid mismatch: Utonia expects 0.01 in *its* scaled frame; our frame uses 0.01 at r95 = 3.56. The
  scale rule (question 1) fixes the ratio; with height → 3 the two are of the same order.
- Gate: only if Level 1 / 2 show a clear unseen gain that a frozen encoder cannot fully deliver.

## Order of work

1. Viewer check on the 23 eval scenes (running now) + open questions 1–5 → fix the scale rule, normals
   yes / no, sky = zeros. (hours, slices only)
2. Shared PCA basis + precompute for the 23 small-split scenes → runs `U1`, `U2` vs `A` (20k steps,
   3g slices, ~18 h each).
3. If positive: precompute all 133 scenes, add the block to the full config after 032's changes are
   judged (one change at a time in the living config).
4. Level 2 memory / speed test, then Level 3 memory test — only after step 3 is positive.

## Risks

- Domain: features may be weak on far, sparse, noisy unbounded regions — exactly where unseen PSNR is
  worst (029). Check in the viewer before training.
- Coarse features (4-voxel cells) may help *what* but not *where*: the gain could show in LPIPS / colour
  consistency rather than PSNR.
- Per-scene scale normalization that depends on the point cloud (height) changes if the cleaning or the
  subset changes → compute it from the cameras / COLMAP points instead (as `target_radius` does).
- License: CC-BY-NC weights.
