# Sonata as the point backbone — integration plan

Written 2026-11-21. Status: **plan only**, nothing below is trained. Facts marked (measured) come
from our own runs; everything else is a proposal or an assumption to check.

Goal: replace LitePT by the pretrained Sonata encoder (PTv3) as the backbone of the Gaussian
predictor, with our per-point features (RoMa blocks, sky flag, spacing) entering at the stem.
Motivation as in `utonia_integration_plan.md`: 031 fits its training scenes (eval_seen 21.1 → 22.2
dB at 70k) while eval_unseen drifts down (19.15 → 18.79); a backbone pretrained on many scenes is
the most direct lever on transfer.

## What Sonata is (measured unless noted)

| | Sonata | Utonia | our LitePT |
|---|---|---|---|
| parameters | 108.5M | 137.3M | 11.2M (run log of 1789) |
| voxel size | 0.02 | 0.01 | 0.01 |
| voxels, scene 07d9f972 (3.08M points, frame × 1.0 / × 1.59 for Utonia) | 613k | 2.45M | — |
| forward, inference, 2g.35gb | 0.5 s | 5.7 s | — |
| peak memory, inference | 6.6 GB | 12.5 GB | — |
| features out | 1088 (stages 3 + 4 + 5) | 1224 | — |
| positional encoding | sparse-conv only (no RoPE) | RoPE on continuous coordinates | ours |
| pretraining data (from the papers, not checked by us) | mostly indoor scans | indoor, outdoor, objects, video-lifted | — |
| weights | CC-BY-NC 4.0 | CC-BY-NC 4.0 | — |

**Sonata is not thin in parameters** (20 % fewer than Utonia, ~10 × our LitePT). It is cheap to
run because it works at voxel 0.02: 4 × fewer voxels than Utonia on this scene, ~10 × faster.
A smaller checkpoint `sonata_small` exists; not loaded yet, size unknown.

Architecture (from `GitHub/sonata/sonata/model.py`): stem `Linear(9 → 48)` on
`[coord, color, normal]`; 5 encoder stages, depths (3, 3, 3, 12, 3), channels
(48, 96, 192, 384, 512), stride 2 between stages (cells 0.02 → 0.32); attention over serialized
patches of 1024 points (flash-attn). **Encoder only**: no pretrained decoder. The class can build a
decoder (`enc_mode=False`), randomly initialized. Default `drop_path` 0.3.

Install: runs beside torch 2.11.0+cu128 with no change to the venv (spconv 2.3.8 in
`$WORK/.venvs/sonata_extra`, `torch_scatter` shim in `GitHub/sonata_ffgs/shim`).

## Design

One wrapper for the PTv3 family, so Sonata / `sonata_small` / Utonia are interchangeable:
`models/ptv3_gs_model.py`, selected by `model.backbone = litept | sonata | sonata_small | utonia…`
(default `litept`, nothing changes for existing configs). Same output contract as
`LitePtGSModel` (per-point features → GS head, offset head, skip), so trainer, losses, logging
and the 032 scale reference stay as they are.

1. **Frame for the backbone.** Raw coordinates are a stem input, so the frame matters:
   rotate so the mean camera up is +z; shift so xy is centred and the floor is at z = 0
   (computed from scene points with robust percentiles, sky excluded); multiply by
   `model.backbone_scale`. Our augmentation is applied before this, as today.
2. **Stem.** Pretrained `Linear(9 → 48)` on `[coord, color, normal]`. Our features go through
   the existing feature MLP into a `Linear(F → 48)` with **zero-initialized weights**, added
   after the stem. At step 0 the encoder sees exactly its pretrained input; the RoMa path
   opens during training.
3. **Normals.** Sonata was trained with normals. Precompute per scene (16-NN PCA, oriented to
   the nearest camera, ~18 s CPU, measured), stored row-aligned like `knn.npz`; rotated with
   the augmentation. Alternative: zeros — only if check C2 shows the features survive it.
4. **Points and voxels.** Sonata runs on one entry per voxel. Points sharing a voxel are
   pooled (mean) after the stem, the encoder / decoder run per voxel, the result is gathered
   back to the points, and the per-point skip gives each point its own Gaussian. To verify
   first: how `LitePtGSModel` treats several points in one voxel today, and do the same.
5. **Decoder.** New, randomly initialized: the PTv3 class's own decoder (4 up stages back to
   48–64 channels at the input voxels). The GS and offset heads and the input → head skip are
   unchanged.
6. **Sky sphere.** Default: as today (sky points go through the backbone), with the centring
   of step 1 computed without them. Alternative if they hurt: bypass the backbone for sky
   rows (small MLP on their features).

### Scale (`model.backbone_scale`) — the main open parameter

Sonata's voxel is fixed at 0.02; ours is 0.01 in the training frame (COLMAP r95 = 3.56).

| `backbone_scale` | Sonata voxel in our frame | consequence |
|---|---|---|
| 1.0 | 0.02 | 2 × coarser than LitePT now; ~5 points per voxel on the full cloud (measured: 3.08M → 613k); cheapest |
| 2.0 | 0.01 | same voxels as LitePT today; scene "radius" 7.1 in Sonata's units; ~4 × the voxels of 1.0 |

Sonata has no RoPE, so scale reaches it through the voxel grid and the raw-coordinate input
only. Decide by checks C1 and C3, later replaced by the pixel-footprint rule of the granularity
calibration (one voxel = κ pixels at the median point) once that exists.

### Training recipe

- **Parameter groups.** Pretrained encoder + stem: AdamW, peak LR 0.1 × ours, layer-wise decay
  (deeper stages lower). New parts (feature projection, decoder, heads): as today. Muon on the
  pretrained weights is untested → not in the first runs.
- **Schedule.** Encoder frozen for the first ~2k steps (decoder / heads settle), then unfrozen.
- **Regularization.** `drop_path` 0.1 (class default 0.3 is for pretraining-scale data; ours
  to tune). bf16 autocast as today; `grad_checkpoint` per block if memory requires.
- **Environment.** `PYTHONPATH` gains `sonata_extra : shim : GitHub/sonata`; no venv change.

## Checks before any training (cheap, slices only)

| | check | decides |
|---|---|---|
| C1 | memory and step time **with gradients** on one real training forward (1M / 1.25M points, 32 cluster views): `sonata`, `sonata_small`, LitePT as reference; `backbone_scale` 1 and 2; frozen and trainable | which variant / scale fits a 3g.71gb slice (screens) and an H200 (full run) |
| C2 | features with estimated normals vs zero normals (cosine similarity per voxel) | whether the normals precompute is needed |
| C3 | features at `backbone_scale` 1 / 1.4 / 2 / 2.8 on 2 bounded + 2 unbounded scenes: stability under ± 10 % rescale, voxel count, look in the viewer | the scale |
| C4 | wrapper at step 0 against the official forward on the same input (max abs difference of the encoder output) | that the pretrained function is intact |

## Screens (small split, 20k steps, one 3g.71gb slice each, against run A of 032)

| run | backbone | purpose |
|---|---|---|
| A | LitePT (existing, job 1789) | reference |
| S-scratch | Sonata architecture, random init | separates architecture / size from pretraining |
| S-frozen | Sonata encoder frozen, decoder + heads trained | what the pretrained features give as they are |
| S-ft | Sonata fine-tuned (recipe above) | the intended configuration |

Gate: eval_unseen PSNR / LPIPS at 20k. S-ft ≥ A + ~0.2 dB → full run. S-ft ≈ S-scratch → the
pretraining does not transfer to our data; try Utonia through the same wrapper (broader
pretraining data) before dropping the idea.

Caveat: the small split has 10 training scenes; a 108M-parameter backbone can fit them easily.
The screens compare unseen quality at equal steps; the seen / unseen gap is expected to widen
and is not the criterion.

## Order of work

1. C1 (memory / speed) — it decides the variant and the scale range; a few minutes per case.
2. C2, C3 (frozen features) — one short job, 4 scenes.
3. Wrapper + C4; flags default-off.
4. Normals precompute for the 23 small-split scenes (CPU, with the kNN file).
5. Screens S-scratch / S-frozen / S-ft against A.
6. If positive: normals + kNN for all 133 scenes, a change in the living config, full run.

## Fallback (no backbone change)

Frozen Sonata features as one more input block (stage 3–5 features → shared PCA basis → 32
channels per point, precomputed), exactly Level 1 of `utonia_integration_plan.md`. Zero cost in
training; the feature files for the 23 eval scenes already exist
(`GitHub/sonata_ffgs/out/<scene8>_sonata.npz`, per-scene PCA — a shared basis is still needed).

## Risks

- **Domain.** Pretraining is mostly indoor scans (per the paper); half of our scenes are
  unbounded outdoor. S-frozen vs S-scratch shows quickly whether the features carry over.
- **Granularity.** At 0.02 with stride 2, the deepest cells are 0.32 wide; fine structure
  depends on the new decoder and the skip. `backbone_scale` 2 trades cost for it.
- **Cost.** ~10 × our parameter count; step time and memory with gradients are unknown until C1.
- **License.** CC-BY-NC weights: research only.
