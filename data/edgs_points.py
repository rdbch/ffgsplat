"""EDGS point clouds (+ per-point RoMa features) as the model's input points.

Reads an `edgs_extract_ref.py` output folder (submodules/EDGS):

    <dir>/point_cloud/iteration_0/point_cloud.ply   EDGS init, raw COLMAP coordinates
    <dir>/features.npz       feat (N, D) f16, ref_cam (N,), ref_uv (N, 2), valid (N,)
    <dir>/features_meta.json block column spans, camera names, ...

Row i of `features.npz` is row i of the PLY.
"""

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from plyfile import PlyData

from .normalize import transform_points

SH_C0 = 0.28209479177387814
FEATURE_BLOCKS = ("roma1", "roma2", "roma4", "roma16")


@dataclass
class InputConfig:
    """What the model gets as input points and per-point features. The defaults
    reproduce the original setup (MCMC reference Gaussians' means + base RGB)."""

    # "mcmc": means/colours of the reference checkpoint (`data.parser.gaussian_ckpt_path`
    # / `data.gaussian_ckpt_template`). "edgs": EDGS points from `edgs_dir`.
    source: str = "mcmc"
    # EDGS output folder; `{scene}` is replaced by the scene name.
    edgs_dir: str = "/projects/hpc/radub/experiments/edgs_feat/{scene}"
    # Per-point input features: "rgb" (base colour, 3 ch) and, with source="edgs",
    # any of the RoMa feature blocks roma1 / roma2 / roma4 / roma16 (DINOv2).
    features: List[str] = field(default_factory=lambda: ["rgb"])
    # Fixed random subset of this many points (after dropping invalid ones and
    # before the outlier filter); None = all.
    max_points: Optional[int] = None
    # Per-scene `max_points` (multi-scene runs), e.g. {bicycle: 1500000}.
    scene_max_points: Dict[str, int] = field(default_factory=dict)
    # Drop EDGS points that failed the reprojection test (zero opacity in the PLY).
    drop_invalid: bool = True
    # Sky points (rows with `is_sky` in features.npz, from `edgs_extract_ref.py
    # --sky`). False: dropped, so scenes with and without them load the same points.
    # True: all of them are kept on top of the scene points (`max_points` and the
    # feature standardization use the scene points only, so the scene rows are the
    # same as with False), and the model gets them as sky (see `core.trainer`).
    sky: bool = False
    # With `head.scale_ref="knn"` (DL3DV): also give the model each point's
    # reference scale as one more input channel, log(s_ref / trainer.point_grid_size)
    # (~ -2..2; s_ref after the subset and augmentation factors), placed just
    # before the sky flag (which stays the last channel); it goes through the
    # feature MLP with the image features.
    scale_ref_feature: bool = False
    # What LitePT gets as input (033). "default": [rgb | feature MLP(image features,
    # sky flag) | PE]. "utonia": only what Utonia's stem takes, [xyz | rgb | normal]
    # (9 ch): xyz = the (augmented) coordinates shifted so the forward's scene points
    # are centred in x / y with the floor (1st percentile of z) at 0 (Utonia's
    # CenterShift, z-up training frame); the image features and the sky flag skip the
    # backbone and go through their own MLP (`image_stream_dim`) into the head,
    # concatenated with the backbone's output (`head.fusion_norm`). Needs
    # pos_encoding none, rgb in `features`, head.skip concat, no scale_ref_feature.
    backbone_input: str = "default"
    # Normals for backbone_input="utonia": "zeros" (as Utonia for missing normals) or
    # "pca" (precomputed per point, `dl3dv.normals_dir`, scripts/033_normals.py;
    # rotated with the augmentation).
    normals: str = "zeros"
    # backbone_input="utonia": width and number of Linear layers of the image-stream
    # MLP (image features + sky flag -> image_stream_dim, GELU between layers).
    image_stream_dim: int = 128
    image_stream_layers: int = 2
    # Width of the image MLP's last layer (None = image_stream_dim): lets a wide image
    # MLP end at the point stream's width, so both streams enter the head balanced.
    image_stream_out: Optional[int] = None
    # backbone_input="utonia": what the image stream gets besides the `features` blocks
    # and the sky flag (034). "none": nothing more. "convnext": features computed live
    # from each point's EDGS reference view (models/image_encoder.py, DINOv3 ConvNeXt-T
    # stages 1-2 + RGB, 291 ch, sampled at ref_uv) + a 'no view' flag (1 ch: the point's
    # reference view is one of the step's target views, so its image features are zeroed;
    # no leak of target pixels). Views come from `image_pkg_dir` (JPEG packages,
    # jobs/dl3dv_convert/convert_scene.py; frame order = the parser's).
    image_source: str = "none"
    image_pkg_dir: Optional[str] = None
    image_encoder_weights: str = "/projects/hpc/radub/cache_dir/dinov3/convnext_tiny/model.safetensors"
    image_encoder_pretrained: bool = True
    # LR of the ConvNeXt = optimizer LR x this (AdamW group of its own); frozen for the
    # first `image_encoder_freeze_steps` steps.
    image_encoder_lr_mult: float = 0.1
    image_encoder_freeze_steps: int = 1000
    # Views per encoder chunk (each chunk is one gradient checkpoint).
    image_encoder_chunk: int = 16
    # Speed options of the image encoder (defaults = the behaviour before):
    # gradient checkpoint per chunk (recomputes the chunk's forward in backward; off = faster, more memory),
    # channels_last memory format, torch.compile of the two stages, and `image_encoder_every`: the
    # stages get gradients only every this many steps (the per-point LayerNorms train every step).
    image_encoder_checkpoint: bool = True
    image_encoder_channels_last: bool = False
    # EXPERIMENTAL with the plain encoder: NaN encoder gradients in training with bf16 + compile (smokes
    # 2494 / 2495, 2026-12-05; not reproduced on random inputs). Do not use for runs.
    image_encoder_compile: bool = False
    # (plain encoder only) its conv chain in bf16: convs under bf16 autocast, LayerNorms kept in bf16,
    # samples interpolated and map gradients accumulated in fp32; weights / optimizer stay fp32. Rest of
    # the model unaffected (unlike trainer.amp). No new weights: checkpoints load either way.
    image_encoder_bf16: bool = False
    image_encoder_every: int = 1
    # < 1: ConvNeXt runs on the reference views downscaled by this factor (cost ~ factor^2; RGB still
    # sampled at full resolution). Changes the image features (coarser), unlike the options above.
    image_encoder_input_scale: float = 1.0
    # (038) Full-resolution level: a small stride-1 conv stem on the view (`_depth` conv3x3, `_ch`
    # channels, no decoder), sampled at the point's exact pixel and concatenated after the stage
    # features (before the no-view flag). Off = the model before (same weights / checkpoints).
    image_encoder_fullres: bool = False
    image_encoder_fullres_ch: int = 32
    image_encoder_fullres_depth: int = 2
    # Per-point LayerNorm of the stem's channels (gain init 0); off = raw, last conv zero-init.
    image_encoder_fullres_norm: bool = True
    # (040) Image encoder network (with image_source=convnext, i.e. live features from the reference views).
    # "convnext": DINOv3 ConvNeXt-T stages 1-2 (+ optional 038 stem), the model before. "plain": one chain
    # of 3x3 convs from scratch (models/image_encoder.py PlainImageEncoder), level k at stride 2^k with
    # `image_encoder_plain_channels[k]` channels; per point the raw samples of every level (no RGB, no
    # frozen phase: image_encoder_freeze_steps / _every / _lr_mult / _pretrained / _weights unused; trains
    # in the main optimizer groups). Not combinable with image_encoder_fullres or _input_scale.
    image_encoder_arch: str = "convnext"
    image_encoder_plain_channels: List[int] = field(default_factory=lambda: [32, 64, 96, 192, 256, 256])
    # (040) How the image stream turns the per-point encoder features into its output (width
    # image_stream_out). "concat": image MLP on [features | encoder channels | no-view flag] (the model
    # before). "geo_xattn": geometry -> image cross-attention over the encoder's levels
    # (models/image_fusion.py): one token per level (LN + Linear to _dim + level embedding), the query from
    # the point stream (Utonia + skip), `_layers` pre-norm cross-attention + MLP (x _mlp_ratio) blocks with
    # `_heads` heads, optional `_self_layers` self-attention blocks over the tokens first; points without
    # a view get a learned vector. Runs over the points in chunks of `_chunk`, each a gradient checkpoint
    # (`_checkpoint`). image_stream_dim / _layers are unused with it.
    image_stream_fusion: str = "concat"
    image_stream_xattn_dim: int = 256
    image_stream_xattn_heads: int = 8
    image_stream_xattn_layers: int = 2
    image_stream_xattn_mlp_ratio: int = 2
    image_stream_xattn_self_layers: int = 0
    image_stream_xattn_chunk: int = 131072
    # (2026-12-05) The geo_xattn fusion's blocks (`LevelCrossAttention._run`) under bf16 autocast: Linear /
    # einsum in bf16, LayerNorm / softmax fp32 (autocast's rules); weights, optimizer and the fused output stay fp32.
    image_stream_xattn_bf16: bool = False
    # (2026-12-05) The per-point image features in bf16 instead of fp32: the plain encoder's samples
    # [N, sum(levels)] (+ no-view flag), the fusion's per-chunk image-level inputs and their gradients.
    # The fusion's query stays fp32 (its extra point channels, e.g. scale_ref, are rounded to bf16 by the
    # concat). Needs image_encoder_bf16 + image_stream_xattn_bf16 (that compute is bf16 already).
    image_stream_feat_bf16: bool = False
    image_stream_xattn_checkpoint: bool = True
    # Seed of the `max_points` subset (independent of the training RNG).
    seed: int = 0
    # How the `max_points` subset of the scene points is drawn: "random" (uniform) or
    # "complexity" (features.npz's `complexity`, from `edgs_extract_ref.py
    # --complexity_dir`): `subset_random_frac` of it uniform, the rest without
    # replacement with weights exp(complexity_beta * rho), rho = the complexity
    # clipped to its [complexity_clip, 100 - complexity_clip] percentiles over the
    # scene's points, then min-max normalized to [0, 1] (KoalaGS's weighting + the
    # clip: delentropy saturates at 5.0 with 32 x 32 windows and a few ~0 outliers
    # would squeeze everything else into rho ~ 0.9-1). Sky points are never subsampled.
    # "quantile": the complexity becomes its rank q in [0, 1] over the scene points;
    # first a floor: in each of `complexity_bins` equal-width bins over [min, max]
    # complexity, the min(complexity_floor, available) points with the highest keys
    # beta * q + Gumbel; then of the rest of the budget, `subset_random_frac` uniform and
    # the others the largest keys among the remaining points (= drawing without replacement
    # with probability ~ exp(complexity_beta * q)). If the floors alone exceed the budget,
    # the floors win (more points than `max_points`).
    subset: str = "random"
    subset_random_frac: float = 0.2
    complexity_beta: float = 1.0
    complexity_clip: float = 1.0
    complexity_bins: int = 50
    complexity_floor: int = 100
    # Feature blocks go through an MLP before LitePT: standardize -> Linear(D, dim)
    # -> GELU -> ... -> Linear(dim, dim), concatenated with rgb. Number of Linear layers.
    feature_mlp_dim: int = 64
    feature_mlp_layers: int = 2
    # Positional encoding of the input points (`models/pos_encoding.py`):
    # "none" | "fourier". p = coord / r, centered at the scene origin (needs
    # `data.parser.normalize`), with one divider r for all axes: the
    # `pos_percentile`-th percentile of the points' distances to the origin,
    # computed after augmentation. Encoded as sin / cos(2^k pi p), k < pos_freqs,
    # plus p itself if `pos_include_raw`.
    pos_encoding: str = "none"
    pos_freqs: int = 4
    pos_percentile: float = 95.0
    pos_include_raw: bool = True
    # Where it enters the model: "input" (concatenated after the feature MLP,
    # widens LitePT's in_channels), "embed" (added after LitePT's stem through a
    # zero-initialized linear) or "both".
    pos_inject: str = "input"
    # "layer": per-point LayerNorm over the PE channels before they enter the model
    # (bounds the raw-p tail); "none": as computed.
    pos_norm: str = "none"
    # Radial clamp of the tail: points farther than this percentile of the
    # distances (after augmentation) are projected onto that sphere before
    # encoding (p and sin / cos bounded by r_c / r). 0 = off.
    pos_clamp_percentile: float = 0.0
    # The PE divider r: "percentile" (`pos_percentile` of the distances, above) or
    # "sigma": |mu| + pos_sigma_k * sigma of one Gaussian fitted to the scene points
    # (mean mu, sigma = sqrt(tr(Sigma) / 3), sky points excluded), computed once per
    # scene in the training frame: the farthest distance from the origin of the
    # sphere at pos_sigma_k sigma around mu. With pos_sigma_k = the sky's sigma_k,
    # every point incl. the sky has |p| <= 1; the same r with or without `sky`.
    pos_radius: str = "percentile"
    pos_sigma_k: float = 4.0
    # Where mu / sigma for `pos_radius="sigma"` come from: "points" = mean / std of the
    # valid scene points (above); "sky" = the sky sphere stored by the extraction
    # (features_meta.json "sky": centre, sigma; e.g. --sky_sigma_mode mad), moved into
    # the training frame, so the PE sphere is exactly the sky sphere (with pos_sigma_k
    # = its sigma_k) however it was estimated.
    sigma_from: str = "points"
    # Point clean-up mask (scripts/da3_point_check.py): directory with point_check.npz,
    # "{scene}" filled with the scene id, e.g. $WORK/experiments/edgs_da3_check_t08-16/{scene}.
    # Its `keep` (row-aligned with features.npz) removes scene rows before the subset is
    # drawn and from the points mu / sigma come from; sky rows are untouched. None = off.
    point_mask_dir: Optional[str] = None
    # Alignment check: fail if the median distance (pixels) between the projected
    # EDGS points and the pixels they were triangulated from exceeds this.
    max_align_error_px: float = 3.0


def validate_input_config(cfg: InputConfig) -> None:
    if cfg.backbone_input not in ("default", "utonia"):
        raise ValueError(f"input.backbone_input must be default or utonia, got {cfg.backbone_input!r}")
    if cfg.normals not in ("zeros", "pca"):
        raise ValueError(f"input.normals must be zeros or pca, got {cfg.normals!r}")
    if cfg.backbone_input == "utonia":
        if cfg.pos_encoding != "none":
            raise ValueError("input.backbone_input=utonia takes no PE: set input.pos_encoding=none")
        if "rgb" not in cfg.features:
            raise ValueError("input.backbone_input=utonia needs rgb in input.features")
        # input.scale_ref_feature: supported since 036 (the channel goes to the image stream,
        # before the sky flag; see Trainer._forward_backward / eval_scene).
    if cfg.source not in ("mcmc", "edgs"):
        raise ValueError(f"input.source must be 'mcmc' or 'edgs', got {cfg.source!r}")
    unknown = set(cfg.features) - {"rgb", *FEATURE_BLOCKS}
    if unknown:
        raise ValueError(f"input.features: unknown {sorted(unknown)}; valid: rgb, {', '.join(FEATURE_BLOCKS)}")
    if not cfg.features:
        raise ValueError("input.features is empty")
    if cfg.source == "mcmc" and list(cfg.features) != ["rgb"]:
        raise ValueError("input.source=mcmc only provides features=[rgb]")
    if cfg.pos_encoding not in ("none", "fourier"):
        raise ValueError(f"input.pos_encoding must be 'none' or 'fourier', got {cfg.pos_encoding!r}")
    if cfg.pos_clamp_percentile and not cfg.pos_percentile <= cfg.pos_clamp_percentile <= 100:
        raise ValueError(f"input.pos_clamp_percentile must be 0 (off) or in [pos_percentile, 100], "
                         f"got {cfg.pos_clamp_percentile}")
    if cfg.pos_norm not in ("none", "layer"):
        raise ValueError(f"input.pos_norm must be 'none' or 'layer', got {cfg.pos_norm!r}")
    if cfg.pos_inject not in ("input", "embed", "both"):
        raise ValueError(f"input.pos_inject must be 'input', 'embed' or 'both', got {cfg.pos_inject!r}")
    if cfg.pos_encoding != "none" and not (cfg.pos_freqs >= 1 and 0 < cfg.pos_percentile <= 100):
        raise ValueError(f"input.pos_freqs must be >= 1 and pos_percentile in (0, 100], "
                         f"got {cfg.pos_freqs}, {cfg.pos_percentile}")


def complexity_subset(complexity: np.ndarray, n: int, random_frac: float, beta: float,
                      rng: np.random.Generator, clip: float = 0.0) -> np.ndarray:
    """Sorted indices of `n` of the rows of `complexity`: n - round(random_frac * n) drawn
    without replacement with weights exp(beta * rho) (rho = complexity clipped to its
    [clip, 100 - clip] percentiles, then min-max normalized; Gumbel top-k), then the rest
    uniformly from the rows not drawn yet."""
    c = complexity.astype(np.float64)
    if clip > 0:
        c = np.clip(c, *np.percentile(c, [clip, 100.0 - clip]))
    rho = (c - c.min()) / (c.max() - c.min() + 1e-12)
    n_weighted = n - int(round(random_frac * n))
    keys = beta * rho + rng.gumbel(size=len(c))             # log weight + Gumbel noise
    weighted = np.argpartition(-keys, n_weighted - 1)[:n_weighted] if n_weighted > 0 else np.empty(0, int)
    rest = np.setdiff1d(np.arange(len(c)), weighted, assume_unique=True)
    uniform = rng.choice(rest, size=n - n_weighted, replace=False)
    return np.sort(np.concatenate([weighted, uniform]))


def quantile_subset(complexity: np.ndarray, n: int, random_frac: float, beta: float, bins: int,
                    floor: int, rng: np.random.Generator) -> np.ndarray:
    """Sorted indices of the rows of `complexity` chosen by the quantile rule (see
    InputConfig.subset): rank q, keys beta * q + Gumbel, a floor of the top-key points per
    equal-width complexity bin, then (1 - random_frac) of the remaining budget by largest key
    and random_frac uniformly among the rest."""
    c = complexity.astype(np.float64)
    m = len(c)
    q = np.empty(m)
    q[np.argsort(c, kind="stable")] = np.arange(m) / max(1, m - 1)
    keys = beta * q + rng.gumbel(size=m)
    lo, hi = c.min(), c.max()
    b = np.minimum(((c - lo) / (max(hi - lo, 1e-12) / bins)).astype(np.int64), bins - 1)
    # Floor: rank within the bin by descending key, keep the first `floor`.
    order = np.lexsort((-keys, b))
    first = np.searchsorted(b[order], np.arange(bins))
    within = np.arange(m) - first[b[order]]
    floor_rows = order[within < floor]
    free = np.ones(m, dtype=bool)
    free[floor_rows] = False
    rem = max(0, n - len(floor_rows))
    n_weighted = rem - int(round(random_frac * rem))
    free_rows = np.flatnonzero(free)
    weighted = (free_rows[np.argpartition(-keys[free_rows], n_weighted - 1)[:n_weighted]]
                if n_weighted > 0 else np.empty(0, np.int64))
    free[weighted] = False
    rest = np.flatnonzero(free)
    uniform = rng.choice(rest, size=min(rem - n_weighted, len(rest)), replace=False)
    return np.sort(np.concatenate([floor_rows, weighted, uniform]))


def feature_layout(cfg: InputConfig) -> Tuple[int, List[str]]:
    """(number of direct channels = 3 if rgb else 0, feature blocks in input order)."""
    return (3 if "rgb" in cfg.features else 0), [b for b in FEATURE_BLOCKS if b in cfg.features]


def _project(points, camtoworld, K):
    """World points [N, 3] -> pixel coords [N, 2] and depth [N] (OpenCV camera)."""
    w2c = np.linalg.inv(camtoworld)
    cam = points @ w2c[:3, :3].T + w2c[:3, 3]
    pix = cam @ K.T
    return pix[:, :2] / pix[:, 2:3], cam[:, 2]


def load_edgs_points(cfg: InputConfig, scene_dir: str, parser, train_indices) -> Dict:
    """Load one scene's EDGS points in the parser's (normalized) frame.

    Returns {"means": [N, 3] f32, "rgb": [N, 3] f32 in [0, 1], "features": [N, D] f32
    standardized or None, "feature_dims": {block: d}, "is_sky": [N] bool (sky rows
    last; all False unless `cfg.sky`), "scene_mu" [3] / "scene_sigma": mean and isotropic
    sigma of all valid scene points (parser frame), "info": {...}}.

    Checks (raise on failure):
      - the EDGS reference cameras are exactly the parser's training views, so held-out
        views never contributed points or features;
      - projecting the points with the parser's cameras lands on the pixels EDGS
        triangulated them from (same world frame, same normalization).
    """
    with open(os.path.join(scene_dir, "features_meta.json")) as f:
        meta = json.load(f)
    npz = np.load(os.path.join(scene_dir, "features.npz"))
    valid, ref_cam, ref_uv = npz["valid"], npz["ref_cam"], npz["ref_uv"]

    # --- split check: EDGS camera i <-> parser image -----------------------------
    # Compare without extensions: EDGS keeps COLMAP's names ("DSCF5566.JPG"), the
    # parser may point at converted images.
    stem = lambda name: os.path.splitext(os.path.basename(name))[0]
    train_names = [stem(parser.image_names[i]) for i in train_indices]
    edgs_names = [stem(name) for name in meta["camera_names"]]
    if edgs_names != train_names:
        missing = sorted(set(edgs_names) ^ set(train_names))[:5]
        raise ValueError(
            f"{scene_dir}: EDGS cameras ({len(edgs_names)}) != parser training views "
            f"({len(train_names)}); e.g. {missing}. Re-extract with --holdout_test and "
            f"the same test_every.")
    edgs_to_parser = np.asarray(train_indices)          # EDGS camera index -> parser image index

    # --- point subset ----------------------------------------------------------------
    rows = np.flatnonzero(valid) if cfg.drop_invalid else np.arange(len(valid))
    is_sky_all = npz["is_sky"] if "is_sky" in npz.files else np.zeros(len(valid), dtype=bool)
    if cfg.sky and not is_sky_all.any():
        raise ValueError(f"{scene_dir}: input.sky=true but features.npz has no sky points")
    sky_rows = rows[is_sky_all[rows]]
    rows = rows[~is_sky_all[rows]]
    mask_keep = None
    if cfg.point_mask_dir:
        mask_path = os.path.join(cfg.point_mask_dir.format(scene=os.path.basename(os.path.normpath(scene_dir))),
                                 "point_check.npz")
        mask_keep = np.load(mask_path)["keep"]
        if len(mask_keep) != len(valid):
            raise ValueError(f"{mask_path}: {len(mask_keep)} rows, features.npz {len(valid)}")
        num_before_mask = len(rows)
        rows = rows[mask_keep[rows]]
        print(f"[{os.path.basename(os.path.normpath(scene_dir))[:8]}] point mask: {len(rows)} of "
              f"{num_before_mask} scene points kept")
    if cfg.subset not in ("random", "complexity", "quantile"):
        raise ValueError(f"input.subset must be random, complexity or quantile, got {cfg.subset!r}")
    if cfg.subset != "random" and "complexity" not in npz.files:
        raise ValueError(f"{scene_dir}: input.subset={cfg.subset} but features.npz has no complexity "
                         f"(edgs_extract_ref.py --complexity_dir)")
    if cfg.max_points is not None and len(rows) > cfg.max_points:
        rng = np.random.default_rng(cfg.seed)
        if cfg.subset == "random":
            rows = np.sort(rng.choice(rows, size=cfg.max_points, replace=False))
        elif cfg.subset == "quantile":
            rows = rows[quantile_subset(npz["complexity"][rows], cfg.max_points, cfg.subset_random_frac,
                                        cfg.complexity_beta, cfg.complexity_bins, cfg.complexity_floor, rng)]
        else:
            rows = rows[complexity_subset(npz["complexity"][rows], cfg.max_points,
                                          cfg.subset_random_frac, cfg.complexity_beta, rng,
                                          clip=cfg.complexity_clip)]
    num_scene = len(rows)
    if cfg.sky:
        rows = np.concatenate([rows, sky_rows])          # sky rows last
    is_sky = is_sky_all[rows]

    vertex = PlyData.read(meta["ply_path"])["vertex"].data
    if len(vertex) != len(valid):
        raise ValueError(f"{scene_dir}: PLY has {len(vertex)} rows, features.npz {len(valid)}")
    xyz = np.stack([vertex["x"], vertex["y"], vertex["z"]], 1)[rows].astype(np.float64)
    means = transform_points(parser.transform, xyz).astype(np.float32)
    dc = np.stack([vertex[f"f_dc_{i}"] for i in range(3)], 1)[rows]
    rgb = np.clip(0.5 + SH_C0 * dc, 0.0, 1.0).astype(np.float32)

    # --- alignment check: project into the reference view ------------------------------
    sample = np.random.default_rng(0).choice(len(rows), size=min(20_000, len(rows)), replace=False)
    errors = []
    for cam in np.unique(ref_cam[rows[sample]]):
        sel = sample[ref_cam[rows[sample]] == cam]
        index = edgs_to_parser[cam]
        camera_id = parser.camera_ids[index]
        width, height = parser.imsize_dict[camera_id]
        pix, depth = _project(means[sel], parser.camtoworlds[index], parser.Ks_dict[camera_id])
        # EDGS stores [-1, 1] coordinates with -1 / +1 at the image's outer edges.
        target = (ref_uv[rows[sel]] + 1.0) * 0.5 * np.array([width, height])
        errors.append(np.linalg.norm(pix - target, axis=1)[depth > 0])
    errors = np.concatenate(errors)
    align_px = float(np.median(errors))
    if not align_px <= cfg.max_align_error_px:
        raise ValueError(
            f"{scene_dir}: EDGS points don't line up with the parser's cameras: median "
            f"reprojection error {align_px:.2f} px > {cfg.max_align_error_px} px "
            f"(different normalization / image factor / COLMAP model?)")

    # --- features -------------------------------------------------------------------
    _, blocks = feature_layout(cfg)
    features, feature_dims = None, {}
    if blocks:
        spans = meta["blocks"]
        missing = [b for b in blocks if b not in spans]
        if missing:
            raise ValueError(f"{scene_dir}: no feature block(s) {missing}; has {sorted(spans)}")
        feat = npz["feat"][rows]
        features = np.concatenate([feat[:, spans[b][0]:spans[b][1]] for b in blocks], 1).astype(np.float32)
        feature_dims = {b: spans[b][1] - spans[b][0] for b in blocks}
        # Per-dimension standardization (the PCA components have very different
        # variances), with this scene's own statistics (scene points only).
        ref = features[:num_scene]
        features = (features - ref.mean(0)) / (ref.std(0) + 1e-6)

    # Mean / isotropic sigma of ALL valid scene points (not just the subset) in the
    # parser's frame, for the PE radius (`pos_radius="sigma"`): the same r whatever subset
    # is drawn, and the sky sphere (built from all of them) stays inside |p| <= 1.
    scene_all = np.flatnonzero(valid & ~is_sky_all) if cfg.drop_invalid else np.flatnonzero(~is_sky_all)
    if mask_keep is not None:
        scene_all = scene_all[mask_keep[scene_all]]
    xyz_all =transform_points(parser.transform, np.stack([vertex["x"], vertex["y"], vertex["z"]], 1)[scene_all].astype(np.float64))
    scene_mu = xyz_all.mean(0)
    scene_sigma = float(np.sqrt(((xyz_all - scene_mu) ** 2).sum(1).mean() / 3))
    del xyz_all
    if cfg.sigma_from == "sky":
        if "sky" not in meta:
            raise ValueError(f"{scene_dir}: input.sigma_from=sky but the extraction has no sky sphere")
        # the parser transform is a similarity: its scale is |det(A)|^(1/3)
        scale = float(abs(np.linalg.det(np.asarray(parser.transform)[:3, :3])) ** (1 / 3))
        scene_mu = transform_points(parser.transform, np.asarray(meta["sky"]["centre"], np.float64)[None])[0]
        scene_sigma = float(meta["sky"]["sigma"]) * scale
    elif cfg.sigma_from != "points":
        raise ValueError(f"input.sigma_from must be points or sky, got {cfg.sigma_from!r}")

    if "complexity" in npz.files:
        # Median complexity of all valid scene points vs the ones used (the subset's bias).
        cplx = npz["complexity"]
        scene_valid = np.flatnonzero(valid & ~is_sky_all) if cfg.drop_invalid else np.flatnonzero(~is_sky_all)
        cplx_info = {"complexity_median_all": float(np.median(cplx[scene_valid])),
                     "complexity_median_used": float(np.median(cplx[rows[:num_scene]]))}
    else:
        cplx_info = {}
    info = {
        **cplx_info,
        "num_total": int(len(valid)),
        "num_valid": int(valid.sum()),
        "num_used": int(len(rows)),
        "num_sky": int(is_sky.sum()),
        "subset": cfg.subset,
        "align_median_px": align_px,
        "align_p90_px": float(np.percentile(errors, 90)),
        "pca_basis_sha1": meta.get("pca_basis_sha1"),
    }
    return {"means": means, "rgb": rgb, "features": features, "feature_dims": feature_dims,
            "is_sky": is_sky, "scene_mu": scene_mu, "scene_sigma": scene_sigma, "info": info,
            # Reference view (parser image index) and pixel ([-1, 1], outer edges) per row.
            "ref_cam": edgs_to_parser[ref_cam[rows]].astype(np.int64), "ref_uv": ref_uv[rows].astype(np.float32)}
