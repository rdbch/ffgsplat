import os
import sys
import math
import contextlib
from datetime import timedelta
import random
import time
import torch
import numpy as np
import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import wandb
from fused_ssim import fused_ssim
from gsplat.rendering import rasterization
from omegaconf import MISSING, OmegaConf
from torch.utils.data import DataLoader, DistributedSampler
from torchmetrics.image import (
    LearnedPerceptualImagePatchSimilarity,
    PeakSignalNoiseRatio,
    StructuralSimilarityIndexMeasure,
)

from data.augment import augment_with_rotation, max_expansion
from data.datasets.colmap import Dataset, DatasetConfig, Parser, ParserConfig
from data.edgs_points import feature_layout, load_edgs_points, validate_input_config
from models.point_model import LitePtGSModel
from models.pos_encoding import pos_channels

_LITEPT_ROOT = Path(__file__).resolve().parent.parent / "submodules" / "LitePT"
if str(_LITEPT_ROOT) not in sys.path:
    sys.path.append(str(_LITEPT_ROOT))

from litept.model import Block, Point  # noqa: E402

from typing import Any, Dict



def _describe(value: Any) -> str:
    if isinstance(value, torch.Tensor):
        return f"Tensor  dtype={value.dtype}  shape={tuple(value.shape)}"
    if isinstance(value, np.ndarray):
        return f"ndarray dtype={value.dtype}  shape={value.shape}"
    if isinstance(value, (list, tuple)):
        kind = type(value).__name__
        if len(value) == 0:
            return f"{kind}[0]"
        return f"{kind}[{len(value)}] of {_describe(value[0])}"
    return f"{type(value).__name__} = {value!r}"


def print_batch(batch: Dict[str, Any], name: str = "batch") -> None:
    """Pretty-print a batch dict: one line per key with its type/dtype/shape."""
    print(f"{name}:")
    key_width = max((len(k) for k in batch), default=0)
    for key, value in batch.items():
        print(f"  {key.ljust(key_width)} : {_describe(value)}")


def _collate_camera_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate for `data.datasets.colmap.Dataset` items. `K`/`camtoworld`/`image`
    are fixed-shape per view and get stacked; `mask`/`points`/`depths` vary in
    size per view (and aren't present on every item), so they're left as lists.
    """
    out: Dict[str, Any] = {}
    for key in batch[0].keys():
        values = [item[key] for item in batch]
        if key in ("K", "camtoworld", "image"):
            out[key] = torch.stack(values, dim=0)
        elif key in ("image_id", "scene", "image_index"):
            out[key] = torch.tensor(values)
        else:
            out[key] = values
    return out


def batch_hw(batch) -> Tuple[int, int]:
    """(height, width) of `batch`'s views: from its images, or from `image_hw` when the
    loader read none (`data.image_source=pkg`, decoded later by `Trainer._batch_pixels`)."""
    if "image" in batch:
        return tuple(batch["image"].shape[1:3])
    return tuple(batch["image_hw"][0])


def percentile_radius(means: torch.Tensor, percentile: float) -> float:
    """The `percentile`-th percentile of `means`' distances to the origin (the
    positional encoding's divider `r`, see `models.pos_encoding.fourier_pos`)."""
    k = max(1, math.ceil(percentile / 100.0 * len(means)))
    return means.float().norm(dim=1).kthvalue(k).values.item()


@torch.no_grad()
def frustum_mask(means, camtoworlds, Ks, height, width, margin, near_plane):
    """[N] bool on `means`' device: inside at least one of the views
    (`camtoworlds` [B, 4, 4] OpenCV, `Ks` [B, 3, 3]; image widened by the same
    `margin` x max(width, height) pixels on every side), in front of
    `near_plane`. All of them if none is (degenerate views: better the whole
    cloud than none)."""
    camtoworlds = camtoworlds.to(means.device)
    Ks = Ks.to(means.device)
    pad = margin * max(width, height)                                  # pixels, isotropic
    keep = torch.zeros(len(means), dtype=torch.bool, device=means.device)
    for c2w, K in zip(camtoworlds, Ks):
        cam = (means - c2w[:3, 3]) @ c2w[:3, :3]                  # world -> OpenCV camera
        z = cam[:, 2]
        front = z > near_plane
        z = z.clamp_min(1e-6)
        u = K[0, 0] * cam[:, 0] / z + K[0, 2]
        v = K[1, 1] * cam[:, 1] / z + K[1, 2]
        keep |= (
            front
            & (u >= -pad) & (u <= width + pad)
            & (v >= -pad) & (v <= height + pad)
        )
    if not keep.any():
        keep[:] = True
    return keep


@contextlib.contextmanager
def bn_batch_stats(model: nn.Module, enabled: bool = True):
    """Within the block, BatchNorm layers normalize with the current batch's
    statistics (training behavior) without updating their running stats;
    every other module keeps its mode (e.g. DropPath stays off in eval)."""
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)] if enabled else []
    saved = [(m.training, m.momentum, m.num_batches_tracked.clone()) for m in bns]
    for m in bns:
        # momentum 0: running = 1 * running + 0 * batch, i.e. unchanged.
        m.train()
        m.momentum = 0.0
    try:
        yield
    finally:
        for m, (training, momentum, tracked) in zip(bns, saved):
            m.train(training)
            m.momentum = momentum
            m.num_batches_tracked.copy_(tracked)


class _MultiSceneDataset(torch.utils.data.Dataset):
    """Views of several scenes, indexed by `(scene, view)` pairs (from
    `_RandomSceneBatchSampler`); each item is tagged with its `scene` index."""

    def __init__(self, datasets):
        self.datasets = datasets

    def __len__(self):
        return sum(len(d) for d in self.datasets)

    def __getitem__(self, key):
        scene, index = key
        item = self.datasets[scene][index]
        item["scene"] = scene
        return item


def view_clusters(camtoworlds, k, iters=50, seed=0):
    """K-means of one scene's training cameras by viewpoint -> k lists of view indices
    (k = min(k, #views)). Each camera is [its center, its look point], the look point
    being the point of its viewing ray (OpenCV +z) nearest the scene origin (the
    normalized frame's centre; at least 0.1 x the camera's distance ahead), so cameras
    at different places looking at different parts of the scene separate. k-means++
    init, seeded: the same clusters every run / rank. Empty clusters are re-seeded at
    the point farthest from its centre."""
    c2w = torch.as_tensor(np.asarray(camtoworlds), dtype=torch.float64)
    c, f = c2w[:, :3, 3], c2w[:, :3, 2]
    t = torch.maximum((-c * f).sum(1), 0.1 * c.norm(dim=1))
    x = torch.cat([c, c + t[:, None] * f], 1)
    n = len(x)
    k = min(k, n)
    g = torch.Generator().manual_seed(seed)
    centres = [x[int(torch.randint(n, (1,), generator=g))]]
    for _ in range(1, k):
        d = torch.cdist(x, torch.stack(centres)).min(1).values ** 2
        centres.append(x[int(torch.multinomial(d / d.sum(), 1, generator=g))])
    centres = torch.stack(centres)
    for _ in range(iters):
        lab = torch.cdist(x, centres).argmin(1)
        for j in range(k):
            m = lab == j
            if m.any():
                centres[j] = x[m].mean(0)
            else:
                centres[j] = x[int((x - centres[lab]).norm(dim=1).argmax())]
    lab = torch.cdist(x, centres).argmin(1)
    return [torch.nonzero(lab == j).squeeze(1).tolist() for j in range(k) if (lab == j).any()]


class _RandomSceneBatchSampler(torch.utils.data.Sampler):
    """Endless batches of `batch_size` views of one scene, picked uniformly at
    random each batch (so each rank renders a random scene each step). Views
    come from a per-scene shuffled order, reshuffled when used up. Draws from
    torch's default RNG, which is seeded per rank.

    With `positions` (per scene, [n, 3] camera centers of its training views,
    `data.train_view_sampling="knn"`): the next view of the shuffled order is
    the anchor, and the batch is it + its `batch_size - 1` nearest views by
    camera-center distance (fewer if the scene has fewer views), so the
    views overlap (and frustum culling keeps less).

    With `clusters` (per scene, a list of view-index lists from
    `view_clusters`, `data.train_view_sampling="cluster"`): every batch takes
    `per_cluster` random views from each cluster (with replacement only if a
    cluster is smaller), trimmed to `batch_size`, so a batch covers the whole
    scene instead of one neighbourhood."""

    def __init__(self, sizes, batch_size, positions=None, clusters=None, per_cluster=1):
        self.sizes = list(sizes)
        self.batch_size = batch_size
        self.clusters = clusters
        self.per_cluster = per_cluster
        self.neighbors = None
        if positions is not None:
            self.neighbors = []
            for p in positions:
                p = torch.as_tensor(p, dtype=torch.float64)
                dist = torch.cdist(p, p)
                dist.fill_diagonal_(float("inf"))
                k = min(batch_size - 1, len(p) - 1)
                self.neighbors.append(dist.topk(k, largest=False).indices.tolist())

    def __iter__(self):
        orders = [torch.randperm(n).tolist() for n in self.sizes]
        pos = [0] * len(self.sizes)
        while True:
            scene = int(torch.randint(len(self.sizes), ()))
            if self.clusters is not None:
                batch = []
                for c in self.clusters[scene]:
                    k = self.per_cluster
                    pick = torch.randperm(len(c))[:k] if len(c) >= k else torch.randint(len(c), (k,))
                    batch.extend((scene, c[int(j)]) for j in pick)
                while len(batch) < self.batch_size:  # fewer clusters than asked (small scene)
                    batch.append((scene, int(torch.randint(self.sizes[scene], ()))))
                yield batch[: self.batch_size]
                continue
            if self.neighbors is not None:
                if pos[scene] == len(orders[scene]):
                    orders[scene] = torch.randperm(self.sizes[scene]).tolist()
                    pos[scene] = 0
                anchor = orders[scene][pos[scene]]
                pos[scene] += 1
                yield [(scene, i) for i in [anchor] + self.neighbors[scene][anchor]]
                continue
            batch = []
            while len(batch) < self.batch_size:
                if pos[scene] == len(orders[scene]):
                    orders[scene] = torch.randperm(self.sizes[scene]).tolist()
                    pos[scene] = 0
                take = orders[scene][pos[scene] : pos[scene] + self.batch_size - len(batch)]
                pos[scene] += len(take)
                batch.extend((scene, i) for i in take)
            yield batch


@dataclass
class Scene:
    """One scene's data: parser, datasets, eval loader and the input points'
    `means` / per-point `feat` (the model's fixed input, pinned on CPU and
    attached to every batch from the main process, so the full cloud isn't
    shipped through the loader workers every item). `feat` is the base RGB,
    followed by the standardized image features if `input.features` has any
    (see `data.edgs_points`)."""

    name: str
    parser: Parser
    train_dataset: Dataset
    eval_dataset: Dataset
    eval_loader: DataLoader
    means: torch.Tensor
    feat: torch.Tensor
    # Fixed PE divider r (`input.pos_radius="sigma"`), in the scene frame; None =
    # percentile of the points (as before).
    fixed_pos_radius: Optional[float] = None
    # Utonia frame = (training frame, shifted) x utonia_scale (`backbone.coord_scale_mode=height`;
    # 1.0 otherwise), on top of `backbone.coord_scale`.
    utonia_scale: float = 1.0


@dataclass
class DataConfig:
    """Config for `Trainer`'s data pipeline: the scene parser plus train/eval
    dataset and dataloader settings, as one flat dataclass with `train_`/`eval_`
    prefixed fields rather than separate per-split sub-configs."""

    parser: ParserConfig = field(default_factory=lambda: ParserConfig(data_dir=MISSING))

    # Multi-scene training: scene names under `scene_root`, each with its
    # reference checkpoint at `gaussian_ckpt_template.format(scene=name)`; all
    # other parser settings come from `parser` (whose `data_dir` and
    # `gaussian_ckpt_path` are then unused). Each training batch is
    # `train_batch_size` views of one random scene. Every scene is evaluated
    # on its own val split. Empty = single scene from `parser`.
    scenes: List[str] = field(default_factory=list)
    scene_root: Optional[str] = None
    gaussian_ckpt_template: Optional[str] = None
    # Per-scene parser overrides on top of `parser`, e.g. a different image
    # factor for outdoor scenes: {bicycle: {factor: 4}, ...}.
    scene_parser: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    train_patch_size: Optional[int] = None
    train_load_depths: bool = False
    train_batch_size: int = 4
    # How a multi-scene training batch's views are picked (`_RandomSceneBatchSampler`):
    # "random" = the next `train_batch_size` views of the scene's shuffled order;
    # "knn" = the next view of that order + its `train_batch_size - 1` nearest
    # training views by camera center; "cluster" = the scene's training views
    # k-means-clustered by viewpoint (center + look point, `view_clusters`) into
    # ceil(train_batch_size / train_views_per_cluster) clusters, and each batch takes
    # `train_views_per_cluster` random views from every cluster: whole-scene coverage.
    train_view_sampling: str = "random"
    train_views_per_cluster: int = 1
    train_num_workers: int = 4
    train_shuffle: bool = True
    train_pin_memory: bool = False
    train_drop_last: bool = False

    # Where every image comes from, training targets and eval ground truth alike:
    # "png" = the parser's image files, read (and undistorted) in the loader workers;
    # "pkg" = the scene's JPEG package (`input.image_pkg_dir`, q95, already undistorted,
    # frame order = the parser's), decoded on the GPU with nvjpeg in the main process,
    # the same frames the ConvNeXt stream reads. The loader workers then read no image.
    image_source: str = "png"

    eval_patch_size: Optional[int] = None
    eval_load_depths: bool = False
    eval_batch_size: int = 4
    eval_num_workers: int = 4
    eval_shuffle: bool = False
    eval_pin_memory: bool = False
    eval_drop_last: bool = False


@dataclass
class ModelConfig:
    """Explicit config for the `LitePT` backbone
    (`submodules/LitePT/litept/model.py`); field names match its constructor
    kwargs 1:1. Defaults below reproduce LitePT's own defaults, except
    `dec_conv`/`dec_attn`, which default to the full-conv decoder variant
    (conv at every decoder stage, no decoder attention)."""

    # Number of input feature channels per point. Default (3) matches feeding
    # the Gaussians' base RGB color (from `sh0`, in [0, 1]) as `feat`, as done by
    # `Trainer.train_step`.
    in_channels: int = 3
    # Space-filling curves used to serialize the point cloud into 1D sequences for
    # windowed attention; each entry gives one ordering, consumed round-robin
    # across blocks (`order_index = i % len(order)`).
    order: Tuple[str, ...] = ("z", "z-trans", "hilbert", "hilbert-trans")
    # Per-stage downsampling factor applied by `GridPooling` between encoder
    # stages (`len(stride) == len(enc_depths) - 1`).
    stride: Tuple[int, ...] = (2, 2, 2, 2)
    # Number of `Block`s in each encoder stage.
    enc_depths: Tuple[int, ...] = (2, 2, 2, 6, 2)
    # Feature width (channels) at each encoder stage.
    enc_channels: Tuple[int, ...] = (36, 72, 144, 252, 504)
    # Number of attention heads at each encoder stage (only used where
    # `enc_attn` is True for that stage).
    enc_num_head: Tuple[int, ...] = (2, 4, 8, 14, 28)
    # Windowed-attention patch size (max points per attention window) at each
    # encoder stage.
    enc_patch_size: Tuple[int, ...] = (1024, 1024, 1024, 1024, 1024)
    # Whether each encoder stage's blocks include the local sparse-conv branch.
    enc_conv: Tuple[bool, ...] = (True, True, True, False, False)
    # Whether each encoder stage's blocks include the windowed self-attention
    # branch (mutually complementary with `enc_conv` in the default config:
    # conv for early/dense stages, attention for later/sparse ones).
    enc_attn: Tuple[bool, ...] = (False, False, False, True, True)
    # RoPE (rotary position embedding) frequency used by attention at each
    # encoder stage; ignored where `enc_attn` is False.
    enc_rope_freq: Tuple[float, ...] = (100.0, 100.0, 100.0, 100.0, 100.0)
    # Number of `Block`s in each decoder stage (0 means the stage is just an
    # unpooling + skip connection with no extra blocks). Ignored if `enc_mode`.
    dec_depths: Tuple[int, ...] = (0, 0, 0, 0)
    # Feature width (channels) at each decoder stage (coarsest-to-finest is
    # `dec_channels + [enc_channels[-1]]` internally). Ignored if `enc_mode`.
    dec_channels: Tuple[int, ...] = (72, 72, 144, 252)
    # Number of attention heads at each decoder stage (only used where
    # `dec_attn` is True for that stage). Ignored if `enc_mode`.
    dec_num_head: Tuple[int, ...] = (4, 4, 8, 14)
    # Windowed-attention patch size at each decoder stage. Ignored if `enc_mode`.
    dec_patch_size: Tuple[int, ...] = (1024, 1024, 1024, 1024)
    # Whether each decoder stage's blocks include the local sparse-conv branch.
    # All True here: the "full conv decoder" variant (conv at every decoder
    # stage instead of the library default's attention-only decoder).
    dec_conv: Tuple[bool, ...] = (True, True, True, True)
    # Whether each decoder stage's blocks include the windowed self-attention
    # branch. All False to pair with the full-conv decoder above.
    dec_attn: Tuple[bool, ...] = (False, False, False, False)
    # RoPE frequency used by attention at each decoder stage; ignored where
    # `dec_attn` is False (i.e. unused under the full-conv decoder default).
    dec_rope_freq: Tuple[float, ...] = (100.0, 100.0, 100.0, 100.0)
    # Hidden-layer expansion ratio of the MLP inside each attention block
    # (hidden width = channels * mlp_ratio).
    mlp_ratio: int = 4
    # Whether the attention QKV projection includes a bias term.
    qkv_bias: bool = True
    # Manual override for the attention softmax scale; `None` uses the default
    # `head_dim ** -0.5`.
    qk_scale: Optional[float] = None
    # Dropout probability applied to attention weights.
    attn_drop: float = 0.0
    # Dropout probability applied after the attention/MLP output projections.
    proj_drop: float = 0.0
    # Max stochastic-depth (DropPath) rate, linearly scheduled across all
    # encoder/decoder blocks.
    drop_path: float = 0.3
    # If True, apply LayerNorm before each attention/MLP sub-block (pre-norm);
    # if False, apply it after (post-norm).
    pre_norm: bool = True
    # If True, randomly shuffle which serialization `order` each stage's
    # pooling re-serializes with, for augmentation/regularization.
    shuffle_orders: bool = True
    # If True, run encoder-only (no decoder) and return coarse per-stage
    # features instead of per-point ones -- not used for point-conditioned GS
    # prediction, which needs one output per input point.
    enc_mode: bool = False
    # Norm used in the stem and the grid pooling/unpooling layers (attention
    # blocks always use LayerNorm). "batch" is LitePT's BatchNorm; "layer" is
    # per-point LayerNorm, which has no running statistics, so eval matches
    # training even when every step sees a differently posed cloud
    # (augmentation), where BatchNorm's running averages fit no single pose.
    norm: str = "batch"


@dataclass
class BackboneConfig:
    """Which point backbone (033). "litept": LitePT from `model` (default, unchanged).
    "utonia" / "utonia_small" / "utonia_tiny": the pretrained Utonia encoder
    (models/utonia_backbone.py) + a hypercolumn decoder to `out_channels`; needs
    `input.backbone_input=utonia`; `model` (LitePT) is then unused."""

    name: str = "litept"
    # Utonia repo (on sys.path) and checkpoint folder (downloaded from HF if missing).
    repo: str = "/projects/hpc/radub/GitHub/Utonia"
    ckpt_dir: str = "/projects/hpc/radub/.cache/utonia/ckpt"
    # Utonia frame = training frame x coord_scale (its voxel is 0.01 there).
    coord_scale: float = 1.0
    # (036) Voxel size of Utonia's tokens (its frame; the stages are x2 each). 0.01 = Utonia's own.
    # Coarser = fewer tokens and a wider attention field per patch, at unchanged coordinate scale.
    grid_size: float = 0.01
    drop_path: float = 0.0
    out_channels: int = 96
    # False: same architecture, random init (separates pretraining from architecture).
    pretrained: bool = True
    # LR of the Utonia encoder = (muon_lr | lr) x lr_mult, in groups of its own; the
    # hypercolumn projections use the normal LR.
    lr_mult: float = 0.1
    # Optimizer of the encoder with optimizer.name=muon: "muon" = its hidden Linears
    # (attention qkv / proj, MLP fc1 / fc2, CPE and pooling Linears) on Muon at
    # muon_lr x lr_mult, the rest (stem = input layer, norms, biases, sparse-conv
    # kernels, LayerScale) on AdamW at lr x lr_mult; "adamw" = all on AdamW.
    encoder_optim: str = "muon"
    # Steps with the encoder frozen at the start (decoder / heads warm up first).
    freeze_steps: int = 0
    # (2026-12-05) Utonia encoder + hypercolumn projections under bf16 autocast (its sparse convs run fp16:
    # spconv has no bf16; its attention is bf16 through flash-attn anyway); the output is cast to fp32.
    bf16: bool = False
    # Speed: after `freeze_steps`, the encoder gets gradients only every this many steps
    # (no encoder backward on the others). 1 = every step.
    update_every: int = 1
    # Per-scene scale of the Utonia input. "fixed": coord_scale only. "height": as Utonia's
    # recipe for image-lifted (video) point clouds, each scene scaled so the height of its
    # points (z, 1st-99th percentile, sky excluded; DL3DV) is `target_height` (Utonia: 3),
    # then x coord_scale. Meant with `dl3dv.align_up` (z = up).
    coord_scale_mode: str = "fixed"
    target_height: float = 3.0
    # "spacing": density-matched instead, each scene scaled so that a forward's scene points
    # (a random `num_points` subset, sky excluded) voxelized at Utonia's 0.01 hold
    # `target_points_per_voxel` points per occupied voxel on average (Utonia's pretraining
    # input is dense surfaces after GridSample: a few points per voxel, neighbours
    # occupied); clipped to [spacing_scale_min, spacing_scale_max].
    target_points_per_voxel: float = 1.5
    spacing_scale_min: float = 0.25
    spacing_scale_max: float = 4.0


@dataclass
class HeadConfig:
    """Config for `LitePtGSModel`'s per-point GS-parameter head."""

    # Max SH degree predicted (`shN` has `(sh_degree + 1) ** 2 - 1` coeffs).
    sh_degree: int = 3
    # Initial (post-activation) scale and opacity every Gaussian starts from,
    # carried by the head's bias; same role as `simple_trainer.py`'s
    # `init_scale`/`init_opa`, but a constant (no per-point kNN distance).
    init_scale: float = 0.01
    init_opacity: float = 0.1
    # Upper bound on every Gaussian's (post-activation) scale. Baseline MCMC
    # checkpoints have 99.9% of max-axis scales below ~0.5, a few far-background
    # ones larger.
    max_scale: float = 1.0
    # Per-point reference scale. "none": every Gaussian starts at `init_scale`.
    # "knn" (DL3DV only): each Gaussian's log-scale is a residual on its input
    # point's reference scale s_ref = RMS distance to its 3 nearest neighbours in
    # the scene's full cloud (as `simple_trainer.py`'s init; sky points among the
    # sky points), precomputed per scene (`dl3dv.scale_ref_dir`,
    # scripts/032_knn_scale_ref.py), x (N_full / N_forward)^(1/3) for the
    # sparser random subset of a forward, x the augmentation scale, x
    # `scale_ref_mult`; capped at max_scale / 2. At zero head output every
    # Gaussian has exactly that scale.
    scale_ref: str = "none"
    scale_ref_mult: float = 1.0
    # Multiplies the head's raw scale output (bias init divided by it, so the
    # init is unchanged): with Adam ~ `scale_gain` x the effective LR on the
    # scales only (simple_trainer's scales_lr is ~10x its means / features LR).
    scale_gain: float = 1.0
    # Max |offset| per axis of the predicted position offsets added to every
    # input point (world units, the `trainer.point_grid_size` frame); bounded
    # by `max_offset * tanh`. 0 disables the offset head (no extra weights).
    max_offset: float = 0.0
    # input.backbone_input=utonia: LayerNorm on each stream (backbone output + skip,
    # image stream) before they are concatenated for the head MLP.
    fusion_norm: bool = True
    # Skip from the backbone's input ([rgb | projected features | PE], before
    # LitePT's stem) to the head: "none", "add" (zero-initialized Linear(x0)
    # added to the backbone output) or "concat" (GELU(Linear(x0 -> skip_dim))
    # concatenated to it).
    skip: str = "none"
    skip_dim: int = 64
    # Hidden layer (+ GELU) before the output linears; 0 = linear head.
    hidden_dim: int = 0
    # Predict `sh0` as a residual on the input rgb (needs "rgb" in input.features).
    color_residual: bool = False
    # Sky points (`input.sky`) keep only their view-independent colour: their
    # `shN` is set to zero after the head, in training and eval, so it is neither
    # rendered nor given a gradient. Scene points are unchanged.
    sky_sh0_only: bool = False
    # (036) One output Linear per parameter type (scales, quats, opacities, sh0, shN)
    # instead of one for all, same init: each is its own optimizer group
    # (`optimizer.head_lr_mult`) and its gradient into the shared features is logged.
    split: bool = False
    # (036, needs `split`) The gradient shN sends into the shared features is scaled
    # down to sh0's norm whenever it is larger (per micro-batch), so the 45
    # view-dependent channels never drive the shared features harder than base colour.
    shn_trunk_cap: bool = False
    # (036, needs input.image_source=convnext for the reference views) Per-point offset
    # bound = max(`max_offset`, frac x distance to the point's reference camera) instead
    # of `max_offset` for every point; sky points keep `max_offset`. 0 = off.
    offset_bound_frac: float = 0.0
    # (041, needs scale_ref=knn) Offsets in units of the point spacing: each point's bound is also
    # capped at `offset_sigma_mult` x its reference scale (kNN spacing), i.e. bound = min(mult x sigma,
    # the bound above). 0 = off.
    offset_sigma_mult: float = 0.0
    # (041) Rotation output. "quat": a free quaternion (4 numbers, identity at init). "frame6" (needs
    # input.backbone_input=utonia): 6 numbers, residuals on the input point's normal and on a tangent
    # (models/point_model.py `frame6_to_quat`); at zero output the frame of the input normal.
    rot_param: str = "quat"
    # (041) Spatial neck between the per-point fusion and the output linears. "none": the model before.
    # "utonia" (needs a Utonia backbone, input.image_stream_fusion=geo_xattn, hidden_dim=0): one
    # residual stream of width input.image_stream_xattn_dim from the fusion's query to the heads (no
    # image projection, no [g | img] concat, no head MLP), updated by Utonia's own blocks (sparse conv
    # + serialized patch attention with RoPE + MLP, from scratch) on the fused points, voxelized at
    # `neck_grid`: `neck_stages` local stages of `neck_local_depth` blocks (patches of `neck_patch_size`
    # voxels) with a global stage between every two: the voxels of each `neck_global_stride`^3 cell
    # pooled (`neck_pool`) into one token, `neck_global_depth` blocks over the tokens (one patch of
    # `neck_global_patch_size` normally holds them all), read back per voxel. Width / heads must be a
    # multiple of 6 (RoPE), e.g. 288 / 8. RoPE reads the coordinates x `neck_rope_scale` (tokens:
    # `neck_global_rope_scale`). Each block is one gradient checkpoint (`neck_checkpoint`).
    # See models/spatial_neck.py.
    neck: str = "none"
    # Blocks without convolution (attention + MLP only; the user's choice 2026-12-04). True = Utonia's full
    # Block with its sparse 3x3x3 conv positional encoding (27 x width^2 parameters per block).
    neck_conv: bool = False
    # Width of the neck's blocks (0 = the stream's width): Linear in / out around the neck when it differs.
    # neck_dim / neck_heads must be a multiple of 6. 120 / 4 heads: the whole neck is ~1.29 M parameters.
    neck_dim: int = 120
    neck_heads: int = 4
    neck_stages: int = 3
    neck_local_depth: int = 2
    neck_global_depth: int = 2
    # Voxel of the neck = Utonia's own (backbone.grid_size, 0.04): 8 x 8 x 8 voxels per 0.32 cell.
    neck_grid: float = 0.04
    neck_global_stride: int = 8
    neck_patch_size: int = 1024
    neck_global_patch_size: int = 8192
    neck_mlp_ratio: float = 2.0
    neck_rope_base: float = 10.0
    neck_rope_scale: float = 7.5
    neck_global_rope_scale: float = 1.0
    neck_pool: str = "max"
    neck_checkpoint: bool = True
    # (2026-12-05) The neck's blocks under bf16 autocast (attention already bf16 through flash-attn);
    # the residual h + delta stays fp32.
    neck_bf16: bool = False


@dataclass
class WandbConfig:
    """Config for Weights & Biases logging (`wandb.init` kwargs)."""

    project: str = "ffgsplat"
    entity: Optional[str] = None
    name: Optional[str] = None
    # "online", "offline" or "disabled".
    mode: str = "online"


@dataclass
class TrainerConfig:
    """Config for `Trainer`, structured so it can be embedded in an OmegaConf tree."""

    device: str = "cuda"
    # Cap on this process's share of GPU memory (`torch.cuda.
    # set_per_process_memory_fraction`); `None` = no cap. With a cap, PyTorch's
    # caching allocator frees its cache and retries before the card is full,
    # instead of letting the WSL2/WDDM driver silently spill allocations into
    # system RAM (no OOM, just a ~100x slowdown).
    cuda_memory_fraction: Optional[float] = None
    # Gradient (activation) checkpointing of LitePT's encoder/decoder blocks:
    # their activations are recomputed in backward instead of stored (less
    # memory, roughly one extra backbone forward per step). Doesn't change the
    # model, so checkpoints resume with it on or off.
    grad_checkpoint: bool = False
    # Mixed precision of the model's forward (`torch.autocast`): "none" (fp32) or
    # "bf16". Weights, optimizer, rendering and loss stay fp32; the predictions are
    # cast back to fp32. spconv 2.3 has no bf16 kernels: under bf16 autocast its
    # sparse convs run in fp16 (and LitePT's attention is fp16 for flash-attn anyway).
    amp: str = "none"
    # ---- speed options (defaults = the behaviour before) ----
    # Section timers: wall time of the update's parts as `t_*` metrics (CUDA synced at each
    # boundary, so the step is a few % slower).
    time_sections: bool = False
    # Views per `rasterization` call (1 = one at a time: lowest memory). Same loss / gradients.
    render_views_per_call: int = 1
    # Before step `low_res_until`: render and compare at 1 / `low_res_factor` of the resolution
    # (targets area-averaged, intrinsics scaled). 0 = off.
    low_res_until: int = 0
    low_res_factor: int = 2
    # torch.backends.cudnn.benchmark (ConvNeXt's convs see two input sizes: full chunks, last chunk).
    cudnn_benchmark: bool = False
    # Profiling: record the CUDA allocations of the first `memory_snapshot_steps`
    # training steps, dump them to `<output_dir>/memory_snapshot_rank<r>.pickle`
    # (view at pytorch.org/memory_viz) and stop. 0 = off.
    memory_snapshot_steps: int = 0
    # Gradient accumulation: micro-batches per optimizer step. Each micro-batch
    # is `data.train_batch_size` views of one scene (a random one with several
    # scenes) with its own augmentation; the update uses their mean gradient,
    # so one step sees `grad_accum_steps` x `train_batch_size` views (and up to
    # `grad_accum_steps` scenes) at one micro-batch's memory. `num_steps`,
    # `eval_every` and `save_every` count optimizer steps.
    grad_accum_steps: int = 1
    num_steps: int = 100
    # Evaluate on the full eval split every this many steps (and at the last step).
    eval_every: int = 1000
    # input.backbone_input=utonia: every this many steps (at an eval step), evaluate
    # once more with the image stream and once with the backbone stream replaced by
    # zeros (after their LayerNorm), logged as `<group>_no_image/...` and
    # `<group>_no_point/...`. 0 = off.
    stream_ablation_every: int = 0
    # LPIPS backbone, as `simple_trainer.py`'s `lpips_net` ("alex" or "vgg").
    lpips_net: str = "alex"
    # Log the first this many eval views (GT | render) to wandb at each eval;
    # -1 logs all of them. Same views every eval, to compare progress.
    log_eval_images: int = 8
    # Save every this many steps (and at the last step). Writes the full
    # training state to `<output_dir>/ckpts/` and the model weights alone to
    # `<output_dir>/weights/`.
    save_every: int = 1000
    output_dir: str = "results/run"
    # Path to a `<output_dir>/ckpts/step_*.pt` full checkpoint to resume from.
    resume: Optional[str] = None
    # Path to a `ckpts/step_*.pt` or `weights/step_*.pt` file to start from:
    # model weights only. Optimizer, LR schedule, step counter and wandb run
    # start fresh (to continue a finished run for more steps). Ignored with `resume`.
    init_from: Optional[str] = None
    # Log train metrics (stdout + wandb) every this many steps.
    log_train_steps: int = 5
    # (038) Debug monitors, every `log_debug_every` steps (a multiple of log_train_steps; off: nothing computed). `fullres/*`: the full-resolution
    # stem's gradient norm (after the all-reduce, before clipping), its LayerNorm gain / bias and the
    # image MLP's first-layer column norms per input level (rgb / stage1 / stage2 / stem). `lossgrad/*`:
    # gradients of the weighted loss terms (l1, ssim, perceptual) on the render of the first view of
    # the first micro-batch (autograd.grad to the render only: parameter gradients are untouched).
    log_debug_grads: bool = False
    log_debug_every: int = 50
    # Log one random view of the batch (GT | render, side by side) to wandb
    # every this many steps.
    log_train_images_steps: int = 50
    # Voxel size (scene units) used to derive LitePT's `grid_coord` from the
    # raw point coordinates (grid pooling/sparse conv need a voxel grid, not
    # continuous coords); see scripts/001_points_per_voxel.py for picking this
    # per scene from its points-per-voxel histogram.
    point_grid_size: float = 0.01
    # Loss and rendering settings, same meaning/defaults as `simple_trainer.py`.
    ssim_lambda: float = 0.2
    # (036, change 11) VGG-19 perceptual loss as ReSplat / Long-LRM train with
    # (`models/perceptual_loss.py`; ReSplat's weight is 0.5, next to L1 at 1.0), added to the
    # per-view loss: l1 * (1 - ssim_lambda) + ssim * ssim_lambda + perceptual_lambda * perceptual.
    # 0 = off (the network is not built). `perceptual_half_res` computes it on the half-size
    # images (ReSplat's memory saver at 540x960).
    perceptual_lambda: float = 0.0
    perceptual_half_res: bool = False
    # VGG blocks under bf16 autocast (feature differences and the loss in fp32).
    perceptual_bf16: bool = False
    perceptual_weights: str = "/projects/hpc/radub/GitHub/resplat/pretrained/imagenet-vgg-verydeep-19.mat"
    # (2026-12-05) Dynamic loss scaling of the model's backward (the render losses are fp32 and give the
    # Gaussian leaves' gradients; the model's backward starts from those): "auto" = on when backbone.bf16
    # (Utonia's sparse convs then run in fp16, whose small gradients underflow to 0 without it), "on", "off".
    # As torch.amp.GradScaler: leaf gradients x scale; after the all-reduce the model gradients are unscaled
    # and checked; inf / nan -> the update is skipped (LR schedule still advances) and the scale halved;
    # x2 after `loss_scale_growth` clean updates. Not saved in checkpoints (restarts at loss_scale_init).
    # Guards (2026-12-06): the scale never drops below loss_scale_min; `loss_scale_max_skips` consecutive
    # skipped updates stop the run (a persistent inf / nan that halving cannot fix).
    loss_scale: str = "auto"
    loss_scale_init: float = 65536.0
    loss_scale_growth: int = 2000
    loss_scale_min: float = 1.0
    loss_scale_max_skips: int = 100
    # MCMC's regularizers (`simple_trainer.py`'s `opacity_reg`/`scale_reg`,
    # 0.01 each in its MCMC preset): weight on the mean activated opacity and
    # the mean activated scale over all Gaussians, pushing them to be as
    # transparent / small as the render loss allows. 0 disables.
    opacity_reg: float = 0.0
    scale_reg: float = 0.0
    # Penalty on oversized Gaussians only: weight on the summed excess of each
    # activated scale axis over `scale_tail_threshold` (scene units). Gaussians
    # below the threshold get no gradient from it, unlike `scale_reg`. Summed,
    # not averaged: a mean over ~1M Gaussians would spread the push on the few
    # large ones to nothing. 0 disables.
    scale_tail_reg: float = 0.0
    scale_tail_threshold: float = 0.1
    # Composite each training render over a random background instead of
    # black, so Gaussians can't lean on a black background for dark/empty
    # regions. Eval always renders over black.
    random_bkgd: bool = True
    # "color": one random solid color per view. "pixel": an independent random
    # color per pixel (noise can't be matched, so every alpha < 1 costs).
    random_bkgd_mode: str = "color"
    # Frustum culling of the training input points: keep only the points inside
    # at least one of the micro-batch's views (widened by `cull_margin`), in front
    # of the camera. "none"; "subset": cull the usual input cloud (the random
    # subset with DL3DV): fewer points, faster and less memory; "full": cull all
    # of the scene's points, then draw the subset from the visible ones (same
    # point budget, denser where it is rendered; = "subset" without a random
    # subset). The PE radius is that of the cloud before culling. Eval always
    # uses the whole cloud.
    frustum_cull: str = "none"
    # Margin around each view, the same number of pixels on every side:
    # `cull_margin` x max(width, height) (48 px at 960x540 with 0.05), so that
    # Gaussians just outside the image (and the backbone's context at its
    # border) are kept.
    cull_margin: float = 0.05
    # Normalize with the evaluated cloud's own statistics in BatchNorm layers
    # at eval (as in training, where each batch is one whole cloud) instead of
    # the running averages. Needed with augmentation + `model.norm="batch"`:
    # the running averages mix all random poses and fit none, which blows up
    # predicted scales at eval. No-op for `model.norm="layer"`.
    eval_bn_batch_stats: bool = False
    sh_degree_interval: int = 1000
    # Process-group backend for multi-GPU data parallel (launched with
    # `torchrun`; ignored otherwise). NCCL works between MIG slices on
    # compute1 (no P2P, ~2.5 ms per 64 MB all-reduce); "gloo" is the fallback.
    dist_backend: str = "nccl"
    near_plane: float = 0.01
    far_plane: float = 1e10


class Trainer:
    def __init__(self, cfg):
        self.cfg = cfg

        # Data parallel when launched with `torchrun` (which sets WORLD_SIZE /
        # RANK): every rank renders its own `train_batch_size` views of its own
        # augmented cloud and gradients are averaged, so the effective batch is
        # `world_size * train_batch_size` views. Each rank must see exactly one
        # GPU (CUDA enumerates only one MIG slice per process), hence `cuda`.
        # Without torchrun this is a single process and every `dist` call is
        # skipped.
        self.world_size = int(os.environ.get("WORLD_SIZE", 1))
        self.rank = int(os.environ.get("RANK", 0))
        self.is_main = self.rank == 0

        self.device = torch.device(cfg.trainer.device if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda" and cfg.trainer.cuda_memory_fraction is not None:
            index = self.device.index if self.device.index is not None else torch.cuda.current_device()
            torch.cuda.set_per_process_memory_fraction(cfg.trainer.cuda_memory_fraction, index)
        if self.world_size > 1:
            if self.device.type == "cuda":
                # `cuda` has no index; each rank sees one GPU, so this is cuda:0.
                self.device = torch.device("cuda", torch.cuda.current_device())
                torch.cuda.set_device(self.device)
            # Long timeout: the other ranks wait in a barrier while rank 0
            # evaluates and saves.
            dist.init_process_group(
                backend=cfg.trainer.dist_backend,
                timeout=timedelta(hours=1),
                device_id=self.device if self.device.type == "cuda" and cfg.trainer.dist_backend == "nccl" else None,
            )
            # torch's default seed is the same in every process, so without
            # this all ranks would draw identical augmentations / backgrounds.
            # Rank 0 keeps the default, matching single-process runs.
            if self.rank > 0:
                torch.manual_seed(torch.initial_seed() + self.rank)
            print(f"Rank {self.rank}/{self.world_size} on {self.device} ({cfg.trainer.dist_backend})")

        self.model = None
        self.train_sampler = None
        self.optimizer = None
        self.scheduler = None
        self.criterion = nn.MSELoss()
        self.logger = None

        # One `Scene` per scene (a single one unless `data.scenes` is set).
        self.scenes: List[Scene] = []
        self.multi_scene = bool(cfg.data.scenes)
        self.train_loader = None

        # Model input: `direct_channels` (rgb) + image feature blocks, the latter
        # through the model's feature MLP. `feature_channels` is known once the
        # scenes are loaded (`_build_scene`).
        validate_input_config(cfg.input)
        self.direct_channels, self.feature_blocks = feature_layout(cfg.input)
        self.feature_channels = None

        self.step = 0
        self.start_step = 0
        self.best_metric = None
        # Set by `load_checkpoint` so `build_logger` continues the same wandb run.
        self.wandb_run_id = None

    def build_model(self):
        if self.feature_channels is None:
            raise RuntimeError("build_dataloaders() must run before build_model()")
        # LitePT's input width follows from `input`: rgb (3) and/or the feature MLP's
        # output, plus the positional encoding when it is concatenated to the input.
        in_cfg = self.cfg.input
        in_channels = self.direct_channels + (in_cfg.feature_mlp_dim if self.feature_channels else 0)
        utonia = in_cfg.backbone_input == "utonia"
        if utonia:
            # [xyz | rgb | normal]; image features + sky flag go to the image stream.
            if not self.feature_channels and in_cfg.image_source == "none":
                raise ValueError("input.backbone_input=utonia needs image features (input.features, "
                                 "input.image_source) or input.sky")
            in_channels = 9
        if in_cfg.pos_encoding != "none":
            # The encoding is centered at the scene origin and scaled by the
            # points' spread: only meaningful in the normalized frame.
            parser_cfgs = [self.cfg.data.parser, *self.cfg.data.scene_parser.values()]
            if not all(OmegaConf.select(OmegaConf.merge(self.cfg.data.parser, c), "normalize") for c in parser_cfgs):
                raise ValueError("input.pos_encoding needs data.parser.normalize=true (for every scene)")
            if in_cfg.pos_inject in ("input", "both"):
                in_channels += pos_channels(in_cfg.pos_freqs, in_cfg.pos_include_raw)
        if self.cfg.model.in_channels != in_channels:
            print(f"model.in_channels: {self.cfg.model.in_channels} -> {in_channels} (from input.features)")
            self.cfg.model.in_channels = in_channels
        self.model = LitePtGSModel(
            backbone_cfg=OmegaConf.to_container(self.cfg.model, resolve=True),
            sh_degree=self.cfg.head.sh_degree,
            init_scale=self.cfg.head.init_scale,
            init_opacity=self.cfg.head.init_opacity,
            max_scale=self.cfg.head.max_scale,
            scale_ref=self.cfg.head.scale_ref,
            scale_ref_mult=self.cfg.head.scale_ref_mult,
            scale_gain=self.cfg.head.scale_gain,
            max_offset=self.cfg.head.max_offset,
            skip=self.cfg.head.skip,
            skip_dim=self.cfg.head.skip_dim,
            hidden_dim=self.cfg.head.hidden_dim,
            color_residual=self.cfg.head.color_residual,
            direct_channels=9 if utonia else self.direct_channels,
            feature_channels=0 if utonia else self.feature_channels,
            backbone_input=in_cfg.backbone_input,
            image_channels=(self.feature_channels + self._image_encoder_channels()) if utonia else 0,
            image_dim=in_cfg.image_stream_dim,
            image_layers=in_cfg.image_stream_layers,
            image_out=in_cfg.get("image_stream_out"),
            fusion_norm=self.cfg.head.fusion_norm,
            utonia_cfg=self._utonia_cfg(),
            split_head=self.cfg.head.split,
            image_fusion=in_cfg.get("image_stream_fusion", "concat"),
            image_level_channels=self._image_level_channels(),
            image_xattn=self._image_xattn_cfg(),
            neck=self._neck_cfg(),
            rot_param=self.cfg.head.rot_param,
            feature_mlp_dim=self.cfg.input.feature_mlp_dim,
            feature_mlp_layers=self.cfg.input.feature_mlp_layers,
            pos_encoding=in_cfg.pos_encoding,
            pos_freqs=in_cfg.pos_freqs,
            pos_percentile=in_cfg.pos_percentile,
            pos_include_raw=in_cfg.pos_include_raw,
            pos_inject=in_cfg.pos_inject,
            pos_norm=in_cfg.pos_norm,
            pos_clamp_percentile=in_cfg.pos_clamp_percentile,
        ).to(self.device)
        if in_cfg.image_source == "convnext":
            if not utonia:
                raise ValueError("input.image_source=convnext needs input.backbone_input=utonia")
            if self._image_encoder_arch() == "plain":
                from models.image_encoder import PlainImageEncoder
                self.model.image_encoder = PlainImageEncoder(
                    in_cfg.image_encoder_plain_channels, chunk=in_cfg.image_encoder_chunk,
                    grad_checkpoint=in_cfg.image_encoder_checkpoint, verbose=self.is_main).to(self.device)
            else:
                from models.image_encoder import ConvNeXtImageEncoder
                self.model.image_encoder = ConvNeXtImageEncoder(
                    in_cfg.image_encoder_weights, pretrained=in_cfg.image_encoder_pretrained,
                    chunk=in_cfg.image_encoder_chunk, grad_checkpoint=in_cfg.image_encoder_checkpoint,
                    verbose=self.is_main, fullres=self._fullres_cfg()).to(self.device)
            if list(self.model.image_encoder.level_channels) != self._image_level_channels():
                raise RuntimeError(f"image encoder levels {self.model.image_encoder.level_channels} != "
                                   f"{self._image_level_channels()}")
            if self.model.image_encoder.out_channels + 1 != self._image_encoder_channels():
                raise RuntimeError(f"image encoder: {self.model.image_encoder.out_channels} + 1 channels, the model "
                                   f"was built for {self._image_encoder_channels()}")
            speed = dict(channels_last=in_cfg.image_encoder_channels_last,
                         compile_stages=in_cfg.image_encoder_compile,
                         input_scale=in_cfg.image_encoder_input_scale)
            if in_cfg.get("image_encoder_bf16", False):
                if self._image_encoder_arch() != "plain":
                    raise ValueError("input.image_encoder_bf16 needs input.image_encoder_arch=plain")
                speed["bf16"] = True
                if self.is_main:
                    print("(bf16 enc) plain image encoder in bf16 (samples / map gradients fp32)")
            self.model.image_encoder.set_speed(**speed)
            if self.cfg.trainer.cudnn_benchmark:
                torch.backends.cudnn.benchmark = True
        elif in_cfg.image_source != "none":
            raise ValueError(f"input.image_source must be none or convnext, got {in_cfg.image_source!r}")
        if self.model.image_xattn is not None and self.cfg.input.get("image_stream_xattn_bf16", False):
            self.model.image_xattn.bf16 = True
            if self.is_main:
                print("(bf16 xattn) geo_xattn fusion blocks under bf16 autocast")
        self._feat_bf16 = bool(self.cfg.input.get("image_stream_feat_bf16", False))
        if self._feat_bf16:
            if not (self.cfg.input.get("image_encoder_bf16", False) and self.cfg.input.get("image_stream_xattn_bf16", False)
                    and self.model.image_xattn is not None and hasattr(self.model.image_encoder, "feat_dtype")):
                raise ValueError("input.image_stream_feat_bf16 needs image_encoder_arch=plain, image_encoder_bf16, "
                                 "image_stream_fusion=geo_xattn and image_stream_xattn_bf16")
            self.model.image_encoder.feat_dtype = torch.bfloat16
            if self.is_main:
                print("(bf16 feat) per-point image features + the fusion's image-level inputs stored in bf16 (query stays fp32)")
        if self.cfg.head.get("neck_bf16", False):
            if self.model.neck is None:
                raise ValueError("head.neck_bf16 needs head.neck")
            self.model.neck.bf16 = True
            if self.is_main:
                print("(bf16 neck) neck blocks under bf16 autocast")
        bb_cfg = self.cfg.get("backbone")
        if bb_cfg is not None and bb_cfg.get("bf16", False):
            if not hasattr(self.model.backbone, "stage_channels"):
                raise ValueError("backbone.bf16 needs backbone.name=utonia")
            self.model.backbone.bf16 = True
            if self.is_main:
                print("(bf16 utonia) Utonia encoder + hypercolumn under bf16 autocast (sparse convs fp16)")
        ls_mode = self.cfg.trainer.get("loss_scale", "auto")
        if ls_mode not in ("auto", "on", "off"):
            raise ValueError(f"trainer.loss_scale must be auto, on or off, got {ls_mode!r}")
        ls_on = ls_mode == "on" or (ls_mode == "auto" and bb_cfg is not None and bb_cfg.get("bf16", False))
        self._loss_scale = float(self.cfg.trainer.get("loss_scale_init", 65536.0)) if ls_on else None
        self._loss_scale_good = self._skipped_steps = self._consec_skips = 0
        if ls_on and self.is_main:
            print(f"(loss scale) dynamic loss scaling of the model backward, init {self._loss_scale:g}, "
                  f"x2 every {self.cfg.trainer.get('loss_scale_growth', 2000)} clean updates")
        if self.is_main and self.model.image_xattn is not None:
            n = sum(p.numel() for p in self.model.image_xattn.parameters()) / 1e6
            print(f"(040) image stream fusion geo_xattn: levels {self._image_level_channels()}, "
                  f"{self._image_xattn_cfg()}, {n:.2f}M params")
        if self.is_main and self.model.neck is not None:
            neck = self.model.neck
            n = sum(p.numel() for p in neck.parameters()) / 1e6
            n_conv = sum(p.numel() for p in neck.parameters() if p.ndim == 5) / 1e6
            print(f"(041) spatial neck ({'Utonia blocks' if neck.conv else 'attention blocks, no conv'}): stream "
                  f"{neck.dim}, neck width {neck.width}, {self._neck_cfg()}, "
                  f"{n:.2f}M params (sparse-conv kernels {n_conv:.2f}M); rotation {self.cfg.head.rot_param}, "
                  f"offset_sigma_mult {self.cfg.head.offset_sigma_mult:g}")
        if self.cfg.head.offset_sigma_mult > 0 and (self.cfg.head.scale_ref != "knn" or self.cfg.head.max_offset <= 0):
            raise ValueError("head.offset_sigma_mult needs head.scale_ref=knn and head.max_offset > 0")
        if self.cfg.trainer.grad_checkpoint:
            blocks = [m for m in self.model.backbone.modules() if isinstance(m, Block)]
            for block in blocks:
                block.use_checkpoint = True
            print(f"Gradient checkpointing: {len(blocks)} LitePT blocks")
        # Start every rank from rank 0's weights.
        if self.world_size > 1:
            for t in itertools.chain(self.model.parameters(), self.model.buffers()):
                self._broadcast(t)

    def _utonia_cfg(self):
        """kwargs of `UtoniaBackbone` from `backbone`, or None for LitePT."""
        bb = self.cfg.get("backbone")
        if bb is None or bb.name == "litept":
            return None
        if bb.name not in ("utonia", "utonia_small", "utonia_tiny"):
            raise ValueError(f"backbone.name must be litept, utonia, utonia_small or utonia_tiny, got {bb.name!r}")
        return dict(name=bb.name, repo=bb.repo, ckpt_dir=bb.ckpt_dir, coord_scale=bb.coord_scale,
                    grid_size=bb.get("grid_size", 0.01),
                    drop_path=bb.drop_path, out_channels=bb.out_channels, pretrained=bb.pretrained,
                    verbose=self.is_main)

    def _image_encoder_channels(self):
        """Image-stream channels added by `input.image_source` (034): ConvNeXt features +
        the 'no view' flag."""
        if self.cfg.input.image_source == "convnext":
            return sum(self._image_level_channels()) + 1
        return 0

    def _image_encoder_arch(self):
        """(040) `input.image_encoder_arch`: convnext (the model before) or plain."""
        c = self.cfg.input
        arch = c.get("image_encoder_arch", "convnext")
        if arch not in ("convnext", "plain"):
            raise ValueError(f"input.image_encoder_arch must be convnext or plain, got {arch!r}")
        if arch == "plain" and c.image_source != "convnext":
            raise ValueError("input.image_encoder_arch=plain needs input.image_source=convnext (live reference views)")
        if arch == "plain" and (c.get("image_encoder_fullres", False) or c.image_encoder_input_scale != 1.0):
            raise ValueError("input.image_encoder_arch=plain: image_encoder_fullres / _input_scale are ConvNeXt-only")
        return arch

    def _image_level_channels(self):
        """(040) Channel blocks of the image encoder's per-point output: plain = its levels, convnext =
        [rgb 3, stage 1 96, stage 2 192 (+ 038 stem)]. None without the live encoder."""
        c = self.cfg.input
        if c.image_source != "convnext":
            return None
        if self._image_encoder_arch() == "plain":
            return [int(x) for x in c.image_encoder_plain_channels]
        fullres = self._fullres_cfg()
        return [3, 96, 192] + ([fullres["ch"]] if fullres else [])

    def _image_xattn_cfg(self):
        """(040) kwargs of LevelCrossAttention from `input.image_stream_xattn_*`, or None (concat)."""
        c = self.cfg.input
        if c.get("image_stream_fusion", "concat") != "geo_xattn":
            return None
        if c.image_source != "convnext":
            raise ValueError("input.image_stream_fusion=geo_xattn needs input.image_source=convnext")
        return dict(dim=c.image_stream_xattn_dim, heads=c.image_stream_xattn_heads,
                    layers=c.image_stream_xattn_layers, mlp_ratio=c.image_stream_xattn_mlp_ratio,
                    self_layers=c.image_stream_xattn_self_layers, chunk=c.image_stream_xattn_chunk,
                    grad_checkpoint=c.image_stream_xattn_checkpoint)

    def _neck_cfg(self):
        """(041) kwargs of `UtoniaNeck` from `head.neck*`, or None (no neck: the model before)."""
        h = self.cfg.head
        if h.neck == "none":
            return None
        if h.neck != "utonia":
            raise ValueError(f"head.neck must be none or utonia, got {h.neck!r}")
        if self._utonia_cfg() is None or self.cfg.input.get("image_stream_fusion", "concat") != "geo_xattn":
            raise ValueError("head.neck=utonia needs a Utonia backbone and input.image_stream_fusion=geo_xattn")
        return dict(heads=h.neck_heads, stages=h.neck_stages, local_depth=h.neck_local_depth,
                    global_depth=h.neck_global_depth, grid_size=h.neck_grid, global_stride=h.neck_global_stride,
                    patch_size=h.neck_patch_size, global_patch_size=h.neck_global_patch_size,
                    mlp_ratio=h.neck_mlp_ratio, rope_base=h.neck_rope_base, rope_scale=h.neck_rope_scale,
                    global_rope_scale=h.neck_global_rope_scale, pool=h.neck_pool,
                    grad_checkpoint=h.neck_checkpoint, conv=h.neck_conv, neck_dim=h.neck_dim or None)

    def _debug_step(self):
        """(038) `trainer.log_debug_grads`, every `log_debug_every` steps (and a log step, so they are printed)."""
        every = max(1, self.cfg.trainer.get("log_debug_every", 50))
        return (self.cfg.trainer.get("log_debug_grads", False) and self.step % every == 0
                and self.step % self.cfg.trainer.log_train_steps == 0)

    @torch.no_grad()
    def _fullres_stats(self):
        """(038) The full-resolution stem's gradient norm, gain and how much the image MLP's first layer
        weighs each input level (mean L2 norm of its weight columns). {} without the stem."""
        enc = getattr(self.model, "image_encoder", None)
        stem = getattr(enc, "fullres", None) if enc is not None else None
        if stem is None:
            return {}

        def gnorm(params):
            g = [p.grad.float().norm() for p in params if p.grad is not None]
            return torch.stack(g).norm().item() if g else 0.0

        out = {"fullres/grad_norm": gnorm(stem.parameters()), "fullres/grad_convs": gnorm(stem.convs.parameters())}
        if stem.point_norm is not None:
            w, b = stem.point_norm.weight, stem.point_norm.bias
            out.update({"fullres/grad_gain": gnorm([w, b]), "fullres/gain_abs_mean": w.abs().mean().item(),
                        "fullres/gain_abs_max": w.abs().max().item(), "fullres/bias_abs_mean": b.abs().mean().item()})
        mlp = getattr(self.model, "image_mlp", None)
        if mlp is not None:
            # image_feat = [point features | encoder: rgb 3 | stage1 96 | stage2 192 | stem C | no-view flag 1]:
            # the encoder's channels are the last ones.
            col = mlp[0].weight.float().norm(dim=0)
            C = stem.out_channels
            end = col.shape[0] - 1                      # the no-view flag is last
            spans = {"stem": (end - C, end), "stage2": (end - C - 192, end - C),
                     "stage1": (end - C - 288, end - C - 192), "rgb": (end - C - 291, end - C - 288)}
            for k, (a, b) in spans.items():
                out[f"fullres/mlp_col_{k}"] = col[a:b].mean().item()
        return out

    def _loss_term_grads(self, render, l1_term, ssim_term, perc_term):
        """(038) Gradients of the weighted loss terms on `render` (autograd.grad: `.grad`s untouched, the
        graph kept for the real backward): their norms and cosines."""
        terms = {"l1": l1_term, "ssim": ssim_term}
        if perc_term is not None:
            terms["perceptual"] = perc_term
        grads = {k: torch.autograd.grad(t, render, retain_graph=True)[0].float().flatten() for k, t in terms.items()}
        out = {f"lossgrad/{k}": g.norm().item() for k, g in grads.items()}
        tot = sum(grads.values())
        out["lossgrad/total"] = tot.norm().item()
        cos = lambda a, b: (a @ b / (a.norm() * b.norm()).clamp_min(1e-30)).item()
        out["lossgrad/cos_l1_ssim"] = cos(grads["l1"], grads["ssim"])
        if perc_term is not None:
            out["lossgrad/cos_perc_l1ssim"] = cos(grads["perceptual"], grads["l1"] + grads["ssim"])
            out["lossgrad/perc_share"] = (grads["perceptual"] @ tot / (tot @ tot).clamp_min(1e-30)).item()
        return out

    def _fullres_cfg(self):
        """(038) `input.image_encoder_fullres*` -> FullResStem settings, or None when off."""
        c = self.cfg.input
        if not c.get("image_encoder_fullres", False):
            return None
        return dict(ch=c.image_encoder_fullres_ch, depth=c.image_encoder_fullres_depth,
                    norm=c.get("image_encoder_fullres_norm", True))

    def _set_image_encoder_frozen(self):
        """`input.image_encoder_freeze_steps`: ConvNeXt without gradients before that step."""
        enc = getattr(self.model, "image_encoder", None)
        n = self.cfg.input.image_encoder_freeze_steps
        every = self.cfg.input.get("image_encoder_every", 1)
        if enc is None or (n <= 0 and every <= 1) or not hasattr(enc, "point_norms"):
            return   # (040) the plain encoder has no pretrained part: never frozen
        frozen = self.step < n or (every > 1 and self.step % every != 0)
        if getattr(self, "_image_encoder_frozen", None) != frozen:
            for p in enc.parameters():
                p.requires_grad_(not frozen)
            # The per-point LayerNorms (and the 038 full-resolution stem) are new: always trainable.
            for p in enc.point_norms.parameters():
                p.requires_grad_(True)
            if hasattr(enc, "fullres"):
                for p in enc.fullres.parameters():
                    p.requires_grad_(True)
            self._image_encoder_frozen = frozen
            if self.is_main and (every <= 1 or self.step <= n):
                print(f"[step {self.step}] ConvNeXt image encoder {'frozen' if frozen else 'trainable'}")

    def _image_pkg(self, name):
        """(JPEG blob memmap, offsets) of scene `name` (`input.image_pkg_dir`), cached."""
        cache = self.__dict__.setdefault("_image_pkg_cache", {})
        if name not in cache:
            d = Path(self.cfg.input.image_pkg_dir.format(scene=name))
            cache[name] = (np.load(d / "images_jpg.npy", mmap_mode="r"), np.load(d / "jpg_offsets.npy"))
        return cache[name]

    def _load_images(self):
        """Whether the loader workers read the images (`data.image_source`)."""
        source = self.cfg.data.image_source
        if source not in ("png", "pkg"):
            raise ValueError(f"data.image_source must be png or pkg, got {source!r}")
        if source == "pkg" and not self.cfg.input.image_pkg_dir:
            raise ValueError("data.image_source=pkg needs input.image_pkg_dir")
        return source == "png"

    def _batch_pixels(self, batch, scene):
        """`batch`'s images on the GPU, [B, H, W, 3] in [0, 1]: the loaded ones, or
        (`data.image_source=pkg`) the frames `image_index` of `scene`'s JPEG package,
        decoded with nvjpeg."""
        if "image" in batch:
            return batch["image"].to(self.device, non_blocking=True) / 255.0
        from torchvision.io import decode_jpeg
        blob, off = self._image_pkg(scene.name)
        data = [torch.from_numpy(np.array(blob[off[v]:off[v + 1]])) for v in batch["image_index"].tolist()]
        imgs = torch.stack(decode_jpeg(data, device=self.device))       # [B, 3, H, W] uint8
        if imgs.shape[1] != 3 or tuple(imgs.shape[2:]) != batch_hw(batch):
            raise RuntimeError(f"{scene.name}: package frames {tuple(imgs.shape[1:])} != 3 x {batch_hw(batch)}")
        return imgs.permute(0, 2, 3, 1).float() / 255.0

    def _split_ref(self, feat):
        """`input.image_source=convnext`: the DL3DV loader appends [ref view, ref u, ref v]
        as the 3 last channels of `feat`. Returns (feat without them, ref [N, 3] fp32 or None)."""
        if self.cfg.input.image_source != "convnext":
            return feat, None
        return feat[:, :-3], feat[:, -3:].float()

    def _image_features(self, scene, ref, exclude=None, aug=None, generator=None, return_views=False):
        """Per-point ConvNeXt features [N, 292] (291 + 'no view' flag) for the points with
        reference info `ref` [N, 3] (view, u, v): the distinct reference views are read
        from the scene's JPEG package, decoded on the GPU and encoded; points whose
        reference view is in `exclude` (parser indices: the step's targets) get zeros +
        flag 1. Also returns the number of views encoded."""
        from torchvision.io import decode_jpeg
        view = ref[:, 0].round().long()
        views = torch.unique(view)
        if exclude is not None and len(exclude):
            views = views[~torch.isin(views, torch.as_tensor(exclude, device=views.device))]
        blob, off = self._image_pkg(scene.name)
        vlist = views.tolist()
        data = [torch.from_numpy(np.array(blob[off[v]:off[v + 1]])) for v in vlist]
        imgs = decode_jpeg(data, device=self.device) if data else []
        # view -> slot (-1 = not encoded)
        lut = torch.full((int(view.max().item()) + 1,), -1, dtype=torch.long, device=view.device)
        lut[views] = torch.arange(len(views), device=view.device)
        slot = lut[view]
        uv = ref[:, 1:3]
        info = None
        if aug is not None and len(imgs):
            # (037) Train only (the caller passes `aug`): every random draw happens here, before
            # the encoder, so its gradient checkpoints recompute the same chunks in backward.
            # Photometric / degradation only: the views keep their geometry, so the uv are unchanged.
            from data.image_augment import augment_views, sample_views
            orig = imgs
            H, W = imgs[0].shape[1:]
            vparams = sample_views(aug, len(imgs), H, W, generator=generator)
            imgs = augment_views(imgs, aug, vparams, generator=generator)
            info = dict(views=vlist, orig=orig, imgs=imgs, vparams=vparams, slot=slot, uv=uv)
        with self._autocast():
            f = self.model.image_encoder(imgs, slot, uv)
        flag = (slot < 0).to(f.dtype)[:, None]
        if return_views:
            return torch.cat([f, flag], dim=1), len(vlist), info
        return torch.cat([f, flag], dim=1), len(vlist)

    def _cat_image_feat(self, base, img):
        """[point image features | encoder features + flag]: in base's dtype, or bf16 with
        `input.image_stream_feat_bf16` (the encoder then returns bf16)."""
        dt = torch.bfloat16 if getattr(self, "_feat_bf16", False) else base.dtype
        return torch.cat([base.to(dt), img.to(dt)], dim=1)

    def _sample_image_aug(self):
        """(037) One global draw of `augment_image` for a training micro-batch (None = off)."""
        cfg = self.cfg.get("augment_image")
        if cfg is None or not cfg.enabled:
            return None
        from data.image_augment import sample_global
        return sample_global(cfg)

    def _tick(self, name):
        """`trainer.time_sections`: add the wall time since the last tick to section `name`."""
        if not self.cfg.trainer.time_sections:
            return
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        now = time.perf_counter()
        self._times[name] = self._times.get(name, 0.0) + now - self._t_last
        self._t_last = now

    def _set_encoder_frozen(self):
        """`backbone.freeze_steps`: Utonia encoder without gradients before that step."""
        bb = self.cfg.get("backbone")
        every = 1 if bb is None else bb.get("update_every", 1)
        if bb is None or bb.name == "litept" or (bb.freeze_steps <= 0 and every <= 1):
            return
        frozen = self.step < bb.freeze_steps or (every > 1 and self.step % every != 0)
        if getattr(self, "_encoder_frozen", None) != frozen:
            for p in self.model.backbone.encoder.parameters():
                p.requires_grad_(not frozen)
            self._encoder_frozen = frozen
            if self.is_main and (every <= 1 or self.step <= bb.freeze_steps):
                print(f"[step {self.step}] Utonia encoder {'frozen' if frozen else 'trainable'}")

    def build_optimizer(self):
        # The model's weights are the only trainable parameters; `means` are a
        # fixed input.
        opt_cfg = self.cfg.optimizer
        if self.cfg.input.image_source != "none" and opt_cfg.name != "muon":
            raise NotImplementedError("input.image_source=convnext: only optimizer.name=muon has its LR group")
        if opt_cfg.name == "adamw" and self._utonia_cfg() is not None:
            # Pretrained Utonia encoder at lr x backbone.lr_mult, the rest at lr.
            enc = list(self.model.backbone.encoder.parameters())
            enc_ids = {id(p) for p in enc}
            rest = [p for p in self.model.parameters() if id(p) not in enc_ids]
            max_lr = [opt_cfg.lr, opt_cfg.lr * self.cfg.backbone.lr_mult]
            self.optimizer = torch.optim.AdamW(
                [dict(params=rest, lr=max_lr[0]), dict(params=enc, lr=max_lr[1])], weight_decay=opt_cfg.weight_decay
            )
        elif opt_cfg.name == "adamw":
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(), lr=opt_cfg.lr, weight_decay=opt_cfg.weight_decay
            )
            max_lr = opt_cfg.lr
        elif opt_cfg.name == "muon":
            self.optimizer, max_lr = self._build_muon(opt_cfg)
        else:
            raise ValueError(f"optimizer.name must be adamw or muon, got {opt_cfg.name!r}")
        if opt_cfg.schedule == "wsd":
            self._build_wsd(opt_cfg, max_lr)
            return
        if opt_cfg.schedule != "onecycle":
            raise ValueError(f"optimizer.schedule must be onecycle or wsd, got {opt_cfg.schedule!r}")
        # Linear warmup from `warmup_start_ratio * lr` to `lr` over the first
        # `warmup_pct` of training, then cosine decay to `final_lr_ratio * lr`.
        # Stepped once per training step. Adam's betas / Muon's momentum are
        # left fixed. `max_lr` is per param group with Muon.
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=max_lr,
            total_steps=self.cfg.trainer.num_steps,
            pct_start=opt_cfg.warmup_pct,
            anneal_strategy="cos",
            cycle_momentum=False,
            div_factor=1.0 / opt_cfg.warmup_start_ratio,
            final_div_factor=opt_cfg.warmup_start_ratio / opt_cfg.final_lr_ratio,
        )

    def _build_wsd(self, opt_cfg, max_lr):
        """(2026-12-05) `optimizer.schedule=wsd`: a LambdaLR with `core.lr_schedule.wsd_factor` (warmup,
        constant peak, decay over the last `decay_frac`), times a 0 -> 1 ramp after `backbone.freeze_steps`
        for the Utonia encoder's groups when `encoder_ramp_steps` > 0. Stepped once per training step,
        like OneCycleLR; its state (step count, peak LRs) is saved in the checkpoint."""
        from core.lr_schedule import wsd_factor, ramp_factor
        groups = self.optimizer.param_groups
        peaks = list(max_lr) if isinstance(max_lr, (list, tuple)) else [max_lr] * len(groups)
        assert len(peaks) == len(groups), (len(peaks), len(groups))
        for g, lr in zip(groups, peaks):
            g["lr"] = lr   # LambdaLR's base LR = the group's peak
        total = self.cfg.trainer.num_steps
        warmup = opt_cfg.warmup_steps if opt_cfg.warmup_steps > 0 else int(round(opt_cfg.warmup_pct * total))
        decay_start = total - int(round(opt_cfg.decay_frac * total))
        if not 0 <= warmup <= decay_start <= total:
            raise ValueError(f"optimizer.schedule=wsd: need warmup {warmup} <= decay start {decay_start} <= {total}")
        bb = self.cfg.get("backbone")
        freeze = bb.freeze_steps if bb is not None else 0
        ramp = opt_cfg.encoder_ramp_steps
        if ramp > 0 and opt_cfg.name != "muon":
            raise ValueError("optimizer.encoder_ramp_steps needs optimizer.name=muon (tagged encoder groups)")

        def factor(step, enc):
            f = wsd_factor(step, total, warmup, opt_cfg.decay_frac, opt_cfg.decay_shape,
                           opt_cfg.warmup_start_ratio, opt_cfg.final_lr_ratio)
            return f * ramp_factor(step, freeze, ramp) if enc else f

        enc_flags = [str(g.get("tag", "")).startswith("encoder_") for g in groups]
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, [lambda s, e=e: factor(s, e) for e in enc_flags])
        if self.is_main:
            print(f"LR schedule wsd: warmup {warmup} steps from x{opt_cfg.warmup_start_ratio:g}, constant until step "
                  f"{decay_start}, {opt_cfg.decay_shape} decay over {total - decay_start} steps to "
                  f"x{opt_cfg.final_lr_ratio:g} at step {total - 1}"
                  + (f"; Utonia groups ({sum(enc_flags)}) ramp 0 -> 1 over steps {freeze}-{freeze + ramp}"
                     if ramp > 0 else ""))

    def _build_muon(self, opt_cfg):
        """Muon on the hidden `nn.Linear` weights of the backbone, feature
        MLP and head MLP; AdamW (same betas / eps as `torch.optim.AdamW`) on everything else:
        biases and norms (1-D), the sparse-conv kernels (5-D; Muon would
        orthogonalize their last two dims only), the feature MLP's first layer
        (input layer), the input -> head skip projection (reads the input) and
        the GS head (output layer, carries the init scale / opacity in its bias). Returns the optimizer and the per-group peak LRs.
        Groups: [adamw, muon, muon qkv] (+ with Utonia: [encoder adamw] and, with
        backbone.encoder_optim=muon, [encoder muon, encoder muon qkv] at x lr_mult)."""
        from others.muon_optimizer import Muon

        model = self.model
        hidden = []  # (name, nn.Linear) whose weight goes to Muon
        encoder = getattr(model.backbone, "encoder", None) if self._utonia_cfg() is not None else None
        encoder_params = list(encoder.parameters()) if encoder is not None else []
        enc_hidden = []  # Utonia encoder Linears for Muon (backbone.encoder_optim=muon)
        if encoder is None:
            for name, m in model.backbone.named_modules():
                if isinstance(m, nn.Linear):
                    hidden.append((f"backbone.{name}", m))
        else:
            enc_optim = self.cfg.backbone.encoder_optim
            if enc_optim not in ("muon", "adamw"):
                raise ValueError(f"backbone.encoder_optim must be muon or adamw, got {enc_optim!r}")
            if enc_optim == "muon":
                # Hidden Linears only: the stem (embedding.stem.linear) reads the 9 input channels.
                enc_hidden = [(n, m) for n, m in encoder.named_modules()
                              if isinstance(m, nn.Linear) and not n.startswith("embedding.")]
        if model.feature_mlp is not None:
            linears = [(f"feature_mlp.{n}", m) for n, m in model.feature_mlp.named_modules() if isinstance(m, nn.Linear)]
            hidden += linears[1:]
        if model.image_mlp is not None:
            linears = [(f"image_mlp.{n}", m) for n, m in model.image_mlp.named_modules() if isinstance(m, nn.Linear)]
            hidden += linears[1:]
        if model.head_mlp is not None:
            hidden += [(f"head_mlp.{n}", m) for n, m in model.head_mlp.named_modules() if isinstance(m, nn.Linear)]
        if model.image_xattn is not None:
            # (040) Its hidden Linears (query, attention, MLPs, output); the level projections read the
            # image features and stay on AdamW unless muon_extend (as the image MLP's first layer).
            hidden += [(f"image_xattn.{n}", m) for n, m in model.image_xattn.named_modules()
                       if isinstance(m, nn.Linear) and not n.startswith("level_proj.")]
        neck = getattr(model, "neck", None)
        if neck is not None:
            # (041) Every Linear of the neck is hidden (d -> d): the blocks' conv-PE Linear, fused qkv
            # (-> muon_qkv), attention / MLP Linears, the pooling and read-back projections.
            hidden += [(f"neck.{n}", m) for n, m in neck.named_modules() if isinstance(m, nn.Linear)]
        # (039) optimizer.muon_extend: Muon on every weight it can take (see OptimizerConfig).
        extend = opt_cfg.get("muon_extend", False)
        x_conv, x_enc_conv, x_cnx = [], [], []   # flattened-conv / Utonia conv / ConvNeXt Muon weights
        if extend:
            if encoder is not None:   # the hypercolumn projections (new, hidden)
                hidden += [(f"backbone.{n}", m) for n, m in model.backbone.named_modules()
                           if isinstance(m, nn.Linear) and not n.startswith("encoder.")]
                for n, m in encoder.named_modules():
                    w = getattr(m, "weight", None)
                    if n.startswith("embedding.") or w is None or w.ndim != 5 or not hasattr(m, "kernel_size"):
                        continue
                    if tuple(w.shape) != (m.out_channels, *m.kernel_size, m.in_channels):
                        raise ValueError(f"optimizer.muon_extend: sparse conv {n} has weight {tuple(w.shape)}, "
                                         f"expected [out, k, k, k, in] (spconv FILTER_HWIO=False)")
                    x_enc_conv.append(w)
            if neck is not None:   # (041) the neck blocks' sparse-conv kernels, flattened, at the main Muon LR
                for n, m in neck.named_modules():
                    w = getattr(m, "weight", None)
                    if w is None or w.ndim != 5 or not hasattr(m, "kernel_size"):
                        continue
                    if tuple(w.shape) != (m.out_channels, *m.kernel_size, m.in_channels):
                        raise ValueError(f"optimizer.muon_extend: neck sparse conv {n} has weight {tuple(w.shape)}, "
                                         f"expected [out, k, k, k, in] (spconv FILTER_HWIO=False)")
                    x_conv.append(w)
            if model.image_mlp is not None:
                first = next(m for m in model.image_mlp.modules() if isinstance(m, nn.Linear))
                hidden.append(("image_mlp.0", first))
            if model.image_xattn is not None:   # (040) the per-level token projections (read the image features)
                hidden += [(f"image_xattn.level_proj.{i}", m) for i, m in enumerate(model.image_xattn.level_proj)]
            img_enc_x = getattr(model, "image_encoder", None)
            if img_enc_x is not None and hasattr(img_enc_x, "levels"):
                # (040) plain encoder: every conv but the first (which reads the pixels), flattened
                convs = [m for m in img_enc_x.levels.modules() if isinstance(m, nn.Conv2d)]
                x_conv += [m.weight for m in convs[1:]]
            elif img_enc_x is not None:
                from models.image_encoder import ConvNeXtLayer
                for n, m in img_enc_x.stages.named_modules():
                    if isinstance(m, ConvNeXtLayer):
                        x_cnx += [m.pointwise_conv1.weight, m.pointwise_conv2.weight]
                for st in list(img_enc_x.stages)[1:]:   # stage >= 2: LN, conv 2x2 / 2 (hidden)
                    x_cnx += [m.weight for m in st.downsample_layers if isinstance(m, nn.Conv2d)]
                stem = getattr(img_enc_x, "fullres", None)
                if stem is not None:   # its convs after the first (which reads the pixels)
                    x_conv += [m.weight for m in list(stem.convs)[1:] if isinstance(m, nn.Conv2d)]
        x_ids = {id(p) for p in x_conv + x_enc_conv + x_cnx}
        # Fused Q/K/V (`Linear(C, 3C)`): orthogonalize each C x C block on its own.
        qkv = [m.weight for n, m in hidden if n.endswith(".qkv")]
        muon = [m.weight for n, m in hidden if not n.endswith(".qkv")]
        muon_ids = {id(p) for p in qkv + muon}
        encoder_ids = {id(p) for p in encoder_params}
        adamw = [p for p in model.parameters()
                 if id(p) not in muon_ids and id(p) not in encoder_ids and id(p) not in x_ids]

        muon_lr = opt_cfg.muon_lr if opt_cfg.muon_lr is not None else opt_cfg.lr
        muon_group = dict(
            use_muon=True,
            lr=muon_lr,
            weight_decay=opt_cfg.weight_decay,
            momentum=opt_cfg.muon_momentum,
            polar_express_steps=opt_cfg.muon_polar_steps,
            update_scale=opt_cfg.muon_update_scale,
        )
        img_enc = getattr(model, "image_encoder", None)
        # The pretrained ConvNeXt's own group; (040) the plain encoder is new and trains in the main groups.
        img_params = list(img_enc.stages.parameters()) if img_enc is not None and hasattr(img_enc, "stages") else []
        img_ids = {id(p) for p in img_params}
        adamw = [p for p in adamw if id(p) not in img_ids]
        img_params = [p for p in img_params if id(p) not in x_ids]   # (039) minus ConvNeXt's Muon weights
        # (036) Split GS head: one AdamW group per output type at lr x head_lr_mult.
        head_groups, head_mult = [], dict(opt_cfg.head_lr_mult)
        if head_mult and model.heads is None:
            raise ValueError("optimizer.head_lr_mult needs head.split=true")
        if model.heads is not None:
            named = dict(model.heads.items())
            if model.offset_head is not None:
                named["offsets"] = model.offset_head
            unknown = set(head_mult) - set(named)
            if unknown:
                raise ValueError(f"optimizer.head_lr_mult: unknown groups {sorted(unknown)} (have {sorted(named)})")
            for name, module in named.items():
                lr_g = opt_cfg.lr * float(head_mult.get(name, 1.0))
                head_groups.append((lr_g, dict(params=list(module.parameters()), use_muon=False, lr=lr_g,
                                               weight_decay=opt_cfg.weight_decay, tag=f"head_{name}")))
            head_ids = {id(p) for _, g in head_groups for p in g["params"]}
            adamw = [p for p in adamw if id(p) not in head_ids]
        # (036) Fusion MLPs (head_mlp, image_mlp): their weight matrices with their own weight decay.
        fusion_groups, fusion_wd = [], opt_cfg.fusion_weight_decay
        if fusion_wd is not None:
            fusion = {id(m.weight) for mlp in (model.head_mlp, model.image_mlp, model.image_xattn, neck) if mlp is not None
                      for m in mlp.modules() if isinstance(m, nn.Linear)}
            f_muon, muon = [p for p in muon if id(p) in fusion], [p for p in muon if id(p) not in fusion]
            f_adamw, adamw = [p for p in adamw if id(p) in fusion], [p for p in adamw if id(p) not in fusion]
            if f_adamw:
                fusion_groups.append((opt_cfg.lr, dict(params=f_adamw, use_muon=False, lr=opt_cfg.lr,
                                                       weight_decay=fusion_wd, tag="fusion_adamw")))
            if f_muon:
                fusion_groups.append((muon_lr, dict(params=f_muon, **{**muon_group, "weight_decay": fusion_wd},
                                                    tag="fusion_muon")))
        groups = [
            dict(params=adamw, use_muon=False, lr=opt_cfg.lr, weight_decay=opt_cfg.weight_decay, tag="adamw"),
            dict(params=muon, **muon_group, tag="muon"),
            dict(params=qkv, muon_chunks=3, **muon_group, tag="muon_qkv"),
        ]
        max_lrs = [opt_cfg.lr, muon_lr, muon_lr]
        if x_conv:   # (039) new hidden convs (full-resolution stem), flattened
            groups.append(dict(params=x_conv, **muon_group, muon_flatten=True, tag="muon_conv"))
            max_lrs.append(muon_lr)
        for lr_g, g in head_groups + fusion_groups:
            groups.append(g)
            max_lrs.append(lr_g)
        if self.is_main and (head_groups or fusion_groups):
            print("Optimizer groups (036): " + ", ".join(
                f"{g['tag']} {sum(p.numel() for p in g['params'])} params lr {lr_g:g} wd {g['weight_decay']:g}"
                for lr_g, g in head_groups + fusion_groups))
        if encoder_params:
            # Pretrained Utonia encoder at backbone.lr_mult x the normal LRs.
            mult = self.cfg.backbone.lr_mult
            enc_qkv = [m.weight for n, m in enc_hidden if n.endswith(".qkv")]
            enc_muon = [m.weight for n, m in enc_hidden if not n.endswith(".qkv")]
            enc_muon_ids = {id(p) for p in enc_qkv + enc_muon}
            enc_adamw = [p for p in encoder_params if id(p) not in enc_muon_ids and id(p) not in x_ids]
            enc_lr = opt_cfg.lr * mult
            groups.append(dict(params=enc_adamw, use_muon=False, lr=enc_lr, weight_decay=opt_cfg.weight_decay,
                               tag="encoder_adamw"))
            max_lrs.append(enc_lr)
            if enc_hidden:
                enc_muon_group = {**muon_group, "lr": muon_lr * mult}
                groups.append(dict(params=enc_muon, **enc_muon_group, tag="encoder_muon"))
                groups.append(dict(params=enc_qkv, muon_chunks=3, **enc_muon_group, tag="encoder_muon_qkv"))
                max_lrs += [muon_lr * mult, muon_lr * mult]
            if x_enc_conv:   # (039) Utonia's sparse-conv kernels, flattened [out, k^3 * in]
                groups.append(dict(params=x_enc_conv, **{**muon_group, "lr": muon_lr * mult}, muon_flatten=True,
                                   tag="encoder_conv_muon"))
                max_lrs.append(muon_lr * mult)
        if img_params:
            # Pretrained ConvNeXt (input.image_source=convnext): AdamW at lr x image_encoder_lr_mult.
            img_lr = opt_cfg.lr * self.cfg.input.image_encoder_lr_mult
            groups.append(dict(params=img_params, use_muon=False, lr=img_lr, weight_decay=opt_cfg.weight_decay,
                               tag="convnext"))
            max_lrs.append(img_lr)
            if x_cnx:   # (039) ConvNeXt's pointwise Linears + downsampling conv at muon_lr x image_encoder_lr_mult
                cnx_lr = muon_lr * self.cfg.input.image_encoder_lr_mult
                groups.append(dict(params=x_cnx, **{**muon_group, "lr": cnx_lr}, muon_flatten=True,
                                   tag="convnext_muon"))
                max_lrs.append(cnx_lr)
            if self.is_main:
                print(f"ConvNeXt image encoder: AdamW {len(img_params)} tensors, "
                      f"{sum(p.numel() for p in img_params) / 1e6:.2f}M params, lr {img_lr:g}")
        optimizer = Muon(groups, adamw_betas=(0.9, 0.999), adamw_eps=1e-8)
        optimizer.set_parameter_names(model.named_parameters())
        if self.is_main:
            count = lambda ps: sum(p.numel() for p in ps)
            print(
                f"Muon: {len(muon) + len(qkv)} matrices ({len(qkv)} fused qkv), "
                f"{count(muon + qkv) / 1e6:.2f}M params, lr {muon_lr:g}, update_scale {opt_cfg.muon_update_scale}; "
                f"AdamW: {len(adamw)} tensors, {count(adamw) / 1e6:.2f}M params, lr {opt_cfg.lr:g}"
            )
        if self.is_main and extend:
            count = lambda ps: sum(p.numel() for p in ps)
            print(f"(039) muon_extend: + Utonia convs {len(x_enc_conv)} ({count(x_enc_conv) / 1e6:.2f}M), "
                  f"ConvNeXt {len(x_cnx)} ({count(x_cnx) / 1e6:.2f}M), stem convs {len(x_conv)} "
                  f"({count(x_conv) / 1e3:.1f}k), hypercolumn + image MLP input in the Muon lists")
        if self.is_main and encoder_params:
            count = lambda ps: sum(p.numel() for p in ps)
            msg = f"Utonia encoder: AdamW {len(enc_adamw)} tensors, {count(enc_adamw) / 1e6:.2f}M params, lr {enc_lr:g}"
            if enc_hidden:
                msg += (f"; Muon {len(enc_muon) + len(enc_qkv)} matrices ({len(enc_qkv)} fused qkv), "
                        f"{count(enc_muon + enc_qkv) / 1e6:.2f}M params, lr {muon_lr * mult:g}")
            print(msg)
        return optimizer, max_lrs

    def build_dataloaders(self):
        data_cfg = self.cfg.data
        if self.multi_scene:
            mcmc = self.cfg.input.source == "mcmc"
            if not data_cfg.scene_root or (mcmc and not data_cfg.gaussian_ckpt_template):
                raise ValueError("data.scenes needs data.scene_root (and data.gaussian_ckpt_template with input.source=mcmc)")
            unknown = set(data_cfg.scene_parser) - set(data_cfg.scenes)
            if unknown:
                raise ValueError(f"data.scene_parser has scenes not in data.scenes: {sorted(unknown)}")
            self.scenes = [
                self._build_scene(name, OmegaConf.merge(data_cfg.parser, {
                    "data_dir": str(Path(data_cfg.scene_root) / name),
                    "gaussian_ckpt_path": data_cfg.gaussian_ckpt_template.format(scene=name) if mcmc else None,
                }, data_cfg.scene_parser.get(name, {})))
                for name in data_cfg.scenes
            ]
            # A random scene per batch (per rank); endless, so no epochs.
            self.train_loader = DataLoader(
                _MultiSceneDataset([scene.train_dataset for scene in self.scenes]),
                collate_fn=_collate_camera_batch,
                batch_sampler=_RandomSceneBatchSampler(
                    [len(scene.train_dataset) for scene in self.scenes], data_cfg.train_batch_size,
                    positions=self._view_positions(), clusters=self._view_clusters(),
                    per_cluster=self.cfg.data.train_views_per_cluster,
                ),
                num_workers=data_cfg.train_num_workers,
                pin_memory=data_cfg.train_pin_memory,
            )
            return

        scene = self._build_scene(Path(data_cfg.parser.data_dir).name, data_cfg.parser)
        self.scenes = [scene]
        # Each rank draws a disjoint shard of the views every epoch.
        if self.world_size > 1:
            self.train_sampler = DistributedSampler(
                scene.train_dataset, shuffle=data_cfg.train_shuffle, drop_last=data_cfg.train_drop_last
            )
        self.train_loader = DataLoader(
            scene.train_dataset,
            collate_fn=_collate_camera_batch,
            batch_size=data_cfg.train_batch_size,
            num_workers=data_cfg.train_num_workers,
            shuffle=data_cfg.train_shuffle if self.train_sampler is None else False,
            sampler=self.train_sampler,
            pin_memory=data_cfg.train_pin_memory,
            drop_last=data_cfg.train_drop_last,
        )

    def _build_scene(self, name, parser_cfg):
        if self.cfg.head.scale_ref != "none" or self.cfg.input.scale_ref_feature:
            raise NotImplementedError("head.scale_ref / input.scale_ref_feature are implemented for the DL3DV trainer only")
        if self.cfg.input.backbone_input != "default":
            raise NotImplementedError("input.backbone_input=utonia is implemented for the DL3DV trainer only")
        data_cfg = self.cfg.data
        parser = Parser(parser_cfg)
        train_dataset = Dataset(parser, DatasetConfig(
            split="train",
            patch_size=data_cfg.train_patch_size,
            load_depths=data_cfg.train_load_depths,
            load_images=self._load_images(),
        ))
        eval_dataset = Dataset(parser, DatasetConfig(
            split="val",
            patch_size=data_cfg.eval_patch_size,
            load_depths=data_cfg.eval_load_depths,
            load_images=self._load_images(),
        ))
        eval_loader = DataLoader(
            eval_dataset,
            collate_fn=_collate_camera_batch,
            batch_size=data_cfg.eval_batch_size,
            num_workers=data_cfg.eval_num_workers,
            shuffle=data_cfg.eval_shuffle,
            pin_memory=data_cfg.eval_pin_memory,
            drop_last=data_cfg.eval_drop_last,
        )

        # Input points: the reference checkpoint's Gaussians (mcmc) or the EDGS
        # initialization (edgs, already in the parser's normalized frame).
        image_feat = None
        fixed_pos_radius = None
        scene_stats = None          # (mu, sigma) of all valid scene points (EDGS)
        if self.cfg.input.pos_radius not in ("percentile", "sigma"):
            raise ValueError(f"input.pos_radius must be percentile or sigma, got {self.cfg.input.pos_radius!r}")
        if self.cfg.input.sky and self.cfg.input.source != "edgs":
            raise ValueError("input.sky needs input.source=edgs")
        if self.cfg.head.sky_sh0_only and not self.cfg.input.sky:
            raise ValueError("head.sky_sh0_only needs input.sky")
        if self.cfg.input.source == "edgs":
            edgs_dir = self.cfg.input.edgs_dir.format(scene=name)
            input_cfg = self.cfg.input
            if name in input_cfg.scene_max_points:
                input_cfg = OmegaConf.merge(input_cfg, {"max_points": input_cfg.scene_max_points[name]})
            edgs = load_edgs_points(input_cfg, edgs_dir, parser, train_dataset.indices)
            means, image_feat = edgs["means"], edgs["features"]
            rgb = torch.from_numpy(edgs["rgb"])
            info = edgs["info"]
            if input_cfg.sky:
                # The sky flag is the last feature channel (into the feature MLP,
                # unstandardized); it also marks the sky rows downstream.
                flag = edgs["is_sky"].astype(np.float32)[:, None]
                image_feat = flag if image_feat is None else np.concatenate([image_feat, flag], 1)
            print(f"[{name}] sky points: {info['num_sky']}")
            scene_stats = (edgs["scene_mu"], edgs["scene_sigma"])
            if "complexity_median_used" in info:
                print(f"[{name}] subset {info['subset']}: median complexity {info['complexity_median_used']:.3f} "
                      f"(all valid scene points {info['complexity_median_all']:.3f})")
            print(
                f"[{name}] EDGS points from {edgs_dir}: {info['num_used']} used of "
                f"{info['num_valid']} valid / {info['num_total']}; reprojection into the "
                f"reference view: median {info['align_median_px']:.2f} px, p90 {info['align_p90_px']:.2f} px"
                + (f"; features {edgs['feature_dims']}" if edgs["feature_dims"] else "")
            )
        else:
            if parser.gaussian_means is None:
                raise ValueError(f"{name}: data.parser.gaussian_ckpt_path must be set")
            means = parser.gaussian_means

        # Drop far-away outlier points (MCMC puts a few up to ~9000 units out on bonsai)
        # so the voxelized cloud fits LitePT's serialization limit of 2^16 voxels
        # per axis (`Point.serialization`'s `depth <= 16` assert). All per-point
        # arrays are filtered with the same mask to stay aligned.
        half_extent = (2**16 - 1) * self.cfg.trainer.point_grid_size / 2
        # Training augmentation can rotate/scale the cloud (and shift the grid
        # by up to a voxel), so leave room for its worst-case extent.
        if self.cfg.augment.enabled:
            half_extent = (half_extent - self.cfg.trainer.point_grid_size) / max_expansion(self.cfg.augment)
        keep = (np.abs(means - np.median(means, axis=0)) < half_extent).all(axis=1)
        print(f"[{name}] Removed {(~keep).sum()} / {len(keep)} outlier points")

        if self.cfg.input.source == "edgs":
            means = torch.from_numpy(means[keep])
            rgb = rgb[torch.from_numpy(keep)]
        else:
            for attr_name in ("means", "scales", "quats", "opacities", "sh0", "shN"):
                attr = f"gaussian_{attr_name}"
                setattr(parser, attr, getattr(parser, attr)[keep])
            means = torch.from_numpy(parser.gaussian_means).float()
            # Degree-0 SH to RGB: `sh0 * C0 + 0.5`, with C0 the l=0 SH basis constant.
            sh0 = torch.from_numpy(parser.gaussian_sh0).float()[:, 0, :]
            rgb = (sh0 * 0.28209479177387814 + 0.5).clamp(0.0, 1.0)

        parts = [rgb] if self.direct_channels else []
        if image_feat is not None:
            parts.append(torch.from_numpy(image_feat[keep]))
        feat = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]

        # Every scene must give the model the same input width.
        channels = 0 if image_feat is None else image_feat.shape[1]
        if self.feature_channels is not None and channels != self.feature_channels:
            raise ValueError(f"[{name}] {channels} feature channels, other scenes have {self.feature_channels}")
        self.feature_channels = channels

        if self.cfg.input.pos_radius == "sigma":
            # |mu| + k sigma of the scene points, in the scene frame: of ALL valid ones
            # with EDGS (independent of the subset drawn), else of the loaded points
            # (sky rows, flagged in the last channel, excluded).
            if scene_stats is not None:
                mu, sigma = torch.from_numpy(scene_stats[0]), torch.tensor(scene_stats[1], dtype=torch.float64)
            else:
                pts = means[feat[:, -1] < 0.5] if self.cfg.input.sky else means
                mu = pts.double().mean(0)
                sigma = ((pts.double() - mu) ** 2).sum(1).mean().div(3).sqrt()
            fixed_pos_radius = float(mu.norm() + self.cfg.input.pos_sigma_k * sigma)
            print(f"[{name}] PE radius |mu| + {self.cfg.input.pos_sigma_k:g} sigma = {mu.norm():.4f} + "
                  f"{self.cfg.input.pos_sigma_k:g} x {sigma:.4f} = {fixed_pos_radius:.4f}")

        if self.device.type == "cuda":
            means = means.pin_memory()
            feat = feat.pin_memory()
        return Scene(name, parser, train_dataset, eval_dataset, eval_loader, means, feat,
                     fixed_pos_radius=fixed_pos_radius)

    def train(self):
        train_iter = self._train_batches()
        self.model.train()

        # Eval metrics, set up as in `simple_trainer.py` so numbers are comparable
        # with the MCMC baseline.
        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(self.device)
        self.psnr = PeakSignalNoiseRatio(data_range=1.0).to(self.device)
        self.lpips = LearnedPerceptualImagePatchSimilarity(net_type="vgg", normalize=False)
        self.lpips = self.lpips.to(self.device)

        num_steps = self.cfg.trainer.num_steps
        if self.cfg.trainer.grad_accum_steps < 1:
            raise ValueError(f"trainer.grad_accum_steps must be >= 1, got {self.cfg.trainer.grad_accum_steps}")
        if self.cfg.trainer.frustum_cull not in ("none", "subset", "full"):
            raise ValueError(f"trainer.frustum_cull must be none, subset or full, got {self.cfg.trainer.frustum_cull!r}")
        if self.cfg.trainer.frustum_cull != "none" and self.cfg.input.pos_clamp_percentile > 0:
            raise ValueError("trainer.frustum_cull with input.pos_clamp_percentile > 0: the clamp radius would follow the culled cloud")
        if self.cfg.trainer.random_bkgd_mode not in ("color", "pixel"):
            raise ValueError(f"trainer.random_bkgd_mode must be color or pixel, got {self.cfg.trainer.random_bkgd_mode!r}")
        if self.cfg.trainer.amp not in ("none", "bf16"):
            raise ValueError(f"trainer.amp must be none or bf16, got {self.cfg.trainer.amp!r}")
        snapshot_steps = self.cfg.trainer.memory_snapshot_steps
        if snapshot_steps:
            torch.cuda.memory._record_memory_history(max_entries=500_000)
        for self.step in range(self.start_step, num_steps):
            batches = []
            for _ in range(self.cfg.trainer.grad_accum_steps):
                batch = next(train_iter)
                scene = self.scenes[int(batch["scene"][0])] if "scene" in batch else self.scenes[0]
                # Unless the loader workers already attached them (DL3DV, `dl3dv.points_in_workers`).
                if "means" not in batch:
                    batch["means"], batch["feat"], batch["pos_radius"], batch["cull_keep_frac"] = self._train_points(scene, batch)
                batch["utonia_scale"] = getattr(scene, "utonia_scale", 1.0)
                batches.append(batch)
            start = time.perf_counter()
            metrics = self.train_step(batches)
            # Wall time of the update (loading excluded, GPU synced by `.item()`s).
            metrics["step_time"] = time.perf_counter() - start
            self.log(metrics, self.step)
            if snapshot_steps and self.step + 1 - self.start_step >= snapshot_steps:
                path = os.path.join(self.cfg.trainer.output_dir, f"memory_snapshot_rank{self.rank}.pickle")
                os.makedirs(self.cfg.trainer.output_dir, exist_ok=True)
                torch.cuda.memory._dump_snapshot(path)
                torch.cuda.memory._record_memory_history(enabled=None)
                print(f"Memory snapshot of {snapshot_steps} steps: {path}")
                break

            # Eval split by scene over the ranks (a single scene: rank 0 only);
            # checkpoints on rank 0 only. The others wait.
            if (self.step + 1) % self.cfg.trainer.eval_every == 0 or self.step == num_steps - 1:
                # Eval has a different memory layout (whole cloud, no grad): hand
                # the training step's cached blocks back first, and the eval's after.
                self._empty_cuda_cache()
                self.model.eval()
                self.eval()
                self.model.train()
                self._empty_cuda_cache()
                self._barrier()

            if (self.step + 1) % self.cfg.trainer.save_every == 0 or self.step == num_steps - 1:
                if self.is_main:
                    self.save_checkpoint()
                self._barrier()

    def _view_positions(self):
        """Camera centers of every scene's training views for the kNN view
        sampler, or None with `data.train_view_sampling="random"`."""
        mode = self.cfg.data.train_view_sampling
        if mode not in ("random", "knn", "cluster"):
            raise ValueError(f"data.train_view_sampling must be random, knn or cluster, got {mode!r}")
        if mode != "knn":
            return None
        return [s.parser.camtoworlds[s.train_dataset.indices][:, :3, 3] for s in self.scenes]

    def _view_clusters(self):
        """Per scene, its training views clustered by viewpoint (`view_clusters`) for
        `data.train_view_sampling="cluster"`, else None. Indices into train_dataset."""
        if self.cfg.data.train_view_sampling != "cluster":
            return None
        per = max(1, int(self.cfg.data.train_views_per_cluster))
        k = math.ceil(self.cfg.data.train_batch_size / per)
        out = [view_clusters(s.parser.camtoworlds[s.train_dataset.indices], k) for s in self.scenes]
        sizes = [len(c) for cl in out for c in cl]
        print(f"view clusters: {k} per scene x {per} views; cluster size median {int(np.median(sizes))}, "
              f"min {min(sizes)}, max {max(sizes)}")
        return out

    def _autocast(self):
        """`torch.autocast` for the model's forward with `trainer.amp="bf16"`."""
        if self.cfg.trainer.amp == "bf16":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def _empty_cuda_cache(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()

    def _train_points(self, scene, batch):
        """Input points of one training micro-batch: (means, feat, PE radius of
        the cloud before culling or None, kept fraction). The scene's fixed
        cloud, frustum-culled to `batch`'s views with `trainer.frustum_cull`.
        `core.trainer_dl3dv` draws a random subset instead."""
        if self.cfg.trainer.frustum_cull == "none":
            return scene.means, scene.feat, scene.fixed_pos_radius, 1.0
        means = scene.means.to(self.device, non_blocking=True)
        keep = self._frustum_mask(means, batch)
        rows = keep.nonzero().squeeze(1).cpu()
        radius = scene.fixed_pos_radius if scene.fixed_pos_radius is not None else self._pe_radius(means)
        return scene.means[rows], scene.feat[rows], radius, len(rows) / len(keep)

    def _pe_radius(self, means):
        """The PE divider `r` of `means` (in the scene frame; augmentation
        scales it by its `s`), None without PE."""
        if self.cfg.input.pos_encoding == "none":
            return None
        return percentile_radius(means, self.cfg.input.pos_percentile)

    def _frustum_mask(self, means, batch):
        """`frustum_mask` with `batch`'s views. Scene frame (before
        augmentation, which moves points and cameras together and so keeps
        visibility)."""
        height, width = batch_hw(batch)
        return frustum_mask(means, batch["camtoworld"], batch["K"], height, width,
                            self.cfg.trainer.cull_margin, self.cfg.trainer.near_plane)

    def _train_batches(self):
        # Re-iterate the loader each epoch (reshuffles). `itertools.cycle` would
        # cache every batch of the first epoch in RAM and replay them unshuffled.
        for epoch in itertools.count():
            if self.train_sampler is not None:
                self.train_sampler.set_epoch(epoch)
            yield from self.train_loader

    def train_step(self, batches):
        """One optimizer update from `len(batches)` micro-batches (gradient
        accumulation, `trainer.grad_accum_steps`): each micro-batch's gradient
        is added with weight 1/len(batches), so the update sees the mean over
        all of them, i.e. the same gradient as one big batch of all their views
        and scenes, at one micro-batch's peak memory."""
        torch.cuda.reset_peak_memory_stats(self.device)
        self._times, self._t_last = {}, time.perf_counter()
        self._set_encoder_frozen()
        self._set_image_encoder_frozen()
        self.optimizer.zero_grad(set_to_none=True)
        weight = 1.0 / len(batches)
        parts = [self._forward_backward(batch, weight, log_image=j == 0) for j, batch in enumerate(batches)]

        def mean(key):
            return sum(p[key] for p in parts) / len(parts)

        l1_sum, ssim_sum, mse_sum, loss_sum = mean("l1"), mean("ssim"), mean("mse"), mean("loss")
        if self.world_size > 1:
            # Average over ranks before clipping, so the clip and the update
            # see the full batch's gradient.
            self._all_reduce_grads()
            # Batch means over all ranks, for logging.
            l1_sum, ssim_sum, mse_sum, loss_sum = self._all_reduce_mean([l1_sum, ssim_sum, mse_sum, loss_sum])
            self._tick("all_reduce")
        skipped = self._unscale_grads() if getattr(self, "_loss_scale", None) is not None else False
        debug = self._fullres_stats() if self._debug_step() else {}
        group_norms = {}
        if skipped:
            self.optimizer.zero_grad(set_to_none=True)
            grad_norm = float("nan")
        elif self.cfg.optimizer.grad_clip > 0 and self.cfg.optimizer.grad_clip_per_group:
            # (036) Each optimizer group clipped on its own; `grad_norm` = the global norm before clipping.
            for i, group in enumerate(self.optimizer.param_groups):
                params = [p for p in group["params"] if p.grad is not None]
                if params:
                    group_norms[group.get("tag", f"group{i}")] = torch.nn.utils.clip_grad_norm_(
                        params, self.cfg.optimizer.grad_clip).item()
            grad_norm = math.sqrt(sum(v * v for v in group_norms.values()))
        elif self.cfg.optimizer.grad_clip > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.cfg.optimizer.grad_clip
            ).item()
        else:
            grad_norm = float("nan")
        lr = self.scheduler.get_last_lr()[0]
        if not skipped:
            self.optimizer.step()
        self.scheduler.step()
        self._tick("optim")

        metrics = {
            **{f"t_{k}": v for k, v in self._times.items()},
            "loss": loss_sum,
            "l1": l1_sum,
            "ssim": ssim_sum,
            **({"perceptual": mean("perceptual")} if self.cfg.trainer.perceptual_lambda > 0.0 else {}),
            "psnr": -10.0 * math.log10(mse_sum),
            "lr": lr,
            "grad_norm": grad_norm,
            **({"loss_scale": self._loss_scale, "skipped_steps": self._skipped_steps}
               if getattr(self, "_loss_scale", None) is not None else {}),
            "sh_degree": parts[0]["sh_degree"],
            "reg": mean("reg"),
            # Mean / max activated scale and mean opacity, to watch for
            # oversized Gaussians.
            "scale_mean": mean("scale_mean"),
            "scale_max": max(p["scale_max"] for p in parts),
            # Gaussians with any axis above the tail threshold.
            "scale_num_big": mean("scale_num_big"),
            "opacity_mean": mean("opacity_mean"),
            # Mean rendered alpha (coverage) over the training views.
            "alpha_mean": mean("alpha_mean"),
            # Input points per forward, and the fraction frustum culling kept.
            "num_points": mean("num_points"),
            "cull_keep_frac": mean("cull_keep_frac"),
            **({"num_ref_views": mean("num_ref_views")} if "num_ref_views" in parts[0] else {}),
            **({k: mean(k) for k in ("offset_abs_mean", "offset_sat_frac")} if "offset_abs_mean" in parts[0] else {}),
            # (036) Split head: per-group gradient norms (weights; into the shared features),
            # shN's cap factor and size, the per-point offset bound.
            **{f"gradnorm/{k}": v for k, v in group_norms.items()},
            # (038) debug monitors (trainer.log_debug_grads): stem gradient / gain, loss-term gradients.
            **debug,
            **{k: v for k, v in parts[0].items() if k.startswith("lossgrad/")},
            **{k: mean(k) for k in parts[0] if k.startswith(("trunk_grad/", "shn_", "offset_bound_", "utonia_", "neck_"))},
            **({k: mean(k) for k in ("pos_radius", "pe_proj_norm") if k in parts[0]}),
            # Sky points (`input.sky`): count per forward, their mean opacity / scale.
            **({k: mean(k) for k in ("num_sky", "sky_opacity_mean", "sky_scale_mean") if all(k in p for p in parts)}),
            "mem_gib": torch.cuda.max_memory_allocated(self.device) / 2**30,
            # Peak held by the caching allocator (allocated + cached blocks); the
            # number to compare against the card's capacity.
            "mem_reserved_gib": torch.cuda.max_memory_reserved(self.device) / 2**30,
        }
        if self.cfg.optimizer.name == "muon" and self.step % self.cfg.trainer.log_train_steps == 0:
            # Muon's polar guard, since the last logged step: matrix updates left
            # out (non-finite / oversized polar factor; each is also logged as a
            # warning) and the largest RMS singular value applied (~1 when healthy).
            report = self.optimizer.pop_guard_report()
            if report is not None:
                metrics["muon_skipped"] = sum(report["skipped"].values())
                metrics["muon_peak_rms"] = report["peak_rms"]
        if parts[0]["image"] is not None:
            metrics["image"] = parts[0]["image"]
            metrics["image_scene"] = self.scenes[int(batches[0]["scene"][0])].name if self.multi_scene else None
        return metrics

    def _forward_backward(self, batch, weight, log_image):
        """Forward + backward of one micro-batch (`train_batch_size` views of one
        scene); adds `weight` x its gradient to the model's `.grad`. Returns its
        loss terms / stats for logging."""
        coord = batch["means"].to(self.device, non_blocking=True)
        # fp16 when the DL3DV loader workers attached them: upcast on the GPU.
        feat = batch["feat"].to(self.device, non_blocking=True).float()
        feat, ref = self._split_ref(feat)
        feat, log_scale_ref = self._split_scale_ref(feat)
        feat, normals = self._split_normals(feat)
        # (037) Image augmentation: one global colour draw per micro-batch, applied identically
        # to the point RGB (P), the reference views (I, + per-view degradations) and the targets (T).
        img_aug = self._sample_image_aug()
        if img_aug is not None and self.direct_channels == 3:
            from data.image_augment import apply_color
            feat = torch.cat([apply_color(feat[:, :3], img_aug), feat[:, 3:]], dim=1)
        scene_coord = coord
        camtoworlds = batch["camtoworld"].to(self.device, non_blocking=True)  # [B, 4, 4]
        # Random similarity transform of points + cameras (identity if
        # `augment.enabled` is False); renders are unchanged, so the targets are.
        coord, camtoworlds, grid_coord, aug_scale, aug_rot = augment_with_rotation(
            self.cfg.augment, coord, camtoworlds, self.cfg.trainer.point_grid_size
        )
        # With frustum culling: the PE radius of the whole (augmented) cloud.
        pos_radius = batch.get("pos_radius")
        if pos_radius is not None:
            pos_radius = pos_radius * aug_scale
        offset = torch.tensor([coord.shape[0]], device=self.device)
        point = Point(
            coord=coord,
            feat=feat,
            grid_size=self.cfg.trainer.point_grid_size,
            offset=offset,
        )
        if grid_coord is not None:
            point["grid_coord"] = grid_coord
        feat_in = feat
        if log_scale_ref is not None:
            # Distances scale with the augmentation's similarity transform.
            log_scale_ref = log_scale_ref + math.log(aug_scale)
            point["log_scale_ref"] = log_scale_ref
            if self.cfg.input.scale_ref_feature:
                # With Utonia the extra channel lands in the image stream ([... | ref | sky]).
                feat_in = point["feat"] = self._scale_ref_input(feat, log_scale_ref)
        self._utonia_input(point, coord, feat_in, normals, aug_rot, batch.get("utonia_scale", 1.0))
        offset_bound = None
        if self.cfg.head.offset_bound_frac > 0:
            # Scene-frame distances (before augmentation) x the augmentation scale.
            offset_bound = self._offset_bound(self.scenes[int(batch["scene"][0])], scene_coord, ref, feat, aug_scale)
            point["offset_bound"] = offset_bound
        if self.cfg.head.offset_sigma_mult > 0:
            offset_bound = point["offset_bound"] = self._offset_bound_sigma(offset_bound, log_scale_ref)
        self._tick("prep")
        num_ref_views = None
        if ref is not None:
            scene = self.scenes[int(batch["scene"][0])]
            targets = np.asarray(scene.train_dataset.indices)[batch["image_id"].numpy()]
            img, num_ref_views = self._image_features(scene, ref, exclude=targets, aug=img_aug)
            point["image_feat"] = self._cat_image_feat(point["image_feat"], img)
            del img   # the concat holds the only copy needed (a full [N, C] tensor otherwise alive all step)

        # Predict raw GS params for every Gaussian once, with activations as in
        # `simple_trainer.py`'s `rasterize_splats`.
        self._tick("image_enc")
        with self._autocast():
            splats = self.model(point, pos_radius=pos_radius)
        splats = self._sky_sh0_only({k: v.float() for k, v in splats.items()}, feat)
        self._tick("model_fwd")
        # Render/backprop one view at a time into a detached copy of the
        # predictions, then push the accumulated gradient through the model in a
        # single backward: same gradients as rendering the whole batch at once,
        # but rasterization memory peaks at one view instead of `B`.
        leaves = {k: v.detach().requires_grad_() for k, v in splats.items()}
        colors = torch.cat([leaves["sh0"], leaves["shN"]], dim=1)
        scales = torch.exp(leaves["scales"])
        opacities = torch.sigmoid(leaves["opacities"])
        # Predicted offsets move the Gaussians off their input points; `coord`
        # itself is fixed input (no gradient).
        means = coord + leaves["offsets"] if "offsets" in leaves else coord

        Ks = batch["K"].to(self.device, non_blocking=True)                    # [B, 3, 3]
        pixel_scene = self.scenes[int(batch["scene"][0])] if "scene" in batch else self.scenes[0]
        pixels = self._batch_pixels(batch, pixel_scene)                       # [B, H, W, 3]
        if img_aug is not None:
            from data.image_augment import apply_color
            pixels = apply_color(pixels, img_aug)                              # (037) T: same colour draw
        if self.step < self.cfg.trainer.low_res_until and self.cfg.trainer.low_res_factor > 1:
            # Low-resolution phase: area-averaged targets, intrinsics scaled with them.
            f = self.cfg.trainer.low_res_factor
            pixels = F.avg_pool2d(pixels.permute(0, 3, 1, 2), f).permute(0, 2, 3, 1).contiguous()
            Ks = Ks.clone()
            Ks[:, :2] /= f
        num_views, height, width = pixels.shape[:3]
        sh_degree = min(self.step // self.cfg.trainer.sh_degree_interval, self.cfg.head.sh_degree)
        ssim_lambda = self.cfg.trainer.ssim_lambda
        # One random view of the batch to log as an image this step (-1: none).
        image_view = (
            random.randrange(num_views)
            if log_image and self.step % self.cfg.trainer.log_train_images_steps == 0
            else -1
        )
        image = None

        # Regularizers, once per step (not per view), as in `simple_trainer.py`.
        # Backpropagated into the leaves first, keeping the activation graph for
        # the per-view render losses below.
        reg = torch.zeros((), device=self.device)
        if self.cfg.trainer.opacity_reg > 0.0:
            reg = reg + self.cfg.trainer.opacity_reg * opacities.mean()
        if self.cfg.trainer.scale_reg > 0.0:
            reg = reg + self.cfg.trainer.scale_reg * scales.mean()
        if self.cfg.trainer.scale_tail_reg > 0.0:
            excess = F.relu(scales - self.cfg.trainer.scale_tail_threshold)
            reg = reg + self.cfg.trainer.scale_tail_reg * excess.sum()
        if reg.requires_grad:
            reg.backward(retain_graph=True)

        loss_sum = reg.item()
        l1_sum = ssim_sum = mse_sum = alpha_sum = perc_sum = 0.0
        lossgrad = {}
        perceptual_lambda = self.cfg.trainer.perceptual_lambda
        if perceptual_lambda > 0.0 and getattr(self, "perceptual", None) is None:
            from models.perceptual_loss import PerceptualLoss
            self.perceptual = PerceptualLoss(self.cfg.trainer.perceptual_weights).to(self.device)
        per_call = max(1, self.cfg.trainer.render_views_per_call)
        for i in range(0, num_views, per_call):
            i1 = min(num_views, i + per_call)
            n = i1 - i   # views in this call; every term below is their mean, weighted n / num_views
            render, alpha, _ = rasterization(
                means=means,
                quats=leaves["quats"],  # normalized inside `rasterization`
                scales=scales,
                opacities=opacities,
                colors=colors,
                viewmats=torch.linalg.inv(camtoworlds[i:i1]),
                Ks=Ks[i:i1],
                width=width,
                height=height,
                sh_degree=sh_degree,
                near_plane=self.cfg.trainer.near_plane,
                far_plane=self.cfg.trainer.far_plane,
            )
            # Rendered over black; composite over a random color (per view, as
            # `simple_trainer.py` does for `random_bkgd`, or per pixel).
            if self.cfg.trainer.random_bkgd:
                bkgd_shape = (n, 1, 1, 3) if self.cfg.trainer.random_bkgd_mode == "color" else (n, height, width, 3)
                render = render + torch.rand(bkgd_shape, device=self.device) * (1.0 - alpha)
            alpha_sum += alpha.detach().mean().item() * n / num_views
            gt = pixels[i:i1]
            l1loss = F.l1_loss(render, gt)
            ssimloss = 1.0 - fused_ssim(
                render.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2), padding="valid"
            )
            loss = l1loss * (1.0 - ssim_lambda) + ssimloss * ssim_lambda
            if perceptual_lambda > 0.0:
                percloss = self.perceptual(
                    render.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2),
                    half_res=self.cfg.trainer.perceptual_half_res,
                    bf16=self.cfg.trainer.get("perceptual_bf16", False),
                )
                loss = loss + perceptual_lambda * percloss
                perc_sum += percloss.item() * n / num_views
            if i == 0 and log_image and self._debug_step():
                lossgrad = self._loss_term_grads(render, l1loss * (1.0 - ssim_lambda), ssimloss * ssim_lambda,
                                                 perceptual_lambda * percloss if perceptual_lambda > 0.0 else None)
            loss = loss * n / num_views
            # Keep the activation graph (exp/sigmoid/cat) alive across views.
            loss.backward(retain_graph=i1 < num_views)

            loss_sum += loss.item()
            l1_sum += l1loss.item() * n / num_views
            ssim_sum += (1.0 - ssimloss.item()) * n / num_views
            mse_sum += F.mse_loss(render.detach(), gt).item() * n / num_views
            if i <= image_view < i1:
                j = image_view - i
                image = torch.cat([gt[j], render[j].detach().clamp(0.0, 1.0)], dim=1)  # [H, 2W, 3]
                image = (image * 255.0).byte().cpu().numpy()

        self._tick("render_loss")
        split_stats = self._split_head_prepare(leaves, feat)
        # Accumulates into `.grad` (zeroed once per update in `train_step`).
        s = getattr(self, "_loss_scale", None) or 1.0   # dynamic loss scale (`trainer.loss_scale`), unscaled in train_step
        torch.autograd.backward(
            list(splats.values()), [leaves[k].grad * (weight * s) for k in splats]
        )
        self._tick("model_bwd")
        split_stats.update(self._split_head_stats(weight * s))
        return {
            "loss": loss_sum,
            "l1": l1_sum,
            "ssim": ssim_sum,
            "mse": mse_sum,
            "perceptual": perc_sum,
            "reg": reg.item(),
            "sh_degree": sh_degree,
            "scale_mean": scales.detach().mean().item(),
            "scale_max": scales.detach().max().item(),
            "scale_num_big": (
                (scales.detach().amax(dim=-1) > self.cfg.trainer.scale_tail_threshold).sum().item()
            ),
            "opacity_mean": opacities.detach().mean().item(),
            "alpha_mean": alpha_sum,
            "num_points": coord.shape[0],
            "cull_keep_frac": batch.get("cull_keep_frac", 1.0),
            **({"num_ref_views": num_ref_views} if num_ref_views is not None else {}),
            **(self._sky_stats(feat, opacities, scales) if self.cfg.input.sky else {}),
            **self._offset_stats(splats, offset_bound),
            **split_stats,
            **self._pos_stats(),
            **lossgrad,
            "image": image,
        }

    def _offset_bound(self, scene, coord, ref, feat, scale=1.0):
        """`head.offset_bound_frac` (036): each point's offset bound [N] = max(max_offset,
        frac x distance to its reference camera) x `scale`; sky points (and points
        without reference info) keep max_offset. `coord` in the scene frame (the
        parser's cameras), `ref` [N, 3] = (reference view, u, v), `feat`'s last
        channel = the sky flag."""
        head = self.cfg.head
        if ref is None:
            raise ValueError("head.offset_bound_frac needs the points' reference views (input.image_source=convnext)")
        cache = self.__dict__.setdefault("_cam_centers", {})
        if scene.name not in cache:
            cache[scene.name] = torch.as_tensor(scene.parser.camtoworlds[:, :3, 3], dtype=torch.float32, device=self.device)
        centers = cache[scene.name]
        view = ref[:, 0].round().long().clamp(0, len(centers) - 1)
        dist = (coord.float() - centers[view]).norm(dim=1)
        bound = (head.offset_bound_frac * dist).clamp_min(head.max_offset)
        if self.cfg.input.sky:
            bound = torch.where(feat[:, -1] > 0.5, torch.full_like(bound, head.max_offset), bound)
        return bound * float(scale)

    def _offset_bound_sigma(self, bound, log_scale_ref):
        """`head.offset_sigma_mult` (041): each point's offset bound [N] = min(mult x its reference
        scale (kNN spacing, `log_scale_ref`, already x the augmentation scale), `bound`); `bound` None =
        the constant `head.max_offset`."""
        if log_scale_ref is None:
            raise ValueError("head.offset_sigma_mult needs head.scale_ref=knn")
        sigma = self.cfg.head.offset_sigma_mult * torch.exp(log_scale_ref.float())
        if bound is None:
            return sigma.clamp(max=self.cfg.head.max_offset)
        return torch.minimum(sigma, bound.float())

    def _split_head_prepare(self, leaves, feat):
        """Before the model's backward (`head.split`): reset the gradient taps and, with
        `head.shn_trunk_cap`, set shN's factor so that its gradient into the shared
        features is at most sh0's. Both norms are exact and cheap: for a Linear head,
        ||G W||_F^2 = sum((G^T G) * (W W^T)) with G = dL/d output, W = its weight."""
        model = self.model
        if model.heads is None:
            return {}
        model.trunk_grad_sq = {}
        model.record_trunk_grad = True
        model.trunk_grad_scale = {}
        if not self.cfg.head.shn_trunk_cap:
            return {}

        def trunk_norm(name):
            g = leaves[name].grad
            if g is None:
                return 0.0
            g = g.reshape(len(g), -1).float()
            if name == "shN" and self.cfg.head.sky_sh0_only:
                # Sky rows' shN is zeroed after the head: no gradient reaches it.
                g = g.masked_fill((feat[:, -1] > 0.5)[:, None], 0.0)
            w = model.heads[name].weight.detach().float()
            return math.sqrt(max(0.0, float(((g.T @ g) * (w @ w.T)).sum())))

        n0, nN = trunk_norm("sh0"), trunk_norm("shN")
        factor = min(1.0, n0 / nN) if nN > 0 else 1.0
        model.trunk_grad_scale = {"shN": factor}
        return {"shn_trunk_scale": factor}

    def _split_head_stats(self, weight):
        """After the model's backward (`head.split`): each output group's gradient norm
        into the shared features (before shN's cap; per micro-batch, unweighted)."""
        model = self.model
        if model.heads is None:
            return {}
        model.record_trunk_grad = False
        stats = {f"trunk_grad/{k}": math.sqrt(v) / weight for k, v in model.trunk_grad_sq.items()}
        if getattr(model.backbone, "last_num_voxels", None) is not None:
            stats["utonia_voxels"] = float(model.backbone.last_num_voxels)
        neck = getattr(model, "neck", None)
        if neck is not None and neck.last_num_voxels is not None:   # (041)
            stats["neck_voxels"] = float(neck.last_num_voxels)
            if neck.last_num_tokens is not None:
                stats["neck_tokens"] = float(neck.last_num_tokens)
        with torch.no_grad():
            stats["shn_weight_norm"] = model.heads["shN"].weight.norm().item()
        return stats

    def _split_scale_ref(self, feat):
        """With `head.scale_ref="knn"` the DL3DV loader appends each point's log
        reference scale as an extra last channel of `feat` (after the sky flag),
        so it follows the points through sampling / culling / gathering. Returns
        (feat without it, log reference scale fp32 or None)."""
        if self.cfg.head.scale_ref == "none":
            return feat, None
        return feat[:, :-1], feat[:, -1].float()

    def _split_normals(self, feat):
        """With `input.backbone_input=utonia` and `input.normals=pca` the DL3DV loader
        appends each point's unit normal (training frame) as 3 extra channels after
        the sky flag (before the scale-ref column, split off first). Returns (feat
        without them, normals [N, 3] fp32 or None)."""
        if self.cfg.input.backbone_input != "utonia" or self.cfg.input.normals != "pca":
            return feat, None
        return feat[:, :-3], feat[:, -3:].float()

    def _utonia_input(self, point, coord, feat, normals, rot, scale=1.0):
        """`input.backbone_input=utonia`: set `point.feat` = [xyz | rgb | normal] and
        `point["image_feat"]` = the image features + sky flag (`feat` without rgb).
        xyz = `coord` shifted so the forward's scene points (sky excluded) span
        x / y symmetrically about 0 (1st / 99th percentiles) with the 1st z
        percentile at 0 (Utonia's CenterShift, robust). Normals are rotated by the
        augmentation's `rot` (None = identity); zeros with `input.normals=zeros`.
        xyz is then multiplied by the scene's `scale` (`backbone.coord_scale_mode`).
        No-op otherwise."""
        if self.cfg.input.backbone_input != "utonia":
            return
        scene_rows = feat[:, -1] < 0.5 if self.cfg.input.sky else torch.ones_like(feat[:, 0], dtype=torch.bool)
        pts = coord[scene_rows]
        # Strided subsample for the percentiles (torch.quantile's input limit; deterministic).
        pts = pts[:: max(1, len(pts) // 500_000)].float()
        q = torch.quantile(pts, torch.tensor([0.01, 0.99], device=pts.device), dim=0)   # [2, 3]
        shift = torch.stack([(q[0, 0] + q[1, 0]) / 2, (q[0, 1] + q[1, 1]) / 2, q[0, 2]])
        xyz = (coord - shift.to(coord.dtype)) * float(scale)
        if normals is None:
            normal = torch.zeros_like(xyz)
        else:
            normal = normals.to(coord.dtype)
            if rot is not None:
                normal = normal @ rot.T
        rgb = feat[:, :3]
        point.feat = torch.cat([xyz.to(feat.dtype), rgb, normal.to(feat.dtype)], dim=1)
        point["image_feat"] = feat[:, 3:]

    def _scale_ref_input(self, feat, log_scale_ref):
        """`input.scale_ref_feature`: `feat` with log(s_ref / point_grid_size) as
        one more channel, before the sky flag (kept last) when `input.sky`."""
        ref = (log_scale_ref - math.log(self.cfg.trainer.point_grid_size))[:, None].to(feat.dtype)
        if self.cfg.input.sky:
            return torch.cat([feat[:, :-1], ref, feat[:, -1:]], dim=1)
        return torch.cat([feat, ref], dim=1)

    def _sky_sh0_only(self, splats, feat):
        """With `head.sky_sh0_only`: `splats` with the sky rows' `shN` zeroed (sky
        flag = last input channel), which also stops their gradient. No-op otherwise."""
        if not self.cfg.head.sky_sh0_only:
            return splats
        sky = feat[:, -1] > 0.5
        return {**splats, "shN": splats["shN"].masked_fill(sky[:, None, None], 0.0)}

    def _sky_stats(self, feat, opacities, scales):
        """Sky points in this forward (flag = last input channel) and their mean
        opacity / scale."""
        sky = feat[:, -1] > 0.5
        stats = {"num_sky": int(sky.sum())}
        if stats["num_sky"]:
            stats["sky_opacity_mean"] = opacities.detach()[sky].mean().item()
            stats["sky_scale_mean"] = scales.detach()[sky].mean().item()
        return stats

    def _offset_stats(self, splats, bound=None):
        """Mean |offset| and the fraction of offset components near the bound
        (saturated tanh: the bound may be too tight): `max_offset`, or each
        point's own `bound` [N] (`head.offset_bound_frac`), then also its mean and
        the mean |offset| / bound."""
        if "offsets" not in splats:
            return {}
        off = splats["offsets"].detach().abs()
        if bound is None:
            return {
                "offset_abs_mean": off.mean().item(),
                "offset_sat_frac": (off > 0.95 * self.cfg.head.max_offset).float().mean().item(),
            }
        rel = off / bound[:, None]
        return {
            "offset_abs_mean": off.mean().item(),
            "offset_sat_frac": (rel > 0.95).float().mean().item(),
            "offset_bound_mean": bound.mean().item(),
            "offset_bound_used": rel.mean().item(),
        }

    def _pos_stats(self):
        """Positional encoding's divider `r` of this forward (the augmented
        cloud's percentile radius) and, with `pos_inject` embed/both, the norm
        of the zero-initialized PE projection (grows as PE gets used)."""
        stats = {}
        if self.model.pos_radius is not None:
            stats["pos_radius"] = self.model.pos_radius.item()
        if self.model.pe_proj is not None:
            stats["pe_proj_norm"] = self.model.pe_proj.weight.detach().norm().item()
        return stats

    @torch.no_grad()
    def eval(self):
        """Render every eval view of every scene and log mean PSNR/SSIM/LPIPS vs.
        ground truth. Scene `i` is evaluated on rank `i % world_size`; results
        are gathered on rank 0. Call on every rank."""
        results = {
            scene.name: self.eval_scene(scene)
            for i, scene in enumerate(self.scenes)
            if i % self.world_size == self.rank
        }
        if self.world_size > 1:
            gathered = [None] * self.world_size if self.is_main else None
            dist.gather_object(results, gathered, dst=0)
            if not self.is_main:
                return
            results = {k: v for r in gathered for k, v in r.items()}

        log = {"step": self.step}
        for scene in self.scenes:
            metrics = results[scene.name]
            images = metrics.pop("images")
            stats = {k: sum(v) / len(v) for k, v in metrics.items()}
            print(
                f"[eval step {self.step}]{f' {scene.name}' if self.multi_scene else ''} "
                f"PSNR: {stats['psnr']:.3f}, SSIM: {stats['ssim']:.4f}, "
                f"LPIPS: {stats['lpips']:.3f} ({len(metrics['psnr'])} images)"
            )
            # Single scene: `eval/<metric>` as before; multi-scene:
            # `eval/<scene>/<metric>`, plus their mean over scenes below.
            prefix = f"eval/{scene.name}/" if self.multi_scene else "eval/"
            log.update({f"{prefix}{k}": v for k, v in stats.items()})
            log[f"{prefix}images"] = [wandb.Image(image, caption=caption) for image, caption in images]
        if self.multi_scene:
            for k in ("psnr", "ssim", "lpips"):
                log[f"eval/{k}"] = sum(log[f"eval/{scene.name}/{k}"] for scene in self.scenes) / len(self.scenes)
            print(
                f"[eval step {self.step}] mean over {len(self.scenes)} scenes: PSNR: {log['eval/psnr']:.3f}, "
                f"SSIM: {log['eval/ssim']:.4f}, LPIPS: {log['eval/lpips']:.3f}"
            )
        self.logger.log(log)

    @torch.no_grad()
    def eval_scene(self, scene):
        """Per-image PSNR/SSIM/LPIPS lists (and logged images) over `scene`'s
        eval split."""
        # The model's weights are fixed during eval, so predict the Gaussians once
        # for the whole eval split.
        coord = scene.means.to(self.device, non_blocking=True)
        feat, ref = self._split_ref(scene.feat.to(self.device, non_blocking=True))
        feat, log_scale_ref = self._split_scale_ref(feat)
        feat, normals = self._split_normals(feat)
        point = Point(
            coord=coord,
            feat=feat,
            grid_size=self.cfg.trainer.point_grid_size,
            offset=torch.tensor([coord.shape[0]], device=self.device),
        )
        feat_in = feat
        if log_scale_ref is not None:
            point["log_scale_ref"] = log_scale_ref
            if self.cfg.input.scale_ref_feature:
                feat_in = point["feat"] = self._scale_ref_input(feat, log_scale_ref)
        self._utonia_input(point, coord, feat_in, normals, None, getattr(scene, "utonia_scale", 1.0))
        if self.cfg.head.offset_bound_frac > 0:
            point["offset_bound"] = self._offset_bound(scene, coord, ref, feat)
        if self.cfg.head.offset_sigma_mult > 0:
            point["offset_bound"] = self._offset_bound_sigma(point.get("offset_bound"), log_scale_ref)
        if ref is not None:
            # Eval views are held-out views: never a reference view, nothing to exclude.
            with torch.no_grad():
                img, _ = self._image_features(scene, ref)
            point["image_feat"] = self._cat_image_feat(point["image_feat"], img)
        with bn_batch_stats(self.model, self.cfg.trainer.eval_bn_batch_stats), self._autocast():
            splats = self.model(point, pos_radius=scene.fixed_pos_radius)
        splats = self._sky_sh0_only({k: v.float() for k, v in splats.items()}, feat)
        splats = {
            "means": coord + splats["offsets"] if "offsets" in splats else coord,
            "quats": splats["quats"],
            "scales": torch.exp(splats["scales"]),
            "opacities": torch.sigmoid(splats["opacities"]),
            "colors": torch.cat([splats["sh0"], splats["shN"]], dim=1),
        }

        metrics = {"psnr": [], "ssim": [], "lpips": [], "images": []}
        for batch in scene.eval_loader:
            for k, v in self.eval_step(batch, splats, scene).items():
                metrics[k].extend(v)
        return metrics

    @torch.no_grad()
    def eval_step(self, batch, splats, scene):
        """Render each view of `batch` (views of `scene`) with the (activated) `splats`
        and return per-image PSNR/SSIM/LPIPS lists."""
        camtoworlds = batch["camtoworld"].to(self.device, non_blocking=True)  # [B, 4, 4]
        Ks = batch["K"].to(self.device, non_blocking=True)                    # [B, 3, 3]
        pixels = self._batch_pixels(batch, scene)                             # [B, H, W, 3]
        num_views, height, width = pixels.shape[:3]
        # Same SH degree the model is currently trained with.
        sh_degree = min(self.step // self.cfg.trainer.sh_degree_interval, self.cfg.head.sh_degree)

        metrics = {"psnr": [], "ssim": [], "lpips": [], "images": []}
        num_images = self.cfg.trainer.log_eval_images
        # One view at a time, like `train_step`, so memory doesn't scale with
        # the eval batch size.
        for i in range(num_views):
            render, _, _ = rasterization(
                means=splats["means"],
                quats=splats["quats"],
                scales=splats["scales"],
                opacities=splats["opacities"],
                colors=splats["colors"],
                viewmats=torch.linalg.inv(camtoworlds[i : i + 1]),
                Ks=Ks[i : i + 1],
                width=width,
                height=height,
                sh_degree=sh_degree,
                near_plane=self.cfg.trainer.near_plane,
                far_plane=self.cfg.trainer.far_plane,
            )
            render = render.clamp(0.0, 1.0).permute(0, 3, 1, 2)  # [1, 3, H, W]
            gt = pixels[i : i + 1].permute(0, 3, 1, 2)
            metrics["psnr"].append(self.psnr(render, gt).item())
            metrics["ssim"].append(self.ssim(render, gt).item())
            metrics["lpips"].append(self.lpips(render, gt).item())

            # `image_id` is the view's index within the eval split.
            image_id = int(batch["image_id"][i])
            if num_images < 0 or image_id < num_images:
                image = torch.cat([gt[0], render[0]], dim=2).permute(1, 2, 0)  # [H, 2W, 3]
                caption = f"view {image_id} | GT | render | PSNR {metrics['psnr'][-1]:.2f}"
                metrics["images"].append(((image * 255.0).byte().cpu().numpy(), caption))
        return metrics

    def build_logger(self):
        # Only rank 0 logs.
        if not self.is_main:
            return
        wandb_cfg = self.cfg.wandb
        self.logger = wandb.init(
            project=wandb_cfg.project,
            entity=wandb_cfg.entity,
            name=wandb_cfg.name,
            mode=wandb_cfg.mode,
            config={**OmegaConf.to_container(self.cfg, resolve=True), "world_size": self.world_size},
            id=self.wandb_run_id,
            resume="allow" if self.wandb_run_id else None,
        )
        # Plot against our own `step` instead of wandb's internal one, which must
        # strictly increase: resuming from a checkpoint older than the last
        # logged step would otherwise have those steps silently dropped.
        # (wandb's "rewind" would truncate instead, but is private preview.)
        self.logger.define_metric("step", hidden=True)
        self.logger.define_metric("train/*", step_metric="step")
        self.logger.define_metric("eval/*", step_metric="step")

    def log(self, metrics, step):
        if not self.is_main:
            return
        # `train/` prefix groups these into one "train" panel section in wandb.
        if step % self.cfg.trainer.log_train_steps == 0:
            print(f"[step {step}] { {k: v for k, v in metrics.items() if k not in ('image', 'image_scene')} }")
            self.logger.log(
                {"step": step, **{f"train/{k}": metrics[k] for k in ("loss", "l1", "ssim", "perceptual", "psnr", "lr", "reg", "scale_mean", "scale_max", "scale_num_big", "opacity_mean", "offset_abs_mean", "offset_sat_frac", "mem_gib", "mem_reserved_gib", "step_time", "muon_skipped", "muon_peak_rms", "loss_scale", "skipped_steps") if k in metrics},
                 # (036) split-head monitors
                 **{f"train/{k}": v for k, v in metrics.items()
                    if k.startswith(("gradnorm/", "trunk_grad/", "shn_", "offset_bound_", "utonia_", "neck_", "fullres/", "lossgrad/"))}}
            )
        if "image" in metrics:
            caption = f"{metrics['image_scene']} | GT | render" if metrics.get("image_scene") else "GT | render"
            self.logger.log({"step": step, "train/image": wandb.Image(metrics["image"], caption=caption)})

    def save_checkpoint(self):
        """Save the full training state (to resume) and, separately, the model
        weights alone. `step` is the last *completed* step."""
        output_dir = Path(self.cfg.trainer.output_dir)
        name = f"step_{self.step:06d}.pt"
        (output_dir / "ckpts").mkdir(parents=True, exist_ok=True)
        (output_dir / "weights").mkdir(parents=True, exist_ok=True)

        torch.save(self.model.state_dict(), output_dir / "weights" / name)
        torch.save(
            {
                "step": self.step,
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "config": OmegaConf.to_container(self.cfg, resolve=True),
                "wandb_run_id": self.logger.id if self.logger is not None else None,
                "rng": {
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all(),
                    "numpy": np.random.get_state(),
                    "python": random.getstate(),
                },
            },
            output_dir / "ckpts" / name,
        )
        print(f"Saved checkpoint {output_dir / 'ckpts' / name}")

    def load_checkpoint(self, path):
        """Restore a full checkpoint from `save_checkpoint`. Call after
        `build_model`/`build_optimizer` and before `build_logger`."""
        ckpt = torch.load(path, map_location="cpu", weights_only=False)

        # The Gaussian set (outlier filter) and the model input depend on these;
        # resuming with different values would silently train on something else.
        # Fill fields added since the checkpoint was saved with their defaults,
        # so older checkpoints still resume.
        defaults = OmegaConf.structured(OmegaConf.get_type(self.cfg))
        saved = OmegaConf.to_container(OmegaConf.merge(defaults, ckpt["config"]), resolve=True)
        current = OmegaConf.to_container(self.cfg, resolve=True)
        for section, key in (
            ("trainer", "point_grid_size"),
            ("data", "parser"),
            ("data", "scenes"),
            ("data", "scene_root"),
            ("data", "gaussian_ckpt_template"),
            ("data", "scene_parser"),
            ("model", None),
            ("head", None),
            # Which points / features the model sees (older checkpoints get the
            # defaults: mcmc + rgb).
            ("input", None),
            # The LR schedule is laid out over `num_steps` with these settings.
            ("trainer", "num_steps"),
            *(("optimizer", k) for k in current["optimizer"] if k in saved["optimizer"]),
        ):
            old = saved[section] if key is None else saved[section][key]
            new = current[section] if key is None else current[section][key]
            if old != new:
                raise ValueError(f"Config mismatch on resume for {section}{'.' + key if key else ''}: {old} != {new}")

        self.model.load_state_dict(ckpt["model"])
        # Keys `OneCycleLR` keeps in each param group; missing from optimizer
        # states saved before the scheduler existed, so restore them from the
        # fresh groups after loading.
        # (`optimizer.schedule=wsd`: LambdaLR keeps only `initial_lr`.)
        sched_keys = [{k: g[k] for k in ("initial_lr", "max_lr", "min_lr") if k in g} for g in self.optimizer.param_groups]
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.start_step = ckpt["step"] + 1
        if "scheduler" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler"])
        else:
            # Checkpoint from before the scheduler existed: fast-forward it.
            for group, keys in zip(self.optimizer.param_groups, sched_keys):
                group.update(keys)
                group["weight_decay"] = self.cfg.optimizer.weight_decay
            for _ in range(self.start_step):
                self.scheduler.step()
        self.wandb_run_id = ckpt["wandb_run_id"]

        # The saved RNG state is rank 0's; the other ranks keep their own
        # (per-rank seeded) streams so their augmentations stay distinct.
        if self.is_main:
            rng = ckpt["rng"]
            torch.set_rng_state(rng["torch"])
            torch.cuda.set_rng_state_all(rng["cuda"])
            np.random.set_state(rng["numpy"])
            random.setstate(rng["python"])
        print(f"Resumed from {path} at step {self.start_step}")

    def load_weights(self, path):
        """Load model weights alone (from `save_checkpoint`'s `ckpts/` or
        `weights/` file); the rest of the training state stays fresh. Call
        after `build_model`."""
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        state = ckpt["model"] if "model" in ckpt and "optimizer" in ckpt else ckpt
        # The model input depends on these (a full checkpoint carries its config).
        if "config" in ckpt:
            defaults = OmegaConf.structured(OmegaConf.get_type(self.cfg))
            saved = OmegaConf.to_container(OmegaConf.merge(defaults, ckpt["config"]), resolve=True)
            current = OmegaConf.to_container(self.cfg, resolve=True)
            for section, key in (("trainer", "point_grid_size"), ("data", "parser"), ("data", "scene_parser"), ("model", None), ("head", None), ("input", None)):
                old = saved[section] if key is None else saved[section][key]
                new = current[section] if key is None else current[section][key]
                if old != new:
                    raise ValueError(f"Config mismatch on init_from for {section}{'.' + key if key else ''}: {old} != {new}")
        self.model.load_state_dict(state)
        print(f"Initialized model weights from {path}")

    # ---- data parallel helpers (no-ops / unused with a single process) --------

    def _comm_tensor(self, t):
        # Gloo is run on CPU copies; NCCL works on the GPU tensors directly.
        return t if self.cfg.trainer.dist_backend == "nccl" else t.cpu()

    def _broadcast(self, t):
        buf = self._comm_tensor(t.data)
        dist.broadcast(buf, src=0)
        if buf is not t.data:
            t.data.copy_(buf)

    def _unscale_grads(self):
        """(`trainer.loss_scale`) Divide the model gradients by the loss scale and check them (after the
        all-reduce: every rank sees the same gradients and decides the same). Returns True if any is
        inf / nan (update skipped, scale halved); x2 after loss_scale_growth clean updates."""
        grads = [p.grad for p in self.model.parameters() if p.grad is not None]
        found = torch.zeros(1, device=self.device)
        inv = torch.full((1,), 1.0 / self._loss_scale, device=self.device)
        if grads:
            torch._amp_foreach_non_finite_check_and_unscale_(grads, found, inv)
        if found.item() > 0:
            self._loss_scale = max(self._loss_scale / 2.0, float(self.cfg.trainer.get("loss_scale_min", 1.0)))
            self._loss_scale_good = 0
            self._skipped_steps += 1
            self._consec_skips += 1
            if self.is_main:
                print(f"[step {self.step}] (loss scale) inf / nan gradients: update skipped, scale -> {self._loss_scale:g} "
                      f"({self._consec_skips} in a row, {self._skipped_steps} total)")
            max_skips = int(self.cfg.trainer.get("loss_scale_max_skips", 100))
            if max_skips > 0 and self._consec_skips >= max_skips:
                # Same decision on every rank (identical reduced gradients), so all ranks stop together.
                raise RuntimeError(f"(loss scale) {self._consec_skips} consecutive updates with inf / nan gradients "
                                   f"(scale {self._loss_scale:g}): persistent non-finite values, stopping")
            return True
        self._consec_skips = 0
        self._loss_scale_good += 1
        if self._loss_scale_good >= self.cfg.trainer.get("loss_scale_growth", 2000):
            self._loss_scale *= 2.0
            self._loss_scale_good = 0
        return False

    def _all_reduce_grads(self):
        # One flat all-reduce for all gradients. Missing grads become zeros so
        # every rank sends a buffer of the same layout.
        params = [p for p in self.model.parameters() if p.requires_grad]
        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        flat = self._comm_tensor(torch.cat([p.grad.reshape(-1) for p in params]))
        dist.all_reduce(flat)
        flat = flat.to(self.device) / self.world_size
        offset = 0
        for p in params:
            n = p.grad.numel()
            p.grad.copy_(flat[offset : offset + n].view_as(p.grad))
            offset += n

    def _all_reduce_mean(self, values):
        buf = self._comm_tensor(torch.tensor(values, dtype=torch.float64, device=self.device))
        dist.all_reduce(buf)
        return (buf / self.world_size).tolist()

    def _barrier(self):
        if self.world_size > 1:
            dist.barrier()

    def cleanup(self):
        if self.logger is not None:
            self.logger.finish()
        if self.world_size > 1:
            dist.destroy_process_group()

    def _to_device(self, batch):
        return [b.to(self.device) for b in batch]
