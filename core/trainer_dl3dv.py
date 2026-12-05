"""`Trainer` on the DL3DV benchmark scenes (`data.dl3dv`), with two evals.

Differences from `core.trainer.Trainer`'s multi-scene mode:

- Scenes come from a fixed split file (`dl3dv.split_file`, `python -m data.dl3dv`):
  `train` scenes are trained on; `eval_seen` (a subset of them) and
  `eval_unseen` (never trained on) are evaluated on their held-out views
  (every `test_every`-th), logged as `eval_seen/...` and `eval_unseen/...`
  (per scene, mean, and mean per environment).
- Scene folders are `<dl3dv.root>/<hash>/<dl3dv.scene_subdir>` (only `images_4`,
  no full-resolution `images`; the parser maps them by name).
- Input points: all valid EDGS points of every training scene stay in RAM (fp16
  features, ~1 GB per scene), and every training micro-batch draws a fresh random
  subset of `dl3dv.points_bounded` / `points_unbounded` points (by the scene's
  environment). Eval always uses one fixed subset per scene (seed `input.seed`),
  the same at every eval and in every run. `input.max_points` /
  `scene_max_points` are not used.
- Scale normalization: on top of the parser's normalization, every scene is
  scaled (points and cameras together, images unchanged) so that the 95th
  percentile of its COLMAP points' distances to the origin is
  `dl3dv.target_radius` (3.56 = bonsai's EDGS r95, the scale the 017 recipe's
  0.005 voxels were tuned on). Without it DL3DV scenes are ~2x larger, LitePT
  keeps far more voxels per stage, and a single forward ran out of memory on a
  full H200 (job 765). The scale comes from the COLMAP points, so it is known
  before any EDGS points are loaded; the EDGS radius after scaling is printed
  per scene.
- `dl3dv.lazy` (debugging): trains on the first `dl3dv.lazy_train_scenes`
  training scenes only, and builds parsers only for those and the eval scenes;
  a scene's points are read from its EDGS folder the first time a batch or an
  eval needs them (~2 GB, a few seconds). Same points, same scales and same eval
  subsets as the default (everything loaded up front).
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import dataclasses
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import shutil
import time

import numpy as np
import torch
import torch.distributed as dist
import wandb
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

from configs import Config
from core.trainer import (
    Scene,
    Trainer,
    _collate_camera_batch,
    _MultiSceneDataset,
    _RandomSceneBatchSampler,
    batch_hw,
    frustum_mask,
    percentile_radius,
)
from data.augment import max_expansion
from data.datasets.colmap import Dataset, DatasetConfig, Parser
from data.edgs_points import load_edgs_points


@dataclass
class DL3DVConfig:
    root: str = "/projects/hpc/radub/datasets/dl3dv"
    # Each scene's COLMAP folder inside `<root>/<hash>`.
    scene_subdir: str = "gaussian_splat"
    # Fixed split (train / eval_seen / eval_unseen / environment), from `python -m data.dl3dv`.
    split_file: str = "data/splits/dl3dv_133.json"
    # Input points per forward, by the scene's environment in the DL3DV meta.
    points_bounded: int = 1_000_000
    points_unbounded: int = 1_250_000
    # True: a fresh random subset per training micro-batch. False: the fixed
    # eval subset in training too.
    resample_points: bool = True
    # Scenes loaded in parallel at startup.
    load_threads: int = 8
    # Every scene is scaled so its COLMAP points' 95th-percentile radius is this.
    # null = no extra scaling (the parser's normalization only).
    target_radius: Optional[float] = 3.56
    # (041) Drop the EDGS scene points (not the sky rows) farther than this x `target_radius`
    # from the origin (long sparse tails of a few scenes blow up Utonia's memory; 041 OOM,
    # scripts/042_utonia_voxel_audit.py). null = no cut.
    max_radius_mult: Optional[float] = None
    # Gravity alignment of each scene (033, for Utonia), after `target_radius`: a rotation
    # of the whole scene (cameras, COLMAP and EDGS points; renders unchanged) as Utonia's
    # recipe for image-lifted point clouds. "none": as before (data.normalize's PCA frame,
    # whose z sign / tilt is arbitrary per scene). "camera": the mean camera up (-y) -> +z.
    # "camera_ground": then the ground plane (RANSAC on the lowest 20 % of the COLMAP
    # points, accepted within 40 deg of +z, up to 6 tries) -> the xy plane.
    align_up: str = "none"
    # Train on a subset of the split's training scenes: only this environment
    # (bounded | unbounded) and/or only the first `train_limit` (sorted by hash).
    # With either set, eval_seen = exactly these training scenes.
    train_environment: Optional[str] = None
    train_limit: Optional[int] = None
    # Which of the split's lists to train on: "train" (120 scenes) or
    # "eval_seen" (its 10 scenes, 5 bounded / 5 unbounded; eval_seen = them).
    # `train_environment` / `train_limit` filter that list.
    train_on: str = "train"
    # Evaluate only the first `eval_unseen_limit` of the split's eval_unseen scenes
    # (null = all 13).
    eval_unseen_limit: Optional[int] = None
    # Debugging: train on the first `lazy_train_scenes` training scenes only and
    # load each scene's points on first use instead of all at startup.
    lazy: bool = False
    lazy_train_scenes: int = 4
    # Draw / frustum-cull / gather each micro-batch's input points in the train
    # loader's workers (CPU, in parallel, overlapped with the GPU step) instead
    # of the main process: the main process only copies the (culled) points to
    # the GPU. The workers are forked after the scenes are loaded and share
    # their points. Ignored with `lazy` (each worker would load its own copy).
    points_in_workers: bool = False
    # `head.scale_ref="knn"`: per-scene 3-NN distances of the loaded points
    # (scripts/032_knn_scale_ref.py), `{scene}` = the scene hash.
    scale_ref_dir: Optional[str] = None
    # `input.backbone_input=utonia` with `input.normals=pca`: per-scene unit normals
    # of the loaded points (scripts/033_normals.py), `{scene}` = the scene hash.
    normals_dir: Optional[str] = None
    # Scene cache: each scene's Parser and final points (what `_load_points` makes) under
    # `<cache_dir>/<key>/<scene>`, key = hash of the config that shapes them (`_cache_key`).
    # Missing scenes are built in `cache_workers` processes per rank (fork; the ranks split
    # them); later starts only read the cache back, the points memory-mapped (`cache_mmap`,
    # copy-on-write: shared by the ranks and the loader workers through the page cache).
    # null = no cache (Parser + points built in `load_threads` threads, as before). Not used
    # with `lazy`. Bump `CACHE_VERSION` when the loading code changes what it makes.
    cache_dir: Optional[str] = None
    cache_workers: Optional[int] = None   # null = usable CPUs / ranks on the node
    cache_mmap: bool = True


# Scene cache format / loading-code version (part of the cache key, see `DL3DVConfig.cache_dir`).
CACHE_VERSION = 1
# DL3DVConfig fields that don't change what a scene's cache holds.
_CACHE_DL3DV_RUNTIME = {"split_file", "train_on", "train_environment", "train_limit", "eval_unseen_limit",
                        "lazy", "lazy_train_scenes", "load_threads", "points_in_workers", "resample_points",
                        "cache_dir", "cache_workers", "cache_mmap"}
# Scene fields not stored in the cache's meta.pkl (rebuilt on load or stored separately).
_CACHE_SKIP_FIELDS = {"name", "parser", "train_dataset", "eval_dataset", "eval_loader", "means", "feat",
                      "eval_view", "environment"}
_CACHE_TRAINER = None   # the trainer, for the forked cache-build workers


def _cache_build_worker(args):
    """Cache-build pool worker (forked): build one scene and write its cache dir."""
    name, with_points, root = args
    try:
        torch.set_num_threads(1)
        _CACHE_TRAINER._build_scene_cache(name, with_points, Path(root))
        return name, None
    except Exception:
        import traceback
        return name, traceback.format_exc()


@dataclass
class DL3DVTrainConfig(Config):
    dl3dv: DL3DVConfig = field(default_factory=DL3DVConfig)


@dataclass
class DL3DVScene(Scene):
    """A `Scene` whose `means` / `feat` (fp16) hold all of its valid points
    (None until loaded, see `_load_points`); `num_points` of them are used per
    forward."""

    environment: str = ""
    num_points: int = 0
    # Extra scale applied on top of the parser's normalization (`target_radius`).
    scale: float = 1.0
    # Fixed eval subset (fp32 means / feat), set on first use (`_eval_view`).
    eval_view: Optional["DL3DVScene"] = None
    # PE radius of all of `means` (frustum_cull="full"), set on first use.
    pos_radius: Optional[float] = None
    # Sky rows (`input.sky`): the last `num_sky` rows of `means` / `feat`, all of
    # them in every forward on top of the `num_points` scene points.
    num_sky: int = 0
    # Sky rows dropped by the outlier filter (beyond the voxel grid's extent).
    num_sky_removed: int = 0
    # `dl3dv.align_up`: what the alignment found (camera up / ground plane angles), for the log.
    up_info: Optional[dict] = None


def _rotation_to_z(v):
    """Rotation [3, 3] taking the unit vector `v` to +z (Rodrigues; 180 deg about x if v = -z)."""
    v = v / np.linalg.norm(v)
    z = np.array([0.0, 0.0, 1.0])
    c = float(v @ z)
    if c < -1 + 1e-9:
        return np.diag([1.0, -1.0, -1.0])
    k = np.cross(v, z)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def _up_rotation(parser, mode, low_percentile=20, max_angle_deg=40.0, tries=6, iters=1000, seed=0):
    """(rotation [3, 3], info) for `dl3dv.align_up` (Utonia's video demo: Coord2zup, then
    extract_and_align_ground_plane). The RANSAC threshold is Utonia's 0.01 at a scene height of
    3, i.e. 0.01 / 3 x the height (1st-99th z percentile) of the COLMAP points here."""
    if mode not in ("camera", "camera_ground"):
        raise ValueError(f"dl3dv.align_up must be none, camera or camera_ground, got {mode!r}")
    c2w = parser.camtoworlds
    up = -c2w[:, :3, 1].mean(0)
    info = {"mode": mode, "camera_up_deg": float(np.degrees(np.arccos(np.clip(up[2] / np.linalg.norm(up), -1, 1))))}
    rot = _rotation_to_z(up)
    if mode == "camera":
        return rot, info
    pts = parser.points.astype(np.float64) @ rot.T
    lo, hi = np.percentile(pts[:, 2], [1, 99])
    thr = 0.01 / 3 * (hi - lo)
    cand = pts[pts[:, 2] <= np.percentile(pts[:, 2], low_percentile)]
    rng = np.random.default_rng(seed)
    info["ground_deg"] = None
    for _ in range(tries):
        if len(cand) < 3:
            break
        best, best_n = None, None
        for _ in range(iters):
            a, b, c = cand[rng.choice(len(cand), 3, replace=False)]
            n = np.cross(b - a, c - a)
            norm = np.linalg.norm(n)
            if norm < 1e-12:
                continue
            n = n / norm
            inl = np.abs((cand - a) @ n) < thr
            if best is None or inl.sum() > best.sum():
                best, best_n = inl, n
        if best is None:
            break
        n = best_n if best_n[2] >= 0 else -best_n
        ang = float(np.degrees(np.arccos(np.clip(n[2], -1, 1))))
        if ang <= max_angle_deg:
            info["ground_deg"], info["ground_inliers"] = ang, int(best.sum())
            return _rotation_to_z(n) @ rot, info
        cand = cand[~best]   # a wall or slope: drop its inliers and try again
    return rot, info


def _points_per_voxel(xyz, voxel):
    """Mean points per occupied voxel of `xyz` [N, 3] at voxel size `voxel`."""
    g = np.floor(xyz / voxel).astype(np.int64)
    g -= g.min(0)
    key = (g[:, 0] << 42) | (g[:, 1] << 21) | g[:, 2]
    return len(xyz) / len(np.unique(key))


def _spacing_scale(xyz, coord_scale, target, lo=0.25, hi=4.0, iters=18):
    """(scale s, points per voxel at s = 1, at s) such that `xyz` x s x coord_scale voxelized
    at Utonia's 0.01 holds `target` points per occupied voxel (bisection on log s; the ratio
    falls as s grows), clipped to [lo, hi]."""
    voxel = 0.01 / coord_scale
    ratio = lambda s: _points_per_voxel(xyz, voxel / s)
    r1 = ratio(1.0)
    a, b = np.log(lo), np.log(hi)
    if ratio(lo) <= target:
        return lo, r1, ratio(lo)
    if ratio(hi) >= target:
        return hi, r1, ratio(hi)
    for _ in range(iters):
        m = (a + b) / 2
        if ratio(np.exp(m)) > target:
            a = m
        else:
            b = m
    s = float(np.exp((a + b) / 2))
    return s, r1, ratio(s)


def _sky_rows(scene):
    """Row indices of `scene`'s sky points (the last `num_sky` rows)."""
    n = scene.means.shape[0]
    return torch.arange(n - scene.num_sky, n)


def _eval_rows(scene, seed):
    """The fixed subset of `scene`'s points used for eval (same every eval / run),
    + all sky rows."""
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(scene.means.shape[0] - scene.num_sky, size=scene.num_points, replace=False))
    return torch.cat([torch.from_numpy(rows), _sky_rows(scene)])


def _sample_points(scene, batch, args):
    """A random subset of `scene.num_points` of the scene's points (the fixed
    eval subset without `args["resample"]`), frustum-culled to `batch`'s views
    with `args["cull"]`: "subset" culls the subset, "full" culls all points and
    draws the subset from the visible ones (resampled only). On the CPU; only
    the kept rows are gathered. Sky rows (`scene.num_sky`) all go in on top of
    the subset (culled the same way). Returns (means fp32, feat fp16, PE radius
    of the cloud before culling or None, kept fraction); the PE radius is
    `scene.fixed_pos_radius` when set (`input.pos_radius=sigma`)."""
    cull, pe = args["cull"], args["pe_percentile"]
    if scene.fixed_pos_radius is not None:
        pe = None
    num_scene = scene.means.shape[0] - scene.num_sky
    pos_radius, keep_frac = None, 1.0
    if cull != "none":
        height, width = batch_hw(batch)
        mask = lambda means: frustum_mask(means, batch["camtoworld"], batch["K"], height, width,
                                          args["margin"], args["near_plane"])
    if cull == "full" and args["resample"]:
        visible = mask(scene.means).nonzero().squeeze(1)
        # A uniform subset of the whole cloud has (in expectation) the whole
        # cloud's percentile radius.
        if pe is not None and scene.pos_radius is None:
            scene.pos_radius = percentile_radius(scene.means, pe)
        pos_radius, keep_frac = scene.pos_radius, len(visible) / len(scene.means)
        vis_sky = visible[visible >= num_scene]
        visible = visible[visible < num_scene]
        rows = torch.cat([visible[torch.randperm(len(visible))[: scene.num_points]], vis_sky])
    else:
        if args["resample"]:
            rows = torch.cat([torch.randperm(num_scene)[: scene.num_points], _sky_rows(scene)])
        else:
            rows = _eval_rows(scene, args["seed"])
        if cull != "none":
            sub_means = scene.means[rows]
            keep = mask(sub_means)
            pos_radius = percentile_radius(sub_means, pe) if pe is not None else None
            keep_frac = keep.float().mean().item()
            rows = rows[keep]
    if scene.fixed_pos_radius is not None:
        pos_radius = scene.fixed_pos_radius
    return scene.means[rows], scene.feat[rows], pos_radius, keep_frac


class _PointsCollate:
    """Train loader collate (`dl3dv.points_in_workers`): the camera batch plus
    its input points (`_sample_points`), so the draw / cull / gather run in
    the loader workers. The workers are forked after the scenes are loaded,
    so `scenes`' points are shared, not copied."""

    def __init__(self, scenes, args):
        self.scenes = scenes
        self.args = args

    def __call__(self, items):
        batch = _collate_camera_batch(items)
        scene = self.scenes[int(batch["scene"][0])]
        batch["means"], batch["feat"], batch["pos_radius"], batch["cull_keep_frac"] = _sample_points(scene, batch, self.args)
        return batch


class TrainerDL3DV(Trainer):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.multi_scene = True
        with open(cfg.dl3dv.split_file) as f:
            self.split = json.load(f)
        if set(self.split["eval_unseen"]) & set(self.split["train"]):
            raise ValueError(f"{cfg.dl3dv.split_file}: eval_unseen scenes are in train")
        if not set(self.split["eval_seen"]) <= set(self.split["train"]):
            raise ValueError(f"{cfg.dl3dv.split_file}: eval_seen scenes must be in train")
        self.eval_seen = []
        self.eval_unseen = []
        if cfg.input.scale_ref_feature and cfg.head.scale_ref == "none":
            raise ValueError("input.scale_ref_feature needs head.scale_ref='knn'")

    def build_dataloaders(self):
        data_cfg, dl3dv = self.cfg.data, self.cfg.dl3dv
        if dl3dv.train_on not in ("train", "eval_seen"):
            raise ValueError(f"dl3dv.train_on must be train or eval_seen, got {dl3dv.train_on!r}")
        train_names = self.split[dl3dv.train_on]
        seen_names = self.split["eval_seen"]
        unseen_names = self.split["eval_unseen"][: dl3dv.eval_unseen_limit]
        if dl3dv.train_environment is not None or dl3dv.train_limit is not None:
            if dl3dv.train_environment is not None:
                train_names = [n for n in train_names if self.split["environment"][n] == dl3dv.train_environment]
            if dl3dv.train_limit is not None:
                train_names = train_names[: dl3dv.train_limit]
            seen_names = train_names
        if dl3dv.lazy:
            train_names = train_names[: dl3dv.lazy_train_scenes]
        names = train_names + [n for n in seen_names if n not in train_names] + unseen_names
        use_cache = dl3dv.cache_dir is not None and not dl3dv.lazy
        if use_cache:
            # Parser + points from the scene cache (built first where missing).
            scenes = self._cached_scenes(names, set(train_names) | set(unseen_names))
        else:
            with ThreadPoolExecutor(dl3dv.load_threads) as pool:
                scenes = list(tqdm(pool.map(self._build_dl3dv_scene, names), total=len(names), desc="DL3DV parsers"))
        by_name = dict(zip(names, scenes))

        # One feature width and one PCA basis across all scenes (from their metadata).
        widths = {width for _, width, _ in scenes}
        # The basis only matters when EDGS feature blocks are loaded (slim extractions,
        # edgs_extract_ref.py --no_features, have none; input.features=[rgb] reads none).
        bases = {sha for _, _, sha in scenes} if self.feature_blocks else {None}
        if len(widths) != 1 or len(bases) != 1:
            raise ValueError(f"scenes differ in feature width {widths} / PCA basis {bases}")
        # + the sky flag (`input.sky`), the last feature channel as in `Trainer`.
        self.feature_channels = widths.pop() + int(self.cfg.input.sky) + int(self.cfg.input.scale_ref_feature)

        self.scenes = [by_name[name][0] for name in train_names]
        self.eval_seen = [by_name[name][0] for name in seen_names]
        self.eval_unseen = [by_name[name][0] for name in unseen_names]
        if not dl3dv.lazy:
            if not use_cache:
                with ThreadPoolExecutor(dl3dv.load_threads) as pool:
                    to_load = self.scenes + self.eval_unseen
                    list(tqdm(pool.map(self._load_points, to_load), total=len(to_load), desc="DL3DV points"))
            for scene in self.eval_seen + self.eval_unseen:
                self._eval_view(scene)
            # The unseen scenes only need their eval subset.
            for scene in self.eval_unseen:
                scene.means = scene.feat = None
            total = sum(s.means.numel() * 4 + s.feat.numel() * 2 for s in self.scenes) / 2**30
            print(f"DL3DV: {len(self.scenes)} training scenes ({total:.1f} GiB of points in RAM), "
                  f"{len(self.eval_seen)} eval_seen, {len(self.eval_unseen)} eval_unseen")
        else:
            print(f"DL3DV (lazy): {len(self.scenes)} training scenes (the first {dl3dv.lazy_train_scenes}), "
                  f"{len(self.eval_seen)} eval_seen, {len(self.eval_unseen)} eval_unseen; points loaded on first use")

        in_workers = dl3dv.points_in_workers and not dl3dv.lazy and data_cfg.train_num_workers > 0
        if in_workers:
            print(f"DL3DV: input points drawn / culled ({self.cfg.trainer.frustum_cull}) in the "
                  f"{data_cfg.train_num_workers} train loader workers")
        self.train_loader = DataLoader(
            _MultiSceneDataset([scene.train_dataset for scene in self.scenes]),
            collate_fn=_PointsCollate(self.scenes, self._points_args()) if in_workers else _collate_camera_batch,
            batch_sampler=_RandomSceneBatchSampler(
                [len(scene.train_dataset) for scene in self.scenes], data_cfg.train_batch_size,
                positions=self._view_positions(), clusters=self._view_clusters(),
                    per_cluster=self.cfg.data.train_views_per_cluster,
            ),
            num_workers=data_cfg.train_num_workers,
            pin_memory=data_cfg.train_pin_memory,
        )

    def _build_dl3dv_scene(self, name):
        """Parser, datasets and eval loader of one scene, without its points.
        Returns (DL3DVScene, feature width, PCA basis sha1); the last two from
        the EDGS metadata."""
        data_cfg, dl3dv = self.cfg.data, self.cfg.dl3dv
        parser = Parser(OmegaConf.merge(data_cfg.parser, {
            "data_dir": str(Path(dl3dv.root) / name / dl3dv.scene_subdir),
        }))
        scale = 1.0
        if dl3dv.target_radius is not None:
            scale = dl3dv.target_radius / float(np.percentile(np.linalg.norm(parser.points, axis=1), 95))
            self._rescale_parser(parser, scale)
        up_info = None
        if dl3dv.align_up != "none":
            if self.cfg.input.source != "edgs":
                raise NotImplementedError("dl3dv.align_up needs input.source=edgs")
            rot, up_info = _up_rotation(parser, dl3dv.align_up)
            self._rotate_parser(parser, rot)
        train_dataset, eval_dataset, eval_loader = self._scene_datasets(parser)
        with open(Path(self.cfg.input.edgs_dir.format(scene=name)) / "features_meta.json") as f:
            meta = json.load(f)
        width = sum(meta["blocks"][b][1] - meta["blocks"][b][0] for b in self.feature_blocks)
        scene = DL3DVScene(name, parser, train_dataset, eval_dataset, eval_loader, None, None,
                           environment=self.split["environment"][name], scale=scale)
        scene.up_info = up_info
        return scene, width, meta.get("pca_basis_sha1")

    def _scene_datasets(self, parser):
        """Train / eval datasets and the eval loader of a scene's (scaled, rotated) parser."""
        data_cfg = self.cfg.data
        train_dataset = Dataset(parser, DatasetConfig(
            split="train", patch_size=data_cfg.train_patch_size, load_depths=data_cfg.train_load_depths,
            load_images=self._load_images(),
        ))
        eval_dataset = Dataset(parser, DatasetConfig(
            split="val", patch_size=data_cfg.eval_patch_size, load_depths=data_cfg.eval_load_depths,
            load_images=self._load_images(),
        ))
        eval_loader = DataLoader(
            eval_dataset,
            collate_fn=_collate_camera_batch,
            batch_size=data_cfg.eval_batch_size,
            num_workers=data_cfg.eval_num_workers,
            shuffle=False,
            pin_memory=data_cfg.eval_pin_memory,
        )
        return train_dataset, eval_dataset, eval_loader

    # ---- scene cache (`dl3dv.cache_dir`) ----

    def _cache_key(self):
        """(12-hex key, JSON text) of everything that shapes a scene's cached Parser / points:
        data.parser, input (minus the image-encoder / stream / feature-MLP widths and LRs),
        dl3dv (minus `_CACHE_DL3DV_RUNTIME`), augment (outlier extent), the point grid,
        the backbone's coordinate scaling, head.scale_ref and `CACHE_VERSION`."""
        c = self.cfg
        to = lambda x: OmegaConf.to_container(x, resolve=True) if OmegaConf.is_config(x) else x
        inp = {k: v for k, v in to(c.input).items()
               if not k.startswith(("image_encoder_", "image_stream_", "feature_mlp_"))}
        bb = c.get("backbone")
        bb_keys = ("name", "coord_scale", "coord_scale_mode", "target_height", "target_points_per_voxel",
                   "spacing_scale_min", "spacing_scale_max")
        sel = dict(version=CACHE_VERSION, parser=to(c.data.parser), input=inp, augment=to(c.augment),
                   dl3dv={k: v for k, v in to(c.dl3dv).items() if k not in _CACHE_DL3DV_RUNTIME},
                   point_grid_size=c.trainer.point_grid_size, scale_ref=c.head.scale_ref,
                   backbone=None if bb is None else {k: bb.get(k) for k in bb_keys})
        text = json.dumps(sel, sort_keys=True, default=str, indent=1)
        return hashlib.sha1(text.encode()).hexdigest()[:12], text

    def _cache_ok(self, root, name, with_points):
        """Whether `<root>/<name>` holds a complete cache for this scene's split environment."""
        path = root / name / "meta.pkl"
        if not path.exists():
            return False
        with open(path, "rb") as f:
            meta = pickle.load(f)
        return meta["environment"] == self.split["environment"][name] and (meta["with_points"] or not with_points)

    def _build_scene_cache(self, name, with_points, root):
        """Build one scene as without the cache (`_build_dl3dv_scene` + `_load_points`) and
        write it to `<root>/<name>` (via a temp dir renamed into place, so a dir = complete)."""
        scene, width, sha = self._build_dl3dv_scene(name)
        if with_points:
            self._load_points(scene)
        tmp = root / f".{name}.tmp{os.getpid()}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        if with_points:
            np.save(tmp / "means.npy", scene.means.numpy())
            np.save(tmp / "feat.npy", scene.feat.numpy())
        with open(tmp / "parser.pkl", "wb") as f:
            pickle.dump(scene.parser, f, protocol=pickle.HIGHEST_PROTOCOL)
        fields = {f.name: getattr(scene, f.name) for f in dataclasses.fields(scene) if f.name not in _CACHE_SKIP_FIELDS}
        with open(tmp / "meta.pkl", "wb") as f:
            pickle.dump(dict(fields=fields, width=width, sha=sha, environment=scene.environment,
                             with_points=with_points), f, protocol=pickle.HIGHEST_PROTOCOL)
        dst = root / name
        if dst.exists():   # stale (other environment / without points): replace it
            shutil.rmtree(dst, ignore_errors=True)
        try:
            os.rename(tmp, dst)
        except OSError:    # another process put it in place first
            shutil.rmtree(tmp, ignore_errors=True)

    def _scene_from_cache(self, root, name):
        """(DL3DVScene, feature width, PCA basis sha1) from `<root>/<name>`; points (if
        cached) memory-mapped copy-on-write with `dl3dv.cache_mmap`, else read into RAM."""
        d = root / name
        with open(d / "meta.pkl", "rb") as f:
            meta = pickle.load(f)
        with open(d / "parser.pkl", "rb") as f:
            parser = pickle.load(f)
        train_dataset, eval_dataset, eval_loader = self._scene_datasets(parser)
        scene = DL3DVScene(name, parser, train_dataset, eval_dataset, eval_loader, None, None,
                           environment=self.split["environment"][name])
        for k, v in meta["fields"].items():
            setattr(scene, k, v)
        if meta["with_points"]:
            mode = "c" if self.cfg.dl3dv.cache_mmap else None
            scene.means = torch.from_numpy(np.load(d / "means.npy", mmap_mode=mode))
            scene.feat = torch.from_numpy(np.load(d / "feat.npy", mmap_mode=mode))
        return scene, meta["width"], meta["sha"]

    def _cached_scenes(self, names, with_points):
        """Scenes `names` from the cache; those missing are built first, in a fork pool of
        `dl3dv.cache_workers` processes per rank (rank r builds every world_size-th missing
        scene), then every rank waits until all are in place. `with_points` = names whose
        points are needed (train + eval_unseen)."""
        global _CACHE_TRAINER
        dl3dv = self.cfg.dl3dv
        key, text = self._cache_key()
        root = Path(dl3dv.cache_dir) / key
        root.mkdir(parents=True, exist_ok=True)
        if not (root / "key.json").exists():
            tmp = root / f".key.json.{os.getpid()}"
            tmp.write_text(text)
            os.replace(tmp, root / "key.json")
        failed_dir = root / "_failed"
        t0 = time.time()
        missing = [n for n in names if not self._cache_ok(root, n, n in with_points)]
        if self.is_main:
            print(f"DL3DV cache {root}: {len(names) - len(missing)} / {len(names)} scenes cached, "
                  f"{len(missing)} to build")
        mine = missing[self.rank :: self.world_size]
        if mine:
            workers = dl3dv.cache_workers or max(1, len(os.sched_getaffinity(0)) // self.world_size)
            workers = min(workers, len(mine))
            print(f"Rank {self.rank}: building {len(mine)} scene caches in {workers} processes")
            for n in mine:
                (failed_dir / f"{n}.txt").unlink(missing_ok=True)
            _CACHE_TRAINER = self
            errors = []
            with mp.get_context("fork").Pool(workers) as pool:
                it = pool.imap_unordered(_cache_build_worker, [(n, n in with_points, str(root)) for n in mine])
                for _ in tqdm(range(len(mine)), desc=f"DL3DV cache build (rank {self.rank})",
                              disable=not self.is_main):
                    # A worker silent for 30 min = hung (fork after threads): fail instead of waiting forever.
                    name, err = it.next(timeout=1800)
                    if err is not None:
                        failed_dir.mkdir(exist_ok=True)
                        (failed_dir / f"{name}.txt").write_text(err)
                        errors.append(name)
                        print(f"[{name[:8]}] cache build failed:\n{err}")
            _CACHE_TRAINER = None
            if errors:
                raise RuntimeError(f"rank {self.rank}: {len(errors)} scene cache builds failed "
                                   f"({failed_dir}), e.g. {errors[:3]}")
        # Wait for the other ranks' builds (a scene's dir appears when it is complete).
        while True:
            left = [n for n in missing if not (root / n / "meta.pkl").exists()]
            bad = [n for n in missing if (failed_dir / f"{n}.txt").exists()]
            if bad:
                raise RuntimeError(f"scene cache builds failed on another rank ({failed_dir}): {bad[:3]}")
            if not left:
                break
            time.sleep(5)
        if missing:
            print(f"Rank {self.rank}: scene caches built in {time.time() - t0:.0f} s")
        t1 = time.time()
        with ThreadPoolExecutor(max(dl3dv.load_threads, 16)) as pool:
            scenes = list(tqdm(pool.map(lambda n: self._scene_from_cache(root, n), names), total=len(names),
                               desc="DL3DV scenes (cache)", disable=not self.is_main))
        print(f"Rank {self.rank}: {len(names)} scenes read from the cache in {time.time() - t1:.0f} s "
              f"(points {'memory-mapped' if dl3dv.cache_mmap else 'in RAM'})")
        return scenes

    @staticmethod
    def _rotate_parser(parser, rot):
        """Rotate the scene by `rot` [3, 3] about the origin: camera poses and COLMAP
        points; `parser.transform` maps raw COLMAP coordinates into the rotated frame."""
        parser.camtoworlds = parser.camtoworlds.copy()
        parser.camtoworlds[:, :3, :] = rot @ parser.camtoworlds[:, :3, :]
        parser.points = (parser.points @ rot.T).astype(parser.points.dtype)
        T = np.eye(4)
        T[:3, :3] = rot
        parser.transform = T @ parser.transform

    @staticmethod
    def _rescale_parser(parser, scale):
        """Scale the normalized scene by `scale` about the origin: camera centers
        and COLMAP points move, orientations and intrinsics stay (renders are
        unchanged); `parser.transform` maps raw COLMAP coordinates (e.g. the EDGS
        points) into the scaled frame."""
        parser.camtoworlds = parser.camtoworlds.copy()
        parser.camtoworlds[:, :3, 3] *= scale
        parser.points = parser.points * scale
        parser.transform = np.diag([scale, scale, scale, 1.0]) @ parser.transform
        parser.scene_scale *= scale

    def _load_points(self, scene):
        """All valid EDGS points of `scene` (outliers removed) into `scene.means`
        / `scene.feat` (rgb + standardized features, fp16); sets `num_points`."""
        edgs_dir = self.cfg.input.edgs_dir.format(scene=scene.name)
        edgs = load_edgs_points(OmegaConf.merge(self.cfg.input, {"max_points": None}), edgs_dir,
                                scene.parser, scene.train_dataset.indices)
        means, info = edgs["means"], edgs["info"]

        # Outlier filter as in `Trainer._build_scene` (LitePT's 2^16 voxels per axis).
        half_extent = (2**16 - 1) * self.cfg.trainer.point_grid_size / 2
        if self.cfg.augment.enabled:
            half_extent = (half_extent - self.cfg.trainer.point_grid_size) / max_expansion(self.cfg.augment)
        keep = (np.abs(means - np.median(means, axis=0)) < half_extent).all(axis=1)

        parts = [edgs["rgb"][keep]] if self.direct_channels else []
        if edgs["features"] is not None:
            parts.append(edgs["features"][keep])
        if self.cfg.input.sky:
            # Sky flag = last feature channel (unstandardized), as in `Trainer._build_scene`.
            parts.append(edgs["is_sky"][keep, None].astype(np.float32))
        scene.feat = torch.from_numpy(np.concatenate(parts, axis=1).astype(np.float16))
        scene.means = torch.from_numpy(means[keep])
        is_sky = edgs["is_sky"][keep]
        scene.num_sky = int(is_sky.sum())
        scene.num_sky_removed = int((edgs["is_sky"] & ~keep).sum())
        if scene.num_sky and is_sky[: len(is_sky) - scene.num_sky].any():
            raise ValueError(f"[{scene.name[:8]}] sky rows are not the last rows")

        if self.cfg.input.pos_radius == "sigma":
            # |mu| + k sigma of all valid scene points (as `Trainer._build_scene`).
            mu, sigma = edgs["scene_mu"], edgs["scene_sigma"]
            scene.fixed_pos_radius = float(np.linalg.norm(mu) + self.cfg.input.pos_sigma_k * sigma)
        elif self.cfg.input.pos_radius != "percentile":
            raise ValueError(f"input.pos_radius must be percentile or sigma, got {self.cfg.input.pos_radius!r}")

        target = self.cfg.dl3dv.points_bounded if scene.environment == "bounded" else self.cfg.dl3dv.points_unbounded
        scene.num_points = min(target, len(scene.means) - scene.num_sky)
        bb = self.cfg.get("backbone")
        height_info = ""
        if bb is not None and bb.name != "litept" and bb.coord_scale_mode == "height":
            z = scene.means[: len(scene.means) - scene.num_sky, 2].numpy()
            lo, hi = np.percentile(z[:: max(1, len(z) // 2_000_000)], [1, 99])
            scene.utonia_scale = float(bb.target_height / (hi - lo))
            height_info = f"; height {hi - lo:.2f} -> Utonia scale {scene.utonia_scale:.3f}"
        elif bb is not None and bb.name != "litept" and bb.coord_scale_mode == "spacing":
            scene_pts = scene.means[: len(scene.means) - scene.num_sky].numpy()
            sub =scene_pts[np.random.default_rng(0).permutation(len(scene_pts))[: scene.num_points]]
            s_fit, r1, r_fit = _spacing_scale(sub, bb.coord_scale, bb.target_points_per_voxel,
                                              bb.spacing_scale_min, bb.spacing_scale_max)
            scene.utonia_scale = s_fit
            height_info = (f"; points per Utonia voxel {r1:.2f} at scale 1 -> Utonia scale {s_fit:.3f} "
                           f"({r_fit:.2f} per voxel)")
        elif bb is not None and bb.name != "litept" and bb.coord_scale_mode != "fixed":
            raise ValueError(f"backbone.coord_scale_mode must be fixed, height or spacing, got {bb.coord_scale_mode!r}")
        up = getattr(scene, "up_info", None)
        if up is not None:
            height_info += (f"; up-aligned: camera up was {up['camera_up_deg']:.1f} deg from +z"
                            + (f", ground plane {up['ground_deg']:.1f} deg after it ({up['ground_inliers']} inliers)"
                               if up.get("ground_deg") is not None else
                               (", no ground plane" if up["mode"] == "camera_ground" else "")))
        if self.cfg.input.backbone_input == "utonia" and self.cfg.input.normals == "pca":
            # 3 extra channels after the sky flag (before the scale-ref column),
            # split off again before the model (`Trainer._split_normals`).
            scene.feat = torch.cat([scene.feat, self._normals(scene)], dim=1)
        if self.cfg.head.scale_ref != "none":
            # Extra last channel (after the sky flag), split off again before the model.
            scene.feat = torch.cat([scene.feat, self._log_scale_ref(scene)[:, None]], dim=1)
        if self.cfg.input.image_source == "convnext":
            # 3 extra last channels [ref view (parser index), ref u, ref v] (after the
            # scale-ref column), split off first before the model (`Trainer._split_ref`).
            # fp16 holds view indices < 2048 exactly; uv to ~0.25 px.
            ref_cam = edgs["ref_cam"][keep]
            if ref_cam.max() >= 2048:
                raise ValueError(f"[{scene.name[:8]}] {ref_cam.max() + 1} views: too many for the fp16 ref column")
            ref = np.concatenate([ref_cam[:, None].astype(np.float32), edgs["ref_uv"][keep]], axis=1)
            scene.feat = torch.cat([scene.feat, torch.from_numpy(ref.astype(np.float16))], dim=1)
        if self.cfg.dl3dv.max_radius_mult is not None:
            # (041) Drop scene rows beyond max_radius_mult x target_radius (sky rows stay last).
            n_scene = len(scene.means) - scene.num_sky
            far = scene.means[:n_scene].norm(dim=1) >= self.cfg.dl3dv.max_radius_mult * self.cfg.dl3dv.target_radius
            rows = torch.cat([torch.nonzero(~far).squeeze(1), torch.arange(n_scene, len(scene.means))])
            scene.means, scene.feat = scene.means[rows].contiguous(), scene.feat[rows].contiguous()
            scene.num_points = min(target, len(scene.means) - scene.num_sky)
        print(
            f"[{scene.name[:8]}] {scene.environment}: {len(scene.means)} points ({info['num_valid']} valid, "
            f"{(~keep).sum()} outliers removed), {scene.num_points} per forward; {len(scene.train_dataset)} train / "
            f"{len(scene.eval_dataset)} eval views; reprojection median {info['align_median_px']:.2f} px; "
            f"scale {scene.scale:.3f}, EDGS r95 {np.percentile(np.linalg.norm(means[keep], axis=1), 95):.2f}"
            + (f"; {scene.num_sky} sky points (all per forward, {scene.num_sky_removed} removed as outliers)"
               if scene.num_sky or scene.num_sky_removed else "")
            + (f"; PE radius {scene.fixed_pos_radius:.3f}" if scene.fixed_pos_radius is not None else "")
            + height_info
        )

    def _log_scale_ref(self, scene):
        """Per-row log reference scale of `scene.means` (`head.scale_ref="knn"`,
        fp16): the precomputed 3-NN RMS distance in the scene's full cloud (sky
        rows among the sky rows), x (N_scene / num_points)^(1/3) for the scene
        rows since a forward sees a uniform random subset of `num_points` of
        them (spacing ~ density^(-1/3); all sky rows are in every forward).
        Same in training and eval with frustum_cull none / subset (culling a
        subset keeps its density)."""
        if self.cfg.trainer.frustum_cull == "full":
            raise NotImplementedError("head.scale_ref with trainer.frustum_cull=full (subset density differs)")
        if self.cfg.dl3dv.scale_ref_dir is None:
            raise ValueError("head.scale_ref='knn' needs dl3dv.scale_ref_dir")
        path = Path(self.cfg.dl3dv.scale_ref_dir.format(scene=scene.name)) / "knn.npz"
        z = np.load(path)
        n, n_sky = len(scene.means), scene.num_sky
        checksum = float(scene.means.double().sum())
        if int(z["n"]) != n or int(z["num_sky"]) != n_sky or abs(float(z["checksum"]) - checksum) > 1e-6 * max(1.0, abs(checksum)):
            raise ValueError(f"[{scene.name[:8]}] {path} was made for other points (n {int(z['n'])} vs {n}, sky "
                             f"{int(z['num_sky'])} vs {n_sky}, checksum {float(z['checksum']):.6g} vs {checksum:.6g}); "
                             "rerun scripts/032_knn_scale_ref.py with this config")
        # Floor: duplicate points (distance 0) would give -inf.
        log_ref = np.log(np.maximum(z["dist"].astype(np.float64), 1e-4))
        n_scene = n - n_sky
        log_ref[:n_scene] += np.log(n_scene / scene.num_points) / 3.0
        return torch.from_numpy(log_ref.astype(np.float16))

    def _normals(self, scene):
        """Per-row unit normals of `scene.means` (fp16 [N, 3], training frame; sky
        rows zero) from `dl3dv.normals_dir`, checked against the points like
        `knn.npz`."""
        if self.cfg.dl3dv.normals_dir is None:
            raise ValueError("input.normals='pca' needs dl3dv.normals_dir")
        path = Path(self.cfg.dl3dv.normals_dir.format(scene=scene.name)) / "normals.npz"
        z = np.load(path)
        n, n_sky = len(scene.means), scene.num_sky
        checksum = float(scene.means.double().sum())
        if int(z["n"]) != n or int(z["num_sky"]) != n_sky or abs(float(z["checksum"]) - checksum) > 1e-6 * max(1.0, abs(checksum)):
            raise ValueError(f"[{scene.name[:8]}] {path} was made for other points (n {int(z['n'])} vs {n}, sky "
                             f"{int(z['num_sky'])} vs {n_sky}, checksum {float(z['checksum']):.6f} vs {checksum:.6f}; "
                             f"up {getattr(scene, 'up_info', None)}); rerun scripts/033_normals.py with this config")
        return torch.from_numpy(z["normal"].astype(np.float16))

    def _eval_rows(self, scene):
        """The fixed subset of `scene`'s points used for eval (same every eval / run)."""
        return _eval_rows(scene, self.cfg.input.seed)

    def _eval_view(self, scene):
        """`scene.eval_view`: a `DL3DVScene` sharing `scene`'s parser and eval
        loader, with its fixed eval subset of points in fp32 (what `eval_scene`
        feeds the model). Made on first use; in lazy mode the scene's points are
        loaded for it and freed again unless it is a loaded training scene."""
        if scene.eval_view is None:
            loaded_here = scene.means is None
            if loaded_here:
                self._load_points(scene)
            rows = self._eval_rows(scene)
            scene.eval_view = DL3DVScene(
                scene.name, scene.parser, scene.train_dataset, scene.eval_dataset, scene.eval_loader,
                scene.means[rows].contiguous(), scene.feat[rows].float(),
                environment=scene.environment, num_points=scene.num_points,
                fixed_pos_radius=scene.fixed_pos_radius, utonia_scale=scene.utonia_scale,
            )
            if loaded_here:
                scene.means = scene.feat = None
        return scene.eval_view

    def _train_points(self, scene, batch):
        """Input points of one training micro-batch, in the main process (see
        `_sample_points`; `_PointsCollate` does the same in the loader workers).
        Upcasts the features on the GPU."""
        if scene.means is None:
            self._load_points(scene)
        means, feat, pos_radius, keep_frac = _sample_points(scene, batch, self._points_args())
        return (means.to(self.device, non_blocking=True), feat.to(self.device, non_blocking=True).float(),
                pos_radius, keep_frac)

    def _points_args(self):
        trainer = self.cfg.trainer
        return dict(
            cull=trainer.frustum_cull, margin=trainer.cull_margin, near_plane=trainer.near_plane,
            resample=self.cfg.dl3dv.resample_points, seed=self.cfg.input.seed,
            pe_percentile=None if self.cfg.input.pos_encoding == "none" else self.cfg.input.pos_percentile,
        )

    @torch.no_grad()
    def eval(self):
        """Both eval groups; scenes split over the ranks, results on rank 0.
        Logs `<group>/<hash[:8]>/<metric>`, `<group>/<metric>` (mean over the
        group's scenes) and `<group>/<environment>/<metric>`."""
        groups = {"eval_seen": self.eval_seen, "eval_unseen": self.eval_unseen}
        every = self.cfg.trainer.stream_ablation_every
        if every and self.cfg.input.backbone_input == "utonia" and (self.step + 1) % every == 0:
            self._eval_stream_ablation(groups)
        results = {}
        for group, scenes in groups.items():
            results[group] = {
                scene.name: self.eval_scene(self._eval_view(scene))
                for i, scene in enumerate(tqdm(scenes, desc=group))
                if i % self.world_size == self.rank
            }
        if self.world_size > 1:
            gathered = [None] * self.world_size if self.is_main else None
            dist.gather_object(results, gathered, dst=0)
            if not self.is_main:
                return
            results = {g: {k: v for r in gathered for k, v in r[g].items()} for g in groups}

        log = {"step": self.step}
        for group, scenes in groups.items():
            per_env = {}
            for scene in scenes:
                metrics = results[group][scene.name]
                images = metrics.pop("images")
                stats = {k: sum(v) / len(v) for k, v in metrics.items()}
                print(
                    f"[eval step {self.step}] {group} {scene.name[:8]} ({scene.environment}) "
                    f"PSNR: {stats['psnr']:.3f}, SSIM: {stats['ssim']:.4f}, "
                    f"LPIPS: {stats['lpips']:.3f} ({len(metrics['psnr'])} images)"
                )
                prefix = f"{group}/{scene.name[:8]}/"
                log.update({f"{prefix}{k}": v for k, v in stats.items()})
                log[f"{prefix}images"] = [wandb.Image(image, caption=caption) for image, caption in images]
                per_env.setdefault(scene.environment, []).append(stats)
            all_stats = [s for env_stats in per_env.values() for s in env_stats]
            for k in ("psnr", "ssim", "lpips"):
                log[f"{group}/{k}"] = sum(s[k] for s in all_stats) / len(all_stats)
                for env, env_stats in per_env.items():
                    log[f"{group}/{env}/{k}"] = sum(s[k] for s in env_stats) / len(env_stats)
            print(
                f"[eval step {self.step}] {group} mean over {len(all_stats)} scenes: "
                f"PSNR: {log[f'{group}/psnr']:.3f}, SSIM: {log[f'{group}/ssim']:.4f}, "
                f"LPIPS: {log[f'{group}/lpips']:.3f}; "
                + ", ".join(f"{env} PSNR {log[f'{group}/{env}/psnr']:.3f}" for env in sorted(per_env))
            )
        self.logger.log(log)

    @torch.no_grad()
    def _eval_stream_ablation(self, groups):
        """Eval with the image / the backbone stream zeroed (`trainer.stream_ablation_every`):
        PSNR / SSIM / LPIPS per scene and mean, logged as `<group>_no_<stream>/...`."""
        model = self.model.module if hasattr(self.model, "module") else self.model
        log = {"step": self.step}
        for stream in ("image", "point"):
            model.zero_stream = stream
            try:
                results = {}
                for group, scenes in groups.items():
                    results[group] = {}
                    for i, scene in enumerate(scenes):
                        if i % self.world_size == self.rank:
                            m = self.eval_scene(self._eval_view(scene))
                            results[group][scene.name] = {k: sum(v) / len(v) for k, v in m.items() if k != "images"}
            finally:
                model.zero_stream = None
            if self.world_size > 1:
                gathered = [None] * self.world_size if self.is_main else None
                dist.gather_object(results, gathered, dst=0)
                if not self.is_main:
                    continue
                results = {g: {k: v for r in gathered for k, v in r[g].items()} for g in groups}
            for group, scenes in groups.items():
                key = f"{group}_no_{stream}"
                for scene in scenes:
                    for k, v in results[group][scene.name].items():
                        log[f"{key}/{scene.name[:8]}/{k}"] = v
                for k in ("psnr", "ssim", "lpips"):
                    log[f"{key}/{k}"] = sum(results[group][sc.name][k] for sc in scenes) / len(scenes)
                print(f"[eval step {self.step}] {key} mean over {len(scenes)} scenes: PSNR: {log[f'{key}/psnr']:.3f}, "
                      f"SSIM: {log[f'{key}/ssim']:.4f}, LPIPS: {log[f'{key}/lpips']:.3f}; per scene PSNR "
                      + " ".join(f"{sc.name[:8]} {results[group][sc.name]['psnr']:.2f}" for sc in scenes))
        if self.is_main:
            self.logger.log(log)

    def build_logger(self):
        super().build_logger()
        if self.is_main:
            for group in ("eval_seen", "eval_unseen"):
                self.logger.define_metric(f"{group}/*", step_metric="step")
                for stream in ("image", "point"):
                    self.logger.define_metric(f"{group}_no_{stream}/*", step_metric="step")

    def load_checkpoint(self, path):
        # The scenes and points per forward must match the run being resumed.
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        saved = ckpt["config"].get("dl3dv")
        current = OmegaConf.to_container(self.cfg.dl3dv, resolve=True)
        for key in ("root", "scene_subdir", "split_file", "points_bounded", "points_unbounded", "target_radius",
                    "train_environment", "train_limit"):
            if saved is None or saved[key] != current[key]:
                raise ValueError(f"Config mismatch on resume for dl3dv.{key}: "
                                 f"{None if saved is None else saved[key]} != {current[key]}")
        del ckpt
        super().load_checkpoint(path)
