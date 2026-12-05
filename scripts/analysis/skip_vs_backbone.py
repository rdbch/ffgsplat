#!/usr/bin/env python3
"""Does the head bypass the point encoder (LitePT) through the input -> head skip?

Analysis of a finished run's checkpoints, no training. Four subcommands, each writes into
`--out` (default `$WORK/experiments/skip_vs_backbone/<run tag>`):

  weights    (CPU)  every checkpoint: weight norms per module, relative change between consecutive
                    checkpoints, the head's fusion layer split into backbone / skip columns, and
                    whether optimizer state is stored.                         -> weights.json
  forward    (GPU)  per eval scene x checkpoint (eval mode, the scene's fixed eval subset, as the
                    trainer's eval): contribution of the backbone vs skip channels to the fusion
                    layer, inference ablations (mean / shuffle of either stream, PSNR + change of
                    the Gaussians), feature health (effective rank, dead channels, CKA with the
                    input), ridge probes (kNN spacing, sky flag, predicted scale / opacity).
                                                                               -> fwd/<scene8>_<step>.json
                                                                                  feats/<scene8>_<step>.npz
  grads      (GPU)  per checkpoint: forward + backward of a few training batches (train mode,
                    the training loss, no optimizer step): grad norm and grad / weight per module,
                    |dL/d backbone out| vs |dL/d skip|, and which stream trains the shared input
                    layers (feature MLP, PE).                                   -> grads/<step>.json
  aggregate  (CPU)  tables + plots from the above, scene-ID probe from the saved features.
                                                                               -> summary.md, plots/*.png

Parallel: `forward` takes `--shard i/n` (scenes split round-robin, every checkpoint per scene, so a
scene is built once), `grads` takes `--steps` (one checkpoint per array task). Files are per
(scene, step) / step, so shards never write the same file and a rerun skips finished ones.

Fusion point: 031 has `skip=concat` and `hidden_dim>0`: the head's first layer `head_mlp[0]` sees
z = [backbone out (C_b) | GELU(Linear(x0)) (skip_dim)], x0 = [rgb | feature MLP(image features) | PE].
Everything below hooks that layer (and `skip_proj` for x0).
"""
import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

WORK = Path("/projects/hpc/radub")
REPO = WORK / "ffgsplat"
sys.path.insert(0, str(REPO))

DEFAULT_STEPS = ["004999", "014999", "029999", "059999", "099999", "149999", "199999"]
MODES = ["ref", "ref2", "bb_mean", "bb_shuf", "sk_mean", "sk_shuf"]
PROBE_POINTS = 20000
SAVE_POINTS = 5000
KNN = 8


# ----------------------------------------------------------------------------- helpers

def run_paths(run_dir, steps):
    run_dir = Path(run_dir) if Path(run_dir).is_absolute() else REPO / run_dir
    return run_dir, [run_dir / "ckpts" / f"step_{s}.pt" for s in steps]


def module_group(name):
    """Parameter name -> analysis group: LitePT down to its stage / block level, the rest by its
    top-level module."""
    parts = name.split(".")
    if parts[0] == "backbone":
        keep = []
        for p in parts[1:]:
            keep.append(p)
            if re.fullmatch(r"(enc|dec)\d+|stem|embedding", p) or len(keep) == 2:
                break
        return "backbone." + ".".join(keep)
    return parts[0]


def eff_rank(x):
    x = x.float() - x.float().mean(0, keepdim=True)
    s = torch.linalg.svdvals(x)
    p = s / s.sum().clamp_min(1e-12)
    return float(torch.exp(-(p * (p + 1e-12).log()).sum()))


def dead_frac(x):
    std = x.float().std(0)
    return float((std < 0.01 * std.median().clamp_min(1e-12)).float().mean())


def linear_cka(x, y):
    x = x.float() - x.float().mean(0, keepdim=True)
    y = y.float() - y.float().mean(0, keepdim=True)
    xy = (x.T @ y).pow(2).sum()
    return float(xy / ((x.T @ x).pow(2).sum().sqrt() * (y.T @ y).pow(2).sum().sqrt()).clamp_min(1e-12))


def ridge_r2(x, y, gen):
    """Held-out R^2 (80 / 20 split of the rows) of a ridge regression x -> y, x standardized."""
    n = len(x)
    perm = torch.randperm(n, generator=gen, device="cpu").to(x.device)
    tr, te = perm[: int(0.8 * n)], perm[int(0.8 * n):]
    x = x.double()
    y = y.double().reshape(n, -1)
    mu, sd = x[tr].mean(0), x[tr].std(0).clamp_min(1e-8)
    x = torch.cat([(x - mu) / sd, torch.ones(n, 1, dtype=x.dtype, device=x.device)], 1)
    a = x[tr].T @ x[tr]
    lam = 1e-3 * a.diagonal().mean()
    w = torch.linalg.solve(a + lam * torch.eye(len(a), dtype=a.dtype, device=a.device), x[tr].T @ y[tr])
    res = ((x[te] @ w - y[te]) ** 2).sum(0)
    tot = ((y[te] - y[tr].mean(0)) ** 2).sum(0).clamp_min(1e-12)
    return float((1 - res / tot).mean())


def knn_spacing(ref, query, k=KNN, chunk=512):
    """Mean distance of each query point to its k nearest `ref` points (itself excluded)."""
    out = []
    for i in range(0, len(query), chunk):
        d = torch.cdist(query[i:i + chunk], ref)
        out.append(d.topk(k + 1, largest=False).values[:, 1:].mean(1))
    return torch.cat(out)


def qstats(x):
    x = x.float().flatten()
    if len(x) > 2_000_000:
        x = x[torch.randperm(len(x), device=x.device)[:2_000_000]]
    qs = torch.quantile(x, torch.tensor([0.1, 0.5, 0.9], device=x.device))
    return {"mean": float(x.mean()), "p10": float(qs[0]), "p50": float(qs[1]), "p90": float(qs[2])}


def build_trainer(ckpt0, extra=()):
    from omegaconf import OmegaConf
    from core.trainer_dl3dv import DL3DVTrainConfig, TrainerDL3DV
    cfg = OmegaConf.merge(OmegaConf.structured(DL3DVTrainConfig), ckpt0["config"],
                          OmegaConf.from_dotlist(["trainer.cuda_memory_fraction=1.0", "data.eval_num_workers=2",
                                                  *extra]))
    cfg.trainer.output_dir = "/tmp/unused"
    return TrainerDL3DV(cfg), cfg


class Fusion:
    """Hooks on `skip_proj` (captures x0) and `head_mlp[0]` (captures z, optionally replaces one
    stream of z: `mode` = ref | ref2 | <stream>_mean | <stream>_shuf, `groups` = row masks to take
    means / shuffles within). Streams of z: bb (backbone out), sk (input skip) and, with
    `backbone_input=utonia` (033), im (image-feature MLP): z = [LN(bb | sk) | LN(im)]."""

    def __init__(self, model):
        if model.skip != "concat" or model.head_mlp is None:
            raise ValueError("expects skip=concat and hidden_dim>0")
        self.fuse = model.head_mlp[0]
        self.skip_dim = model.skip_proj[0].out_features
        self.img_dim = 0
        if model.image_mlp is not None:
            self.img_dim = [m for m in model.image_mlp if isinstance(m, torch.nn.Linear)][-1].out_features
        self.cb = self.fuse.in_features - self.skip_dim - self.img_dim
        self.sl = {"bb": slice(0, self.cb), "sk": slice(self.cb, self.cb + self.skip_dim)}
        if self.img_dim:
            self.sl["im"] = slice(self.cb + self.skip_dim, self.fuse.in_features)
        self.modes = ["ref", "ref2"] + [f"{k}_{m}" for k in self.sl for m in ("mean", "shuf")]
        self.mode, self.groups, self.perm = "ref", None, None
        self.x0 = self.z = None
        self.keep_grad = False
        self.h = [model.skip_proj.register_forward_pre_hook(self._x0),
                  self.fuse.register_forward_pre_hook(self._z)]

    def _x0(self, mod, inputs):
        self.x0 = inputs[0]

    def _z(self, mod, inputs):
        z = inputs[0]
        if self.mode in ("ref", "ref2"):
            self.z = z
            if self.keep_grad and z.requires_grad:
                z.retain_grad()
            return None
        sl = self.sl[self.mode.split("_")[0]]
        z = z.clone()
        part = z[:, sl]
        for g in self.groups:
            if self.mode.endswith("mean"):
                part[g] = part[g].mean(0, keepdim=True)
            else:
                rows = g.nonzero().squeeze(1)
                shuf = torch.randperm(len(rows), generator=self.perm).to(rows.device)
                part[rows] = part[rows[shuf]]
        z[:, sl] = part
        self.z = z
        return (z,)

    def remove(self):
        for h in self.h:
            h.remove()


def point_inputs(trainer, coord, feat, utonia_scale=1.0, rot=None):
    """The model input exactly as `Trainer.eval_scene` builds it."""
    from core.trainer import Point
    feat, log_scale_ref = trainer._split_scale_ref(feat)
    feat, normals = trainer._split_normals(feat)
    point = Point(coord=coord, feat=feat, grid_size=trainer.cfg.trainer.point_grid_size,
                  offset=torch.tensor([coord.shape[0]], device=coord.device))
    if log_scale_ref is not None:
        point["log_scale_ref"] = log_scale_ref
        if trainer.cfg.input.scale_ref_feature:
            point["feat"] = trainer._scale_ref_input(feat, log_scale_ref)
    trainer._utonia_input(point, coord, feat, normals, rot, utonia_scale)
    return point, feat


def activate(trainer, coord, s, feat):
    s = trainer._sky_sh0_only({k: v.float() for k, v in s.items()}, feat)
    return {"means": coord + s["offsets"] if "offsets" in s else coord, "quats": s["quats"],
            "scales": torch.exp(s["scales"]), "opacities": torch.sigmoid(s["opacities"]),
            "colors": torch.cat([s["sh0"], s["shN"]], dim=1), "raw": s}


def render_psnr(trainer, g, views, sh_degree):
    from gsplat.rendering import rasterization
    cfg = trainer.cfg.trainer
    out = []
    for v in views:
        h, w = v["gt"].shape[:2]
        rgb = rasterization(means=g["means"], quats=g["quats"], scales=g["scales"], opacities=g["opacities"],
                            colors=g["colors"], viewmats=torch.linalg.inv(v["c2w"])[None], Ks=v["K"][None],
                            width=w, height=h, sh_degree=sh_degree, near_plane=cfg.near_plane,
                            far_plane=cfg.far_plane)[0][0].clamp(0, 1)
        out.append(float(-10 * torch.log10(((rgb - v["gt"]) ** 2).mean().clamp_min(1e-12))))
    return out


# ----------------------------------------------------------------------------- weights

def cmd_weights(args):
    _, paths = run_paths(args.run_dir, args.steps or sorted(p.stem[5:] for p in
                                                            (run_paths(args.run_dir, [])[0] / "ckpts").glob("step_*.pt")))
    res = {"steps": [], "has_optimizer": None, "groups": {}, "fusion": []}
    prev = None
    for p in paths:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        if res["has_optimizer"] is None:
            res["has_optimizer"] = sorted(k for k in ck if "optim" in k.lower())
            res["ckpt_keys"] = sorted(ck.keys())
        sd = {k: v.float() for k, v in ck["model"].items() if v.is_floating_point()}
        step = int(ck["step"])
        res["steps"].append(step)
        norms, deltas = {}, {}
        for k, v in sd.items():
            g = module_group(k)
            norms[g] = norms.get(g, 0.0) + float(v.pow(2).sum())
            if prev is not None and k in prev:
                deltas[g] = deltas.get(g, 0.0) + float((v - prev[k]).pow(2).sum())
        for g in norms:
            e = res["groups"].setdefault(g, {"norm": [], "rel_change": []})
            e["norm"].append(math.sqrt(norms[g]))
            e["rel_change"].append(math.sqrt(deltas[g]) / max(math.sqrt(norms[g]), 1e-12) if prev is not None else None)
        w = sd["head_mlp.0.weight"]
        skip_dim = sd["skip_proj.0.weight"].shape[0]
        img_keys = sorted((k for k in sd if k.startswith("image_mlp.") and k.endswith(".weight")),
                          key=lambda k: int(k.split(".")[1]))
        img_dim = sd[img_keys[-1]].shape[0] if img_keys else 0
        cb = w.shape[1] - skip_dim - img_dim
        wb, ws, wi = w[:, :cb], w[:, cb:cb + skip_dim], w[:, cb + skip_dim:]
        res["fusion"].append({"step": step, "c_b": cb, "skip_dim": skip_dim, "img_dim": img_dim,
                              "norm_bb": float(wb.norm()), "norm_skip": float(ws.norm()),
                              "per_col_bb": float(wb.norm(dim=0).mean()), "per_col_skip": float(ws.norm(dim=0).mean()),
                              **({"per_col_img": float(wi.norm(dim=0).mean())} if img_dim else {})})
        prev = sd
        print(f"step {step}: fusion |W_bb| {wb.norm():.3f} |W_skip| {ws.norm():.3f} "
              f"(per column {wb.norm(dim=0).mean():.4f} / {ws.norm(dim=0).mean():.4f})", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "weights.json").write_text(json.dumps(res, indent=1))


# ----------------------------------------------------------------------------- forward

@torch.no_grad()
def cmd_forward(args):
    from core.trainer import bn_batch_stats
    _, paths = run_paths(args.run_dir, args.steps)
    ckpts = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
    trainer, cfg = build_trainer(ckpts[0])
    names = [(g, n) for g in ("eval_seen", "eval_unseen") for n in trainer.split[g]]
    if args.scenes:
        names = [(g, n) for g, n in names if any(n.startswith(p) for p in args.scenes)]
    if not args.queue:
        i, n = map(int, args.shard.split("/"))
        names = names[i::n]
    first = trainer._build_dl3dv_scene(names[0][1])   # feature width for the model
    trainer.feature_channels = first[1] + int(cfg.input.sky) + int(cfg.input.scale_ref_feature)
    trainer.build_model()
    model, device = trainer.model, trainer.device
    max_off = float(cfg.head.max_offset)
    (args.out / "fwd").mkdir(parents=True, exist_ok=True)
    (args.out / "feats").mkdir(parents=True, exist_ok=True)
    print(f"{'queue' if args.queue else 'shard ' + args.shard}: {len(names)} scenes; "
          f"steps {[c['step'] for c in ckpts]}", flush=True)

    claimed = 0
    for group, name in names:
        todo = [(c, s) for c, s in zip(ckpts, args.steps) if not (args.out / "fwd" / f"{name[:8]}_{s}.json").exists()]
        if not todo or not claim(args, f"fwd_{name[:8]}"):
            continue
        t0 = time.time()
        scene = first[0] if name == names[0][1] else trainer._build_dl3dv_scene(name)[0]
        view = trainer._eval_view(scene)
        coord, feat_in = view.means.to(device), view.feat.to(device)
        is_sky = (feat_in[:, -1] > 0.5) if cfg.input.sky else torch.zeros(len(coord), dtype=torch.bool, device=device)
        groups = [m for m in (~is_sky, is_sky) if m.any()]
        views = []
        for batch in scene.eval_loader:
            for j in range(len(batch["image"])):
                views.append({"c2w": batch["camtoworld"][j].to(device), "K": batch["K"][j].to(device),
                              "gt": batch["image"][j].to(device).float() / 255.0})
        # Probe rows: scene points (spacing / scale / opacity targets) and all points (sky flag).
        gen = torch.Generator().manual_seed(0)
        scene_rows = (~is_sky).nonzero().squeeze(1)
        prow = scene_rows[torch.randperm(len(scene_rows), generator=gen)[:PROBE_POINTS].to(device)]
        arow = torch.randperm(len(coord), generator=gen)[:PROBE_POINTS].to(device)
        srow = torch.randperm(len(coord), generator=gen)[:SAVE_POINTS].to(device)
        spacing = knn_spacing(coord[scene_rows], coord[prow]).log()
        torch.cuda.empty_cache()

        for ckpt, step_s in todo:
            step = int(ckpt["step"])
            model.load_state_dict(ckpt["model"])
            model.eval()
            trainer.step = step
            sh_degree = min(step // cfg.trainer.sh_degree_interval, cfg.head.sh_degree)
            fus = Fusion(model)
            res = {"scene": name, "group": group, "environment": scene.environment, "step": step,
                   "num_points": len(coord), "num_sky": int(is_sky.sum()), "num_views": len(views),
                   "c_b": fus.cb, "skip_dim": fus.skip_dim, "img_dim": fus.img_dim, "modes": {}}
            ref = None
            for mode in fus.modes:
                fus.mode, fus.groups = mode, groups
                fus.perm = torch.Generator().manual_seed(1)
                point, feat = point_inputs(trainer, coord, feat_in, getattr(view, "utonia_scale", 1.0) or 1.0)
                with bn_batch_stats(model, cfg.trainer.eval_bn_batch_stats), trainer._autocast():
                    s = model(point, pos_radius=view.fixed_pos_radius)
                g = activate(trainer, coord, s, feat)
                m = {"psnr": render_psnr(trainer, g, views, sh_degree)}
                m["psnr_mean"] = float(np.mean(m["psnr"]))
                if mode == "ref":
                    ref = g
                    z, x0 = fus.z.float(), fus.x0.float()
                    res.update(analyse_features(fus, model, z, x0, g, is_sky, prow, arow, spacing, max_off))
                    np.savez(args.out / "feats" / f"{name[:8]}_{step_s}.npz",
                             **{n: z[srow, fus.sl[k]].half().cpu().numpy() for n, k in (("out", "bb"), ("skip", "sk"), ("img", "im")) if k in fus.sl},
                             x0=x0[srow].half().cpu().numpy(), is_sky=is_sky[srow].cpu().numpy())
                    del z, x0
                else:
                    sc = ~is_sky
                    r, a = ref["raw"], g["raw"]
                    m["delta"] = {
                        "log_scale": float((a["scales"] - r["scales"])[sc].abs().mean()),
                        "opacity": float((g["opacities"] - ref["opacities"])[sc].abs().mean()),
                        "rgb": float(0.28209479177387814 * (a["sh0"] - r["sh0"])[sc].abs().mean()),
                        "offset_vox": float(((a["offsets"] - r["offsets"])[sc].norm(dim=1) / cfg.trainer.point_grid_size).mean())
                        if "offsets" in a else None,
                    }
                res["modes"][mode] = m
                del s, g, point
                torch.cuda.empty_cache()
            fus.remove()
            del ref
            torch.cuda.empty_cache()
            (args.out / "fwd" / f"{name[:8]}_{step_s}.json").write_text(json.dumps(res))
            ps = res["modes"]
            print(f"[{group} {name[:8]} {step}] PSNR ref {ps['ref']['psnr_mean']:.2f} ref2 {ps['ref2']['psnr_mean']:.2f} "
                  f"bb_mean {ps['bb_mean']['psnr_mean']:.2f} bb_shuf {ps['bb_shuf']['psnr_mean']:.2f} "
                  f"sk_mean {ps['sk_mean']['psnr_mean']:.2f} sk_shuf {ps['sk_shuf']['psnr_mean']:.2f} "
                  + (f"im_mean {ps['im_mean']['psnr_mean']:.2f} im_shuf {ps['im_shuf']['psnr_mean']:.2f} " if 'im_mean' in ps else "")
                  + f"; "
                  f"bb share {res['contrib']['scene']['mean']:.3f}; R2 spacing out {res['probe']['spacing']['out']:.3f} "
                  f"x0 {res['probe']['spacing']['x0']:.3f}; peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        scene.eval_view = None
        del views, coord, feat_in, scene
        torch.cuda.empty_cache()
        print(f"  {name[:8]} done in {time.time() - t0:.0f} s", flush=True)
        finish(args)
        claimed += 1
    del trainer, model
    torch.cuda.empty_cache()
    return claimed


def analyse_features(fus, model, z, x0, g, is_sky, prow, arow, spacing, max_off):
    w = fus.fuse.weight.float()
    norms, k = {n: [] for n in fus.sl}, 262144
    for i in range(0, len(z), k):
        for n, sl in fus.sl.items():
            norms[n].append((z[i:i + k, sl] @ w[:, sl].T).norm(dim=1))
    norms = {n: torch.cat(v) for n, v in norms.items()}
    tot = sum(norms.values()).clamp_min(1e-12)
    share = {n: v / tot for n, v in norms.items()}
    contrib = share["bb"]
    feats = {"out": z[:, fus.sl["bb"]], "skip": z[:, fus.sl["sk"]], "x0": x0}
    if "im" in fus.sl:
        feats["img"] = z[:, fus.sl["im"]]
    out_f, skip_f = feats["out"], feats["skip"]
    res = {"contrib": {"scene": qstats(contrib[~is_sky])},
           "contrib_streams": {n: float(v[~is_sky].mean()) for n, v in share.items()},
           "act_norm": {n: float(f[~is_sky].norm(dim=1).mean()) for n, f in feats.items()}}
    if is_sky.any():
        res["contrib"]["sky"] = qstats(contrib[is_sky])
    o, s, x = out_f[prow], skip_f[prow], x0[prow]
    res["health"] = {"eff_rank": {n: eff_rank(f[prow]) for n, f in feats.items()},
                     "dims": {n: f.shape[1] for n, f in feats.items()},
                     "dead": {n: dead_frac(f[prow]) for n, f in feats.items() if n != "x0"},
                     "cka": {"out_x0": linear_cka(o, x), "skip_x0": linear_cka(s, x), "out_skip": linear_cka(o, s),
                             **({"img_out": linear_cka(feats["img"][prow], o)} if "img" in feats else {})}}
    raw = g["raw"]
    targets = {"spacing": (prow, spacing),
               "pred_log_scale": (prow, raw["scales"][prow].amax(1)),
               "pred_opacity": (prow, raw["opacities"][prow]),
               "pred_offset_norm": (prow, raw["offsets"][prow].norm(dim=1) / max(max_off, 1e-12)) if "offsets" in raw else None,
               "sky": (arow, is_sky[arow].float()) if is_sky.any() else None}
    res["probe"] = {}
    for tname, tv in targets.items():
        if tv is None:
            continue
        rows, y = tv
        gen = torch.Generator().manual_seed(2)
        res["probe"][tname] = {src: ridge_r2(f[rows], y, gen.manual_seed(2))
                               for src, f in feats.items()}
    return res


# ----------------------------------------------------------------------------- grads

def cmd_grads(args):
    import random
    from fused_ssim import fused_ssim
    from gsplat.rendering import rasterization
    from core.trainer import _collate_camera_batch
    from data.augment import augment_with_rotation
    _, paths = run_paths(args.run_dir, args.steps)
    ck0 = torch.load(paths[0], map_location="cpu", weights_only=False)
    trainer, cfg = build_trainer(ck0)
    names = trainer.split["eval_seen"][: args.grad_scenes]   # eval_seen = training scenes
    built = {nm: trainer._build_dl3dv_scene(nm) for nm in names}
    trainer.feature_channels = next(iter(built.values()))[1] + int(cfg.input.sky) + int(cfg.input.scale_ref_feature)
    trainer.build_model()
    model, device = trainer.model, trainer.device
    (args.out / "grads").mkdir(parents=True, exist_ok=True)
    groups_of = {k: module_group(k) for k, _ in model.named_parameters()}
    shared = [k for k in groups_of if k.startswith(("feature_mlp", "pe_proj", "pos_norm"))]

    for path, step_s in zip(paths, args.steps):
        outp = args.out / "grads" / f"{step_s}.json"
        if outp.exists() or not claim(args, f"grad_{step_s}"):
            continue
        ck = ck0 if path == paths[0] else torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        model.train()
        step = int(ck["step"])
        trainer.step = step
        trainer._set_encoder_frozen()   # as train_step does (033: pretrained encoder frozen early on)
        sh_degree = min(step // cfg.trainer.sh_degree_interval, cfg.head.sh_degree)
        acc = {"param": {}, "shared_via": {"bb": {}, "skip": {}}, "dz": {"bb": [], "skip": []}, "loss": []}
        params = dict(model.named_parameters())
        for si, nm in enumerate(names):
            torch.manual_seed(1000 + si)
            random.seed(1000 + si)
            scene = built[nm][0]
            view = trainer._eval_view(scene)
            rng = np.random.default_rng(si)
            idx = rng.choice(len(scene.train_dataset), size=min(args.grad_views, len(scene.train_dataset)), replace=False)
            batch = _collate_camera_batch([scene.train_dataset[int(j)] for j in idx])
            coord = view.means.to(device)
            camtoworlds = batch["camtoworld"].to(device)
            coord, camtoworlds, grid_coord, aug_scale, aug_rot = augment_with_rotation(cfg.augment, coord, camtoworlds,
                                                                                       cfg.trainer.point_grid_size)
            point, feat = point_inputs(trainer, coord, view.feat.to(device),
                                       (getattr(view, "utonia_scale", 1.0) or 1.0), aug_rot)
            if grid_coord is not None:
                point["grid_coord"] = grid_coord
            pos_radius = view.fixed_pos_radius * aug_scale if view.fixed_pos_radius is not None else None
            fus = Fusion(model)
            fus.keep_grad = True
            model.zero_grad(set_to_none=True)
            with trainer._autocast():
                s = model(point, pos_radius=pos_radius)
            z = fus.z
            splats = trainer._sky_sh0_only({k: v.float() for k, v in s.items()}, feat)
            leaves = {k: v.detach().requires_grad_() for k, v in splats.items()}
            colors = torch.cat([leaves["sh0"], leaves["shN"]], 1)
            scales, opac = torch.exp(leaves["scales"]), torch.sigmoid(leaves["opacities"])
            means = coord + leaves["offsets"] if "offsets" in leaves else coord
            reg = (cfg.trainer.opacity_reg * opac.mean() + cfg.trainer.scale_reg * scales.mean()
                   + cfg.trainer.scale_tail_reg * F.relu(scales - cfg.trainer.scale_tail_threshold).sum())
            if reg.requires_grad:
                reg.backward(retain_graph=True)
            pixels = batch["image"].to(device) / 255.0
            nv, H, W = pixels.shape[:3]
            Ks = batch["K"].to(device)
            lsum = 0.0
            for v in range(nv):
                render, alpha, _ = rasterization(means=means, quats=leaves["quats"], scales=scales, opacities=opac,
                                                 colors=colors, viewmats=torch.linalg.inv(camtoworlds[v:v + 1]),
                                                 Ks=Ks[v:v + 1], width=W, height=H, sh_degree=sh_degree,
                                                 near_plane=cfg.trainer.near_plane, far_plane=cfg.trainer.far_plane)
                if cfg.trainer.random_bkgd:
                    shp = (1, 3) if cfg.trainer.random_bkgd_mode == "color" else (1, H, W, 3)
                    render = render + torch.rand(shp, device=device) * (1.0 - alpha)
                gt = pixels[v:v + 1]
                lam = cfg.trainer.ssim_lambda
                loss = (F.l1_loss(render, gt) * (1 - lam) +
                        (1 - fused_ssim(render.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2), padding="valid")) * lam) / nv
                loss.backward(retain_graph=v < nv - 1)
                lsum += loss.item()
            acc["loss"].append(lsum)
            keys = list(splats)
            outs, gouts = [splats[k] for k in keys], [leaves[k].grad for k in keys]
            # dL/dz, then the shared input layers' gradient through each stream separately.
            (gz,) = torch.autograd.grad(outs, [z], gouts, retain_graph=True)
            cb = fus.cb
            for n, sl in fus.sl.items():
                acc["dz"].setdefault({"bb": "bb", "sk": "skip", "im": "img"}[n], []).append(float(gz[:, sl].norm(dim=1).mean()))
            sh_params = [params[k] for k in shared]
            # utonia: x0 is the raw [xyz | rgb | normal], nothing shared between the streams to split
            for tag, mask in ((("bb", fus.sl["bb"]), ("skip", fus.sl["sk"])) if sh_params else ()):
                gm = torch.zeros_like(gz)
                gm[:, mask] = gz[:, mask]
                gr = torch.autograd.grad([z], sh_params, [gm], retain_graph=True, allow_unused=True)
                for k, gk in zip(shared, gr):
                    grp = groups_of[k]
                    acc["shared_via"][tag][grp] = acc["shared_via"][tag].get(grp, 0.0) + (float(gk.pow(2).sum()) if gk is not None else 0.0)
            torch.autograd.backward(outs, gouts)
            gsq, wsq = {}, {}
            for k, p in model.named_parameters():
                grp = groups_of[k]
                gsq[grp] = gsq.get(grp, 0.0) + (float(p.grad.pow(2).sum()) if p.grad is not None else 0.0)
                wsq[grp] = wsq.get(grp, 0.0) + float(p.detach().pow(2).sum())
            for grp in gsq:
                e = acc["param"].setdefault(grp, {"grad": [], "grad_over_w": []})
                e["grad"].append(math.sqrt(gsq[grp]))
                e["grad_over_w"].append(math.sqrt(gsq[grp]) / max(math.sqrt(wsq[grp]), 1e-12))
            fus.remove()
            del s, z, gz, splats, leaves, outs, gouts
            model.zero_grad(set_to_none=True)
            scene.eval_view = None
            torch.cuda.empty_cache()
            print(f"step {step} scene {nm[:8]}: loss {lsum:.4f} |dL/dz| bb {acc['dz']['bb'][-1]:.3e} "
                  f"skip {acc['dz']['skip'][-1]:.3e}; peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        res = {"step": step, "scenes": names, "views": args.grad_views,
               "loss": float(np.mean(acc["loss"])),
               "dz": {k: float(np.mean(v)) for k, v in acc["dz"].items()},
               "param": {g: {k: float(np.mean(v)) for k, v in e.items()} for g, e in acc["param"].items()},
               "shared_via": {t: {g: math.sqrt(v / len(names)) for g, v in d.items()} for t, d in acc["shared_via"].items()}}
        outp.write_text(json.dumps(res, indent=1))
        finish(args)
    del trainer, model
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- work queue

def claim(args, key):
    """Queue mode: atomically claim a unit of work (mkdir), so mixed-size workers each take the next
    free one. A worker that dies leaves its claim: `rm -r <out>/claims` before resubmitting (finished
    units are skipped through their output files anyway)."""
    if not args.queue:
        return True
    d = args.out / "claims"
    d.mkdir(parents=True, exist_ok=True)
    try:
        (d / key).mkdir()
    except FileExistsError:
        return False
    import os
    import socket
    (d / key / "owner").write_text(f"{os.environ.get('SLURM_JOB_ID', '?')} {socket.gethostname()} {time.ctime()}\n")
    print(f"claimed {key}", flush=True)
    global CURRENT_CLAIM
    CURRENT_CLAIM = d / key
    return True


CURRENT_CLAIM = None


def finish(args):
    global CURRENT_CLAIM
    if args.queue and CURRENT_CLAIM is not None:
        (CURRENT_CLAIM / "done").write_text(time.ctime() + "\n")
    CURRENT_CLAIM = None


def cmd_worker(args):
    """One queue worker: the gradient units first if this GPU has the memory, then scenes. On CUDA OOM
    the unit's claim is released and the worker exits (0), so a bigger GPU takes it: workers on GPUs
    >= `--big_gib` keep polling until every claimed scene is done (at most `--wait_min` minutes idle),
    so released units are never orphaned."""
    import shutil
    args.queue = True
    gib = torch.cuda.get_device_properties(0).total_memory / 2**30
    print(f"worker on {torch.cuda.get_device_name(0)} ({gib:.0f} GiB)", flush=True)
    try:
        if gib >= args.grad_min_gib:
            cmd_grads(args)
        idle = 0
        while True:
            if cmd_forward(args):
                idle = 0
                continue
            claims = args.out / "claims"
            pending = [p for p in claims.glob("fwd_*") if not (p / "done").exists()] if claims.exists() else []
            if gib < args.big_gib or not pending or idle >= args.wait_min:
                break
            print(f"waiting: {len(pending)} scenes in progress elsewhere", flush=True)
            time.sleep(60)
            idle += 1
    except (torch.OutOfMemoryError, RuntimeError) as e:
        if not isinstance(e, torch.OutOfMemoryError) and "out of memory" not in str(e).lower():
            raise
        print(f"OOM on {gib:.0f} GiB: releasing {CURRENT_CLAIM} ({str(e).splitlines()[0][:120]})", flush=True)
        if CURRENT_CLAIM is not None:
            shutil.rmtree(CURRENT_CLAIM, ignore_errors=True)
        sys.exit(0)


# ----------------------------------------------------------------------------- aggregate

def cmd_aggregate(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colormaps
    vir = colormaps["viridis"]
    out = args.out
    (out / "plots").mkdir(parents=True, exist_ok=True)
    lines = [f"# skip vs backbone — {args.run_dir}", ""]

    rows = [json.loads(p.read_text()) for p in sorted((out / "fwd").glob("*.json"))]
    steps = sorted({r["step"] for r in rows})
    by = {}
    for r in rows:
        by.setdefault((r["group"], r["step"]), []).append(r)

    def m(group, step, fn):
        v = [fn(r) for r in by.get((group, step), [])]
        v = [x for x in v if x is not None]
        return float(np.mean(v)) if v else float("nan")

    metrics = {
        "PSNR ref": lambda r: r["modes"]["ref"]["psnr_mean"],
        "noise (ref - ref2)": lambda r: r["modes"]["ref"]["psnr_mean"] - r["modes"]["ref2"]["psnr_mean"],
        "drop bb_mean": lambda r: r["modes"]["ref"]["psnr_mean"] - r["modes"]["bb_mean"]["psnr_mean"],
        "drop bb_shuf": lambda r: r["modes"]["ref"]["psnr_mean"] - r["modes"]["bb_shuf"]["psnr_mean"],
        "drop sk_mean": lambda r: r["modes"]["ref"]["psnr_mean"] - r["modes"]["sk_mean"]["psnr_mean"],
        "drop sk_shuf": lambda r: r["modes"]["ref"]["psnr_mean"] - r["modes"]["sk_shuf"]["psnr_mean"],
        "bb share (fusion)": lambda r: r["contrib"]["scene"]["mean"],
        "eff rank out": lambda r: r["health"]["eff_rank"]["out"],
        "eff rank x0": lambda r: r["health"]["eff_rank"]["x0"],
        "CKA out-x0": lambda r: r["health"]["cka"]["out_x0"],
        "R2 spacing out": lambda r: r["probe"]["spacing"]["out"],
        "R2 spacing x0": lambda r: r["probe"]["spacing"]["x0"],
        "R2 spacing skip": lambda r: r["probe"]["spacing"]["skip"],
        "R2 pred scale out": lambda r: r["probe"]["pred_log_scale"]["out"],
        "R2 pred scale x0": lambda r: r["probe"]["pred_log_scale"]["x0"],
        "d log scale (bb_shuf)": lambda r: r["modes"]["bb_shuf"]["delta"]["log_scale"],
        "d opacity (bb_shuf)": lambda r: r["modes"]["bb_shuf"]["delta"]["opacity"],
        "d offset vox (bb_shuf)": lambda r: r["modes"]["bb_shuf"]["delta"]["offset_vox"],
        "d rgb (bb_shuf)": lambda r: r["modes"]["bb_shuf"]["delta"]["rgb"],
    }
    for grp in ("eval_seen", "eval_unseen"):
        n = len({r["scene"] for r in rows if r["group"] == grp})
        lines += [f"## forward — {grp} ({n} scenes)", "", "| metric | " + " | ".join(f"{s + 1}" for s in steps) + " |",
                  "|---|" + "---|" * len(steps)]
        for name, fn in metrics.items():
            lines.append(f"| {name} | " + " | ".join(f"{m(grp, s, fn):.3f}" for s in steps) + " |")
        lines.append("")
    for name, fn in metrics.items():
        fig, ax = plt.subplots(figsize=(5, 3.2))
        for c, grp in zip((0.25, 0.75), ("eval_seen", "eval_unseen")):
            ax.plot([s + 1 for s in steps], [m(grp, s, fn) for s in steps], "o-", color=vir(c), label=grp)
        ax.set_xscale("log")
        ax.set_xlabel("step")
        ax.set_title(name)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "plots" / (re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") + ".png"), dpi=120)
        plt.close(fig)

    # Scene identity from the saved features (ridge on one-hot, 80 / 20 within scenes).
    lines += ["## scene-ID probe (accuracy, chance = 1 / #scenes)", "", "| step | group | out | skip | x0 |", "|---|---|---|---|---|"]
    for s in steps:
        for grp in ("eval_seen", "eval_unseen"):
            scs = sorted({r["scene"][:8] for r in by.get((grp, s), [])})
            if len(scs) < 2:
                continue
            accs = {}
            for src in ("out", "skip", "x0"):
                xs, ys = [], []
                for ci, sc in enumerate(scs):
                    f = out / "feats" / f"{sc}_{s:06d}.npz"
                    if not f.exists():
                        continue
                    d = np.load(f)
                    keep = ~d["is_sky"]
                    xs.append(torch.from_numpy(d[src][keep].astype(np.float32)))
                    ys.append(torch.full((int(keep.sum()),), ci))
                x, y = torch.cat(xs), torch.cat(ys)
                oh = F.one_hot(y, len(scs)).float()
                gen = torch.Generator().manual_seed(0)
                perm = torch.randperm(len(x), generator=gen)
                tr, te = perm[: int(0.8 * len(x))], perm[int(0.8 * len(x)):]
                mu, sd = x[tr].mean(0), x[tr].std(0).clamp_min(1e-8)
                xx = torch.cat([(x - mu) / sd, torch.ones(len(x), 1)], 1).double()
                a = xx[tr].T @ xx[tr]
                w = torch.linalg.solve(a + 1e-3 * a.diagonal().mean() * torch.eye(len(a), dtype=a.dtype), xx[tr].T @ oh[tr].double())
                accs[src] = float(((xx[te] @ w).argmax(1) == y[te]).float().mean())
            lines.append(f"| {s + 1} | {grp} ({len(scs)}) | {accs['out']:.3f} | {accs['skip']:.3f} | {accs['x0']:.3f} |")
    lines.append("")

    wp = out / "weights.json"
    if wp.exists():
        w = json.loads(wp.read_text())
        lines += [f"## weights ({len(w['steps'])} checkpoints; optimizer state in ckpt: {w['has_optimizer'] or 'no'})", "",
                  "| step | per-col norm bb | per-col norm skip |", "|---|---|---|"]
        lines += [f"| {f['step'] + 1} | {f['per_col_bb']:.4f} | {f['per_col_skip']:.4f} |" for f in w["fusion"]]
        lines.append("")
        fig, ax = plt.subplots(figsize=(7, 4))
        gs = sorted(w["groups"])
        for c, g in zip(np.linspace(0, 1, len(gs)), gs):
            rc = w["groups"][g]["rel_change"]
            ax.plot([s + 1 for s, v in zip(w["steps"], rc) if v is not None], [v for v in rc if v is not None],
                    color=vir(c), label=g, lw=1)
        ax.set_yscale("log")
        ax.set_xlabel("step")
        ax.set_title("relative weight change per 5k steps")
        ax.legend(fontsize=6, ncol=2)
        fig.tight_layout()
        fig.savefig(out / "plots" / "weights_rel_change.png", dpi=120)
        plt.close(fig)

    grads = [json.loads(p.read_text()) for p in sorted((out / "grads").glob("*.json"))]
    if grads:
        lines += ["## gradients (train mode, training loss, eval_seen scenes)", "",
                  "| step | loss | dL/dz bb | dL/dz skip | " + " | ".join(f"g/w {g}" for g in sorted(grads[0]["param"])) + " |",
                  "|---|---|---|---|" + "---|" * len(grads[0]["param"])]
        for gr in grads:
            lines.append(f"| {gr['step'] + 1} | {gr['loss']:.4f} | {gr['dz']['bb']:.2e} | {gr['dz']['skip']:.2e} | "
                         + " | ".join(f"{gr['param'][g]['grad_over_w']:.2e}" for g in sorted(gr["param"])) + " |")
        lines += ["", "shared input layers: gradient norm arriving through the backbone vs the skip", "",
                  "| step | module | via bb | via skip |", "|---|---|---|---|"]
        for gr in grads:
            for g in sorted(gr["shared_via"]["bb"]):
                lines.append(f"| {gr['step'] + 1} | {g} | {gr['shared_via']['bb'][g]:.2e} | {gr['shared_via']['skip'][g]:.2e} |")
        lines.append("")
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["weights", "forward", "grads", "worker", "aggregate"])
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", nargs="*", default=None)
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--grad_scenes", type=int, default=4)
    ap.add_argument("--grad_views", type=int, default=16)
    ap.add_argument("--queue", action="store_true", help="claim units from <out>/claims instead of --shard")
    ap.add_argument("--grad_min_gib", type=float, default=40.0,
                    help="worker: smallest GPU that takes grad units (smoke: 30.2 GiB peak, 16 views, 1.25M points)")
    ap.add_argument("--big_gib", type=float, default=100.0, help="worker: GPUs this big wait for released units")
    ap.add_argument("--wait_min", type=int, default=45, help="worker: max idle minutes while waiting")
    args = ap.parse_args()
    if args.cmd in ("forward", "grads", "worker") and not args.steps:
        args.steps = DEFAULT_STEPS
    {"weights": cmd_weights, "forward": cmd_forward, "grads": cmd_grads, "worker": cmd_worker,
     "aggregate": cmd_aggregate}[args.cmd](args)


if __name__ == "__main__":
    main()
