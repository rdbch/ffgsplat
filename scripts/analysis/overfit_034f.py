#!/usr/bin/env python3
"""Where does 034f overfit, and what limits the unseen scenes? Analysis only, no model training.

    python scripts/analysis/overfit_034f.py run [--scenes 032dee9f ...] [--no_tto]   (one worker; start many)
    python scripts/analysis/overfit_034f.py aggregate            (pure python, runs anywhere)

Per eval scene (10 eval_seen + 13 eval_unseen), the trainer's eval forward on the scene's fixed
eval subset (+ live ConvNeXt features), rendered on the scene's eval views:

  ckpt/<s>        every checkpoint (trajectory)
  rollback/<g>    the BASE checkpoint with module group g put back to the EARLY checkpoint
  transplant/<g>  the EARLY checkpoint with module group g taken from the BASE checkpoint
  pre_img         BASE with the pretrained DINOv3 ConvNeXt (image_encoder.*) put back
  pre_uto         BASE with the pretrained Utonia encoder (backbone.encoder.*) put back
  -> PSNR / LPIPS per view, Gaussian stats; for ckpt/EARLY and ckpt/BASE also the error split
     by rendered alpha (< 0.5 = hole) and sky coverage.

  tto             Gaussians initialised from BASE's prediction, then optimised directly on the
                  scene's training views (eval views held out; means free, no densification,
                  training loss 0.8 L1 + 0.2 SSIM, random background) -> eval PSNR / LPIPS at
                  TTO_EVAL steps: the ceiling of this point set / representation.

Writes $OUT/<scene8>.json. Workers claim scenes ($OUT/claims/<scene8>, atomic mkdir); a worker that runs
out of GPU memory releases the scene for a bigger one (and exits after two). Reruns skip done scenes.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

REPO = Path("/projects/hpc/radub/ffgsplat")
RUN = REPO / "results/034f_cnxt_s12_lr0.1fz1000_uto_tiny_u1_upcg_bal384_dl3dv120_acc2x4_lr5.5e-4_60000"
OUT = Path(os.environ.get("OUT", "/projects/hpc/radub/experiments/overfit_034f"))
STEPS = ["004999", "009999", "014999", "019999", "024999", "029999", "034999", "039999"]
EARLY, BASE = "009999", "039999"
TTO_STEPS, TTO_EVAL = 3000, [0, 300, 1000, 3000]


# ----------------------------------------------------------------------------- GPU part

def run(args):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from fused_ssim import fused_ssim
    from gsplat.rendering import rasterization
    from omegaconf import OmegaConf
    from torch.utils.data import DataLoader
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

    sys.path.insert(0, str(REPO))
    from core.trainer import Point, bn_batch_stats
    from core.trainer_dl3dv import DL3DVTrainConfig, TrainerDL3DV, _collate_camera_batch

    OUT.mkdir(parents=True, exist_ok=True)
    ck = {s: torch.load(RUN / "ckpts" / f"step_{s}.pt", map_location="cpu", weights_only=False) for s in STEPS}
    cfg = OmegaConf.merge(OmegaConf.structured(DL3DVTrainConfig), ck[BASE]["config"],
                          OmegaConf.from_dotlist(["trainer.cuda_memory_fraction=1.0", "data.eval_num_workers=2"]))
    cfg.trainer.output_dir = "/tmp/unused"
    sd = {s: c["model"] for s, c in ck.items()}
    del ck
    trainer = TrainerDL3DV(cfg)
    names = sorted([(g, n) for g in ("eval_seen", "eval_unseen") for n in trainer.split[g]], key=lambda x: x[1])
    if args.scenes:
        names = [(g, n) for g, n in names if any(n.startswith(p) for p in args.scenes)]
    claims = OUT / "claims"
    claims.mkdir(parents=True, exist_ok=True)
    names = [(g, nm) for g, nm in names if not (OUT / f"{nm[:8]}.json").exists()]
    print(f"{len(names)} scenes not done yet", flush=True)
    if not names:
        return
    built = {nm: trainer._build_dl3dv_scene(nm) for _, nm in names}
    trainer.feature_channels = (next(iter(built.values()))[1] + int(cfg.input.sky) + int(cfg.input.scale_ref_feature))
    trainer.build_model()
    model, dev = trainer.model, trainer.device
    # Pretrained weights, as loaded by build_model before any checkpoint.
    init = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    pre_img = {k: v for k, v in init.items() if k.startswith("image_encoder.")}
    pre_uto = {k: v for k, v in init.items() if k.startswith("backbone.encoder.")}

    def group(k):
        if k.startswith("backbone.encoder."):
            return "utonia_encoder"
        if k.startswith("backbone."):
            return "utonia_decoder"
        if k.startswith("image_encoder."):
            return "convnext"
        return k.split(".")[0]
    groups = sorted({group(k) for k in sd[BASE]})
    sizes = {g: sum(v.numel() for k, v in sd[BASE].items() if group(k) == g) for g in groups}
    print("module groups (params):", sizes, flush=True)
    # How far each group moved: relative L2 change EARLY->BASE and pretrained->BASE.
    drift = {}
    for g in groups:
        ks = [k for k in sd[BASE] if group(k) == g and sd[BASE][k].is_floating_point()]
        nb = math.sqrt(sum(float(sd[BASE][k].float().pow(2).sum()) for k in ks)) or 1.0
        d_e = math.sqrt(sum(float((sd[BASE][k].float() - sd[EARLY][k].float()).pow(2).sum()) for k in ks))
        d_p = (math.sqrt(sum(float((sd[BASE][k].float() - init[k].float()).pow(2).sum()) for k in ks if k in init))
               if g in ("convnext", "utonia_encoder") else None)
        drift[g] = {"params": sizes[g], "rel_change_early_base": d_e / nb,
                    "rel_change_pretrained_base": None if d_p is None else d_p / nb}

    def mix(base, repl):
        out = dict(sd[base])
        out.update(repl)
        return out

    variants = [(f"ckpt/{s}", sd[s], int(s) + 1) for s in STEPS]
    for g in groups:
        variants.append((f"rollback/{g}", mix(BASE, {k: v for k, v in sd[EARLY].items() if group(k) == g}), int(BASE) + 1))
        variants.append((f"transplant/{g}", mix(EARLY, {k: v for k, v in sd[BASE].items() if group(k) == g}), int(EARLY) + 1))
    variants.append(("pre_img", mix(BASE, pre_img), int(BASE) + 1))
    variants.append(("pre_uto", mix(BASE, pre_uto), int(BASE) + 1))

    lpips = LearnedPerceptualImagePatchSimilarity(net_type="vgg", normalize=False).to(dev)
    near, far = cfg.trainer.near_plane, cfg.trainer.far_plane

    @torch.no_grad()
    def predict(scene, coord, feat_all):
        feat, ref = trainer._split_ref(feat_all)
        feat, log_scale_ref = trainer._split_scale_ref(feat)
        feat, normals = trainer._split_normals(feat)
        point = Point(coord=coord, feat=feat, grid_size=cfg.trainer.point_grid_size,
                      offset=torch.tensor([coord.shape[0]], device=dev))
        if log_scale_ref is not None:
            point["log_scale_ref"] = log_scale_ref
        trainer._utonia_input(point, coord, feat, normals, None, getattr(scene, "utonia_scale", 1.0))
        if ref is not None:
            img, _ = trainer._image_features(scene, ref)
            point["image_feat"] = torch.cat([point["image_feat"], img.to(point["image_feat"].dtype)], dim=1)
        with bn_batch_stats(model, cfg.trainer.eval_bn_batch_stats), trainer._autocast():
            s = model(point, pos_radius=scene.fixed_pos_radius)
        s = trainer._sky_sh0_only({k: v.float() for k, v in s.items()}, feat)
        return {"means": coord + s["offsets"] if "offsets" in s else coord, "quats": s["quats"],
                "scales": torch.exp(s["scales"]), "opacities": torch.sigmoid(s["opacities"]),
                "colors": torch.cat([s["sh0"], s["shN"]], dim=1)}

    def render(sp, c2w, K, w, h, sh_degree, colors=None):
        r, a, _ = rasterization(means=sp["means"], quats=sp["quats"], scales=sp["scales"], opacities=sp["opacities"],
                                colors=sp["colors"] if colors is None else colors,
                                viewmats=torch.linalg.inv(c2w.double().cpu()).float().to(dev)[None], Ks=K[None], width=w, height=h,
                                sh_degree=sh_degree if colors is None else None, near_plane=near, far_plane=far)
        return r[0], a[0, ..., 0]

    @torch.no_grad()
    def evaluate(sp, views, sh_degree, is_sky=None):
        psnr, lp, dec = [], [], {"hole": [0, 0.0], "sky": [0, 0.0], "scene": [0, 0.0], "all": [0, 0.0]}
        for v in views:
            h, w = v["gt"].shape[:2]
            rgb, alpha = render(sp, v["c2w"], v["K"], w, h, sh_degree)
            rgb = rgb.clamp(0, 1)
            se = (rgb - v["gt"]).pow(2).mean(-1)
            psnr.append(float(-10 * torch.log10(se.mean().clamp_min(1e-12))))
            lp.append(float(lpips(rgb.permute(2, 0, 1)[None], v["gt"].permute(2, 0, 1)[None])))
            if is_sky is not None:
                skyc = render(sp, v["c2w"], v["K"], w, h, None,
                              colors=is_sky.float()[:, None].expand(-1, 3).contiguous())[0][..., 0]
                hole = alpha < 0.5
                sky = (~hole) & (skyc > 0.5 * alpha)
                scene = ~hole & ~sky
                for k, m in (("hole", hole), ("sky", sky), ("scene", scene), ("all", torch.ones_like(hole))):
                    dec[k][0] += int(m.sum())
                    dec[k][1] += float(se[m].sum())
        out = {"psnr": float(np.mean(psnr)), "lpips": float(np.mean(lp)), "psnr_views": psnr}
        if is_sky is not None:
            tot_px, tot_se = dec["all"]
            out["error_split"] = {k: {"px_frac": c / tot_px, "se_frac": e / max(tot_se, 1e-12),
                                      "psnr": float(-10 * math.log10(max(e / max(c, 1), 1e-12))) if c else None}
                                  for k, (c, e) in dec.items() if k != "all"}
        return out

    def gstats(sp, is_sky):
        m = ~is_sky
        op, sc = sp["opacities"][m], sp["scales"][m].amax(1)
        sub = torch.randperm(len(sc), device=dev)[:1_000_000]
        return {"opacity_mean": float(op.mean()), "opacity_lt_0.05": float((op < 0.05).float().mean()),
                "scale_max_p50": float(sc[sub].quantile(0.5)), "scale_max_p95": float(sc[sub].quantile(0.95))}

    def do_scene(gname, name):
        t0 = time.time()
        scene = built[name][0]
        view = trainer._eval_view(scene)
        coord, feat_all = view.means.to(dev), view.feat.to(dev)
        f, _ = trainer._split_ref(feat_all)
        f, _ = trainer._split_scale_ref(f)
        f, _ = trainer._split_normals(f)
        is_sky = f[:, -1] > 0.5 if cfg.input.sky else torch.zeros(len(coord), dtype=torch.bool, device=dev)
        views = []
        for batch in scene.eval_loader:
            px = trainer._batch_pixels(batch, scene)
            for j in range(len(px)):
                views.append({"c2w": batch["camtoworld"][j].to(dev), "K": batch["K"][j].to(dev), "gt": px[j]})
        res = {"scene": name, "group": gname, "environment": scene.environment, "num_points": len(coord),
               "num_eval_views": len(views), "drift": drift, "variants": {}}
        for vname, state, step in variants:
            model.load_state_dict(state)
            model.eval()
            shd = min(step // cfg.trainer.sh_degree_interval, cfg.head.sh_degree)
            sp = predict(view, coord, feat_all)
            dec = vname in (f"ckpt/{EARLY}", f"ckpt/{BASE}")
            r = evaluate(sp, views, shd, is_sky if dec else None)
            r["gauss"] = gstats(sp, is_sky)
            res["variants"][vname] = r
            if vname == f"ckpt/{BASE}":
                base_sp = {k: v.detach().clone() for k, v in sp.items()}
            del sp
            torch.cuda.empty_cache()
        print(f"[{gname} {name[:8]}] " + " ".join(f"{k}:{v['psnr']:.2f}" for k, v in res["variants"].items())
              + f" ({time.time() - t0:.0f} s)", flush=True)

        if not args.no_tto:
            t1 = time.time()
            shd = cfg.head.sh_degree
            means = base_sp["means"].clone().requires_grad_(True)
            log_s = base_sp["scales"].clamp_min(1e-8).log().clone().requires_grad_(True)
            quats = base_sp["quats"].clone().requires_grad_(True)
            op_l = torch.logit(base_sp["opacities"].clamp(1e-4, 1 - 1e-4)).clone().requires_grad_(True)
            sh0 = base_sp["colors"][:, :1].clone().requires_grad_(True)
            shn = base_sp["colors"][:, 1:].clone().requires_grad_(True)
            r95 = float(scene.fixed_pos_radius or 1.0)
            opt = torch.optim.Adam([{"params": [means], "lr": 1.6e-4 * r95}, {"params": [log_s], "lr": 5e-3},
                                    {"params": [quats], "lr": 1e-3}, {"params": [op_l], "lr": 5e-2},
                                    {"params": [sh0], "lr": 2.5e-3}, {"params": [shn], "lr": 2.5e-3 / 20}], eps=1e-15)
            loader = DataLoader(scene.train_dataset, batch_size=1, shuffle=True, num_workers=2,
                                collate_fn=_collate_camera_batch, persistent_workers=True)
            cur = lambda: {"means": means, "quats": quats, "scales": log_s.exp(), "opacities": torch.sigmoid(op_l),
                           "colors": torch.cat([sh0, shn], 1)}
            tto, it, step = {}, iter(loader), 0
            while True:
                if step in TTO_EVAL:
                    with torch.no_grad():
                        e = evaluate({k: v.detach() for k, v in cur().items()}, views, shd)
                    tto[str(step)] = {"psnr": e["psnr"], "lpips": e["lpips"]}
                if step >= TTO_STEPS:
                    break
                try:
                    batch = next(it)
                except StopIteration:
                    it = iter(loader)
                    batch = next(it)
                gt = trainer._batch_pixels(batch, scene)[0]
                h, w = gt.shape[:2]
                rgb, alpha = render(cur(), batch["camtoworld"][0].to(dev), batch["K"][0].to(dev), w, h, shd)
                rgb = rgb + torch.rand(1, 3, device=dev) * (1 - alpha[..., None])
                loss = 0.8 * F.l1_loss(rgb, gt) + 0.2 * (1 - fused_ssim(rgb.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None],
                                                                       padding="valid"))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                step += 1
            res["tto"] = tto
            del loader, it, opt, means, log_s, quats, op_l, sh0, shn
            print(f"[{gname} {name[:8]}] tto " + " ".join(f"{k}:{v['psnr']:.2f}" for k, v in tto.items())
                  + f" ({time.time() - t1:.0f} s)", flush=True)
        del base_sp, views, coord, feat_all
        scene.eval_view = None
        torch.cuda.empty_cache()
        tmp = OUT / f"{name[:8]}.json.tmp"
        tmp.write_text(json.dumps(res))
        tmp.rename(OUT / f"{name[:8]}.json")

    def next_scene(skip):
        for g, nm in names:
            if nm in skip or (OUT / f"{nm[:8]}.json").exists():
                continue
            try:
                (claims / nm[:8]).mkdir()
            except FileExistsError:
                continue
            return g, nm
        return None

    skip = set()
    while True:
        nxt = next_scene(skip)
        if nxt is None:
            # released scenes may come back: wait while other workers still hold claims
            pending = [nm for _, nm in names if nm not in skip and not (OUT / f"{nm[:8]}.json").exists()]
            if not pending:
                break
            time.sleep(30)
            continue
        gname, name = nxt
        try:
            do_scene(gname, name)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if not isinstance(e, torch.cuda.OutOfMemoryError) and not any(
                    t in str(e) for t in ("out of memory", "CUSOLVER", "CUBLAS", "cuDNN", "CUDA error")):
                (claims / name[:8]).rmdir()
                raise
            print(f"[{name[:8]}] out of memory on this GPU: released for a bigger one", flush=True)
            skip.add(name)
            (claims / name[:8]).rmdir()
            scene = built[name][0]
            scene.eval_view = None
            torch.cuda.empty_cache()
            if len(skip) >= 2:
                print("two OOMs: this GPU is too small, exiting", flush=True)
                return



# ----------------------------------------------------------------------------- aggregate (pure python)

def aggregate(args):
    rs = [json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))]
    if not rs:
        print("no results")
        return
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    G = {g: [r for r in rs if r["group"] == g] for g in ("eval_seen", "eval_unseen")}
    L = [f"# 034f overfitting analysis\n", f"{len(G['eval_seen'])} seen / {len(G['eval_unseen'])} unseen scenes; "
         f"EARLY = {EARLY}, BASE = {BASE}.\n"]
    vnames = list(rs[0]["variants"])

    def row(v, key="psnr"):
        return [mean([r["variants"][v][key] for r in G[g] if v in r["variants"]]) for g in G]

    L.append("\n## Variants (mean over scenes)\n\n| variant | seen PSNR | unseen PSNR | seen LPIPS | unseen LPIPS | "
             "Δ seen vs BASE | Δ unseen vs BASE |\n|---|---|---|---|---|---|---|")
    bs, bu = row(f"ckpt/{BASE}")
    for v in vnames:
        s, u = row(v)
        sl, ul = row(v, "lpips")
        L.append(f"| {v} | {s:.2f} | {u:.2f} | {sl:.3f} | {ul:.3f} | {s - bs:+.2f} | {u - bu:+.2f} |")

    d = rs[0]["drift"]
    L.append("\n## Module drift\n\n| group | params | ‖Δ‖/‖w‖ EARLY→BASE | ‖Δ‖/‖w‖ pretrained→BASE |\n|---|---|---|---|")
    for g, x in d.items():
        p = x["rel_change_pretrained_base"]
        L.append(f"| {g} | {x['params']:,} | {x['rel_change_early_base']:.3f} | {'' if p is None else f'{p:.3f}'} |")

    L.append("\n## Error split at BASE (share of squared error / share of pixels / PSNR inside)\n\n"
             "| group | hole SE% | hole px% | sky SE% | sky px% | scene SE% | scene PSNR |\n|---|---|---|---|---|---|---|")
    for g, R in G.items():
        es = [r["variants"][f"ckpt/{BASE}"].get("error_split") for r in R]
        es = [e for e in es if e]
        if not es:
            continue
        f = lambda k, m: mean([e[k][m] for e in es if e[k][m] is not None])
        L.append(f"| {g} | {100 * f('hole', 'se_frac'):.1f} | {100 * f('hole', 'px_frac'):.1f} | "
                 f"{100 * f('sky', 'se_frac'):.1f} | {100 * f('sky', 'px_frac'):.1f} | {100 * f('scene', 'se_frac'):.1f} | "
                 f"{f('scene', 'psnr'):.2f} |")

    tt = [r for r in rs if "tto" in r]
    if tt:
        ks = list(tt[0]["tto"])
        L.append("\n## Test-time optimisation from BASE (eval PSNR / LPIPS)\n\n| group | "
                 + " | ".join(f"{k} steps" for k in ks) + " |\n|---|" + "---|" * len(ks))
        for g in G:
            R = [r for r in tt if r["group"] == g]
            if R:
                L.append(f"| {g} | " + " | ".join(f"{mean([r['tto'][k]['psnr'] for r in R]):.2f} / "
                                                  f"{mean([r['tto'][k]['lpips'] for r in R]):.3f}" for k in ks) + " |")

    L.append("\n## Per scene (PSNR)\n\n| scene | group | env | EARLY | BASE | best rollback (Δ) | TTO 3000 |\n|---|---|---|---|---|---|---|")
    for r in sorted(rs, key=lambda r: (r["group"], r["scene"])):
        V = r["variants"]
        e, b = V[f"ckpt/{EARLY}"]["psnr"], V[f"ckpt/{BASE}"]["psnr"]
        rb = max((k for k in V if k.startswith("rollback/")), key=lambda k: V[k]["psnr"])
        t = r.get("tto", {}).get(str(TTO_STEPS), {}).get("psnr")
        L.append(f"| {r['scene'][:8]} | {r['group'][5:]} | {r['environment']} | {e:.2f} | {b:.2f} | "
                 f"{rb[9:]} ({V[rb]['psnr'] - b:+.2f}) | {'' if t is None else f'{t:.2f}'} |")
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "aggregate"])
    ap.add_argument("--scenes", nargs="*")
    ap.add_argument("--no_tto", action="store_true")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else aggregate(a)
