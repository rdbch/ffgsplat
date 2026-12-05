#!/usr/bin/env python3
"""Does the predicted view dependence (SH degree >= 1) help on the eval views, and does it point the right way?
Analysis only, no training.

    python scripts/analysis/sh_views.py run --run_dir results/<run> --step 019999 --out <dir> [--scenes 032dee9f ...]
        (one worker per GPU; workers claim scenes with an atomic mkdir in <out>/claims; reruns skip done scenes)
    python scripts/analysis/sh_views.py aggregate --out <dir>        (pure python + numpy, runs anywhere)

Per eval scene (10 eval_seen + 13 eval_unseen) the Gaussians come from the trainer's own `eval_scene` (same points,
same image features, same flags as the training log's eval); only its per-view `eval_step` is replaced. Per eval view:

1. Degree ablation: render with SH truncated to degree 0, 1, 2, 3 (degree 0 = the colour averaged over all
   directions). PSNR / SSIM / LPIPS of the full image (as the training eval; degree 3 reproduces it) and PSNR on the
   covered pixels (rendered alpha >= 0.5; the 040 runs have no sky, so sky / holes are excluded there).
2. Direction test, on the covered pixels: D = render(deg 3) - render(deg 0) (what shN adds), R = GT - render(deg 0)
   (what is left to explain). Stored as sums so they pool over views / scenes:
     k*  = <D,R>/<D,D>   best gain on shN's contribution (1 = right size, > 1 too small, ~0 noise, < 0 wrong way)
     cos = <D,R>/(|D||R|)
     rms = |D|/|R|       size of shN's contribution relative to the residual
     red = (|R|^2 - |R-D|^2)/|R|^2   fraction of the residual's squared error removed by shN
   also on the 10 % of covered pixels where |D| is largest (where shN acts most).
3. Exposure control: a per-image, per-channel affine fit (gain, bias) of each render to the GT on the covered pixels
   (uses the GT: an oracle). PSNR after the fit per degree, and the direction test with the fit of render(deg 0)
   applied to both renders. If shN's gain disappears after the fit, shN mostly absorbs exposure / white balance.
4. Direction-averaged baseline 'avg': every Gaussian at its SH colour averaged over the training cameras whose
   frustum contains it. Over the narrow cone of directions the cameras cover, band 1 is nearly a constant colour
   offset, so d0 -> avg is shN acting as a per-Gaussian offset and avg -> d3 is the colour that varies with direction;
   the direction test is repeated against avg (dir_avg*), plus d0 -> avg (dir_offset).
5. Distance of the eval camera to the nearest training camera, as the angle atan(d / median rendered depth).
Per scene also: opacity-weighted SH band energies and the degree-1 colour amplitude C1 * |band-1 coefficients|.
Writes <out>/<scene8>.json and <out>/img/<scene8>_v<k>.jpg (top: GT | d0 | avg | d3; bottom: |avg - d0| | |d3 - avg| |
|GT - avg|, viridis 0..0.15, half resolution).
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

REPO = Path("/projects/hpc/radub/ffgsplat")
C1 = 0.4886025119029199          # l = 1 SH basis constant
NUM_PICKS = 3
ERR_MAX = 0.15


# ----------------------------------------------------------------------------- GPU part

def run(args):
    import numpy as np
    import torch
    from gsplat.cuda._wrapper import spherical_harmonics
    from gsplat.rendering import rasterization
    from matplotlib import colormaps
    from omegaconf import OmegaConf
    from torchvision.io import write_jpeg

    sys.path.insert(0, str(REPO))
    from core.trainer_dl3dv import DL3DVTrainConfig, TrainerDL3DV

    out = Path(args.out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    claims = out / "claims"
    claims.mkdir(exist_ok=True)
    run_dir = Path(args.run_dir) if Path(args.run_dir).is_absolute() else REPO / args.run_dir
    ck = torch.load(run_dir / "ckpts" / f"step_{args.step}.pt", map_location="cpu", weights_only=False)
    cfg = OmegaConf.merge(OmegaConf.structured(DL3DVTrainConfig), ck["config"],
                          OmegaConf.from_dotlist(["trainer.cuda_memory_fraction=1.0", "data.eval_num_workers=2"]))
    cfg.trainer.output_dir = "/tmp/unused"
    trainer = TrainerDL3DV(cfg)
    names = [(g, n) for g in args.groups for n in trainer.split[g]]
    if args.scenes:
        names = [(g, n) for g, n in names if any(n.startswith(p) for p in args.scenes)]
    names = [(g, n) for g, n in names if not (out / f"{n[:8]}.json").exists()]
    print(f"run {cfg.wandb.name}; step {ck['step']}; {len(names)} scenes not done", flush=True)
    if not names:
        return
    built = {}
    first = trainer._build_dl3dv_scene(names[0][1])
    built[names[0][1]] = first
    trainer.feature_channels = first[1] + int(cfg.input.sky) + int(cfg.input.scale_ref_feature)
    trainer.build_model()
    trainer.model.load_state_dict(ck["model"])
    trainer.model.eval()
    trainer.step = int(ck["step"])
    # The eval metrics exactly as `Trainer.train` builds them (LPIPS fed [0, 1] images, as in the training eval).
    from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    trainer.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(trainer.device)
    trainer.psnr = PeakSignalNoiseRatio(data_range=1.0).to(trainer.device)
    trainer.lpips = LearnedPerceptualImagePatchSimilarity(net_type="vgg", normalize=False).to(trainer.device)
    max_deg = min(trainer.step // cfg.trainer.sh_degree_interval, cfg.head.sh_degree)
    dev, near, far = trainer.device, cfg.trainer.near_plane, cfg.trainer.far_plane
    lut = torch.tensor(colormaps["viridis"](np.linspace(0, 1, 256))[:, :3], dtype=torch.float32, device=dev)
    del ck
    print(f"model loaded; evaluated SH degree {max_deg}", flush=True)

    def viridis(x):  # [H, W] in [0, 1] -> [H, W, 3]
        return lut[(x.clamp(0, 1) * 255).round().long()]

    def render(sp, c2w, K, w, h, deg, depth=False, colors=None):
        """deg = SH degree used; colors [N, 3] (with deg None) = fixed per-Gaussian colours, used as given."""
        r, a, _ = rasterization(means=sp["means"], quats=sp["quats"], scales=sp["scales"], opacities=sp["opacities"],
                                colors=sp["colors"] if colors is None else colors, viewmats=torch.linalg.inv(c2w)[None],
                                Ks=K[None], width=w, height=h, sh_degree=deg if colors is None else None,
                                near_plane=near, far_plane=far,
                                render_mode="RGB+ED" if depth else "RGB")
        r = r[0]
        return (r[..., :3], r[..., 3], a[0, ..., 0]) if depth else (r, None, a[0, ..., 0])

    def affine(x, y):
        """Per-channel least-squares y ~ a x + b on rows of x, y [M, 3]; returns a function applying it."""
        xm, ym = x.mean(0), y.mean(0)
        a = ((x - xm) * (y - ym)).sum(0) / (x - xm).pow(2).sum(0).clamp_min(1e-12)
        b = ym - a * xm
        return lambda z: z * a + b

    def dsums(D, R):
        return {"dd": float((D * D).sum()), "dr": float((D * R).sum()), "rr": float((R * R).sum()), "n": int(D.numel())}

    @torch.no_grad()
    def train_dir_colours(sp, cams):
        """Per Gaussian: its SH colour (degree max_deg, gsplat's activation: + 0.5, clamp at 0) at the directions to the
        training cameras whose frustum contains its mean -> mean [N, 3], std [N, 3], count [N]. Gaussians in no
        frustum get their degree-0 colour (std 0)."""
        means, coeffs = sp["means"], sp["colors"]
        n = len(means)
        s1 = torch.zeros(n, 3, device=dev)
        s2 = torch.zeros(n, 3, device=dev)
        cnt = torch.zeros(n, device=dev)
        for c2w, K, (h, w) in cams:
            w2c = torch.linalg.inv(c2w)
            pc = means @ w2c[:3, :3].T + w2c[:3, 3]
            z = pc[:, 2]
            uv = pc[:, :2] @ K[:2, :2].T / z.clamp_min(1e-6)[:, None] + K[:2, 2]
            vis = (z > near) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
            if not vis.any():
                continue
            col = (spherical_harmonics(max_deg, means[vis] - c2w[:3, 3], coeffs[vis]) + 0.5).clamp_min(0.0)
            s1[vis] += col
            s2[vis] += col * col
            cnt[vis] += 1
        c0 = (coeffs[:, 0] * 0.28209479177387814 + 0.5).clamp_min(0.0)
        has = cnt > 0
        mean = torch.where(has[:, None], s1 / cnt.clamp_min(1)[:, None], c0)
        std = torch.where(has[:, None], (s2 / cnt.clamp_min(1)[:, None] - mean * mean).clamp_min(0).sqrt(), torch.zeros_like(c0))
        return mean, std, cnt, c0

    state = {}

    def analyse_step(batch, splats, scene):
        """Replaces `Trainer.eval_step`: per-view analysis with the scene's eval Gaussians."""
        c2ws = batch["camtoworld"].to(dev)
        Ks = batch["K"].to(dev)
        pixels = trainer._batch_pixels(batch, scene)
        if "avg" not in state:
            state["avg"] = train_dir_colours(splats, state["train_cams"])
        for i in range(len(pixels)):
            gt = pixels[i]
            h, w = gt.shape[:2]
            rec = {"image_id": int(batch["image_id"][i])}
            renders = {}
            for d in range(max_deg + 1):
                rgb, depth, alpha = render(splats, c2ws[i], Ks[i], w, h, d, depth=(d == 0))
                renders[d] = rgb.clamp(0, 1)
                if d == 0:
                    alpha0, depth0 = alpha, depth
            renders["avg"] = render(splats, c2ws[i], Ks[i], w, h, None, colors=state["avg"][0])[0].clamp(0, 1)
            m = alpha0 >= 0.5
            rec["covered"] = float(m.float().mean())
            g_m = gt[m]
            per_deg = {}
            for d, rgb in renders.items():
                x, y = rgb.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]
                r_m = rgb[m]
                e = {"psnr": float(trainer.psnr(x, y)), "ssim": float(trainer.ssim(x, y)),
                     "lpips": float(trainer.lpips(x, y))}
                if m.any():
                    e["psnr_cov"] = float(-10 * torch.log10((r_m - g_m).pow(2).mean().clamp_min(1e-12)))
                    fit = affine(r_m, g_m)
                    e["psnr_cov_expo"] = float(-10 * torch.log10((fit(r_m) - g_m).pow(2).mean().clamp_min(1e-12)))
                per_deg[str(d)] = e
            rec["deg"] = per_deg
            if m.any() and max_deg > 0:
                r0, r3 = renders[0][m], renders[max_deg][m]
                D, R = r3 - r0, g_m - r0
                rec["dir"] = dsums(D, R)
                mag = D.abs().mean(-1)
                top = mag >= torch.quantile(mag[torch.randperm(len(mag), device=dev)[:1_000_000]], 0.9)
                rec["dir_top10"] = dsums(D[top], R[top])
                fit0 = affine(r0, g_m)
                rec["dir_expo"] = dsums(fit0(r3) - fit0(r0), g_m - fit0(r0))
                rec["delta_rms"] = float(D.pow(2).mean().sqrt())
                # against each Gaussian's colour averaged over its training directions: only what varies with direction
                ra = renders["avg"][m]
                Da, Ra = r3 - ra, g_m - ra
                rec["dir_avg"] = dsums(Da, Ra)
                maga = Da.abs().mean(-1)
                topa = maga >= torch.quantile(maga[torch.randperm(len(maga), device=dev)[:1_000_000]], 0.9)
                rec["dir_avg_top10"] = dsums(Da[topa], Ra[topa])
                fita = affine(ra, g_m)
                rec["dir_avg_expo"] = dsums(fita(r3) - fita(ra), g_m - fita(ra))
                # deg 0 -> avg: what shN does as a per-Gaussian constant offset over the observed directions
                rec["dir_offset"] = dsums(ra - r0, R)
            # nearest training camera, as an angle seen from the rendered surface
            c = c2ws[i, :3, 3]
            dmin = float((state["train_centres"] - c).norm(dim=1).min())
            zmed = float(depth0[m].median()) if m.any() else float("nan")
            rec["nearest_train_dist"] = dmin
            rec["median_depth"] = zmed
            rec["nearest_train_angle_deg"] = math.degrees(math.atan2(dmin, zmed)) if zmed == zmed else None
            state["views"].append(rec)
            k = len(state["views"]) - 1
            if k in state["picks"]:
                Om = (renders["avg"] - renders[0]).abs().mean(-1)
                Dm = (renders[max_deg] - renders["avg"]).abs().mean(-1)
                Rm = (gt - renders["avg"]).abs().mean(-1)
                strip = torch.cat([torch.cat([gt, renders[0], renders["avg"], renders[max_deg]], 1),
                                   torch.cat([viridis(Om / ERR_MAX), viridis(Dm / ERR_MAX), viridis(Rm / ERR_MAX),
                                              torch.zeros_like(gt)], 1)], 0)
                strip = torch.nn.functional.interpolate(strip.permute(2, 0, 1)[None], scale_factor=0.5, mode="area")[0]
                write_jpeg((strip * 255).round().byte().cpu(), str(out / "img" / f"{scene.name[:8]}_v{state['picks'].index(k)}.jpg"),
                           quality=88)
        state["splats"] = splats
        return {"psnr": [], "ssim": [], "lpips": [], "images": []}

    trainer.eval_step = analyse_step

    def gauss_stats(sp, avg):
        op = sp["opacities"]
        col = sp["colors"]
        w = op / op.sum()
        res = {"num": len(op), "opacity_mean": float(op.mean()), "opacity_lt_0.05": float((op < 0.05).float().mean()),
               "band_energy": {"0": float((w[:, None] * col[:, 0].pow(2)).sum())}}
        lo = 1
        for l in range(1, max_deg + 1):
            hi = (l + 1) ** 2
            res["band_energy"][str(l)] = float((w[:, None, None] * col[:, lo:hi].pow(2)).sum())
            lo = hi
        if max_deg >= 1:
            amp = C1 * col[:, 1:4].norm(dim=1).amax(-1)           # max colour change from band 1, per Gaussian
            sub = torch.randperm(len(amp), device=amp.device)[:1_000_000]
            vis = op[sub] >= 0.05
            res["deg1_amp"] = {"p50": float(amp[sub].quantile(0.5)), "p90": float(amp[sub].quantile(0.9)),
                               "p50_opaque": float(amp[sub][vis].quantile(0.5)) if vis.any() else None,
                               "p90_opaque": float(amp[sub][vis].quantile(0.9)) if vis.any() else None,
                               "frac_gt_0.05_opaque": float((amp[sub][vis] > 0.05).float().mean()) if vis.any() else None}
        mean, std, cnt, c0 = avg
        sub = torch.randperm(len(op), device=op.device)[:1_000_000]
        vis = (op[sub] >= 0.05) & (cnt[sub] > 0)
        spread = std[sub].mean(-1)[vis]                 # colour std over the Gaussian's training directions
        offset = (mean - c0)[sub].abs().mean(-1)[vis]   # |direction-averaged colour - degree-0 colour|
        res["train_dirs"] = {"frustum_count_p50": float(cnt[sub][vis].median()) if vis.any() else None,
                             "in_no_frustum": float((cnt == 0).float().mean())}
        if vis.any():
            wv = op[sub][vis] / op[sub][vis].sum()
            res["train_dirs"].update({
                "spread_p50": float(spread.quantile(0.5)), "spread_p90": float(spread.quantile(0.9)),
                "spread_opw": float((wv * spread).sum()),
                "offset_p50": float(offset.quantile(0.5)), "offset_p90": float(offset.quantile(0.9)),
                "offset_opw": float((wv * offset).sum())})
        return res

    def do_scene(group, name):
        t0 = time.time()
        if name not in built:
            built[name] = trainer._build_dl3dv_scene(name)
        scene = built[name][0]
        view = trainer._eval_view(scene)
        tr = scene.train_dataset
        state.clear()
        state["train_centres"] = torch.from_numpy(tr.parser.camtoworlds[tr.indices][:, :3, 3]).float().to(dev)
        hw = tuple(int(x) for x in tr.parser.image_hw)
        state["train_cams"] = [(torch.from_numpy(tr.parser.camtoworlds[i]).float().to(dev),
                                torch.from_numpy(tr.parser.Ks_dict[tr.parser.camera_ids[i]].copy()).float().to(dev), hw)
                               for i in tr.indices]
        n_eval = len(scene.eval_dataset)
        state["picks"] = sorted(set(np.linspace(0, n_eval - 1, NUM_PICKS).round().astype(int).tolist()))
        state["views"] = []
        trainer.eval_scene(view)
        res = {"scene": name, "group": group, "environment": scene.environment, "step": trainer.step,
               "max_deg": max_deg, "num_eval_views": len(state["views"]), "gauss": gauss_stats(state["splats"], state["avg"]),
               "views": state["views"]}
        state.clear()
        scene.eval_view = None
        torch.cuda.empty_cache()
        tmp = out / f"{name[:8]}.json.tmp"
        tmp.write_text(json.dumps(res))
        tmp.rename(out / f"{name[:8]}.json")
        p = [v["deg"] for v in res["views"]]
        msg = " ".join(f"{d}:{np.mean([x[str(d)]['psnr'] for x in p]):.3f}" for d in [*range(max_deg + 1), "avg"])
        print(f"[{group} {name[:8]}] {msg} ({len(p)} views, {time.time() - t0:.0f} s)", flush=True)

    for group, name in names:
        if (out / f"{name[:8]}.json").exists():
            continue
        try:
            (claims / name[:8]).mkdir()
        except FileExistsError:
            continue
        try:
            do_scene(group, name)
        except BaseException:
            (claims / name[:8]).rmdir()
            raise


# ----------------------------------------------------------------------------- aggregate (numpy only)

def aggregate(args):
    """Report from the per-scene JSONs; standard library only (runs on the login node)."""
    import statistics as st
    out = Path(args.out)
    rs = sorted((json.loads(p.read_text()) for p in out.glob("*.json") if p.name != "summary.json"),
                key=lambda r: (r["group"], r["scene"]))
    if not rs:
        print("no results")
        return
    md = rs[0]["max_deg"]
    degs = [str(d) for d in range(md + 1)]
    variants = degs + ["avg"]
    nan = float("nan")

    def mean(xs):
        xs = [x for x in xs if x is not None and x == x]
        return st.mean(xs) if xs else nan

    def ratios(s):
        dd, dr, rr = s["dd"], s["dr"], s["rr"]
        return {"k": dr / dd if dd > 0 else nan, "cos": dr / math.sqrt(dd * rr) if dd > 0 and rr > 0 else nan,
                "rms": math.sqrt(dd / rr) if rr > 0 else nan, "red": (2 * dr - dd) / rr if rr > 0 else nan}

    def pool(views, key):
        s = {"dd": 0.0, "dr": 0.0, "rr": 0.0}
        for v in views:
            if key in v:
                for k in s:
                    s[k] += v[key][k]
        return s

    dkeys = [("dir", "d3 − d0 vs GT − d0 (all of shN)"), ("dir_top10", "same, top 10 % pixels by ‖D‖"),
             ("dir_expo", "same, after exposure fit"), ("dir_offset", "avg − d0 vs GT − d0 (shN as offset)"),
             ("dir_avg", "d3 − avg vs GT − avg (direction-varying part)"),
             ("dir_avg_top10", "same, top 10 % pixels by ‖D‖"), ("dir_avg_expo", "same, after exposure fit")]
    metrics = ("psnr", "ssim", "lpips", "psnr_cov", "psnr_cov_expo")
    per_scene = []
    for r in rs:
        vs = r["views"]
        row = {"scene": r["scene"][:8], "group": r["group"], "env": r["environment"], "views": len(vs)}
        for d in variants:
            for m in metrics:
                row[f"{m}_{d}"] = mean([v["deg"][d].get(m) for v in vs])
        for key, _ in dkeys:
            row[key] = ratios(pool(vs, key))
        row["view_gain"] = [v["deg"][degs[-1]]["psnr"] - v["deg"]["avg"]["psnr"] for v in vs]
        row["view_angle"] = [v["nearest_train_angle_deg"] for v in vs]
        row["gauss"] = r["gauss"]
        per_scene.append(row)

    L = [f"# SH view dependence, {out.name}\n",
         f"Step {rs[0]['step']}, SH degree {md}. Means over scenes of the per-view means. Rows: SH truncated to degree "
         "d; 'avg' = every Gaussian at its colour averaged over the training cameras whose frustum contains it (no view "
         "dependence, but shN's constant part over the observed directions kept). 'cov' = pixels with rendered alpha ≥ "
         "0.5; 'expo' = after a per-image per-channel gain + bias fit to the GT (oracle exposure / white-balance "
         "correction).\n"]
    summary = {}
    for g in ("eval_seen", "eval_unseen"):
        rows = [r for r in per_scene if r["group"] == g]
        if not rows:
            continue
        S = {}
        L.append(f"\n## {g} ({len(rows)} scenes)\n")
        L.append("| render | PSNR | Δ vs d0 | SSIM | LPIPS | PSNR cov expo | Δ vs d0 |\n|---|---|---|---|---|---|---|")
        for d in variants:
            v = {m: mean([r[f"{m}_{d}"] for r in rows]) for m in metrics}
            b = {m: mean([r[f"{m}_0"] for r in rows]) for m in metrics}
            S[d] = v
            L.append(f"| {d} | {v['psnr']:.3f} | {v['psnr'] - b['psnr']:+.3f} | {v['ssim']:.4f} | {v['lpips']:.4f} | "
                     f"{v['psnr_cov_expo']:.3f} | {v['psnr_cov_expo'] - b['psnr_cov_expo']:+.3f} |")
        L.append(f"\nSplit of shN's gain (PSNR): offset part avg − d0 = {S['avg']['psnr'] - S['0']['psnr']:+.3f}, "
                 f"direction-varying part d{md} − avg = {S[degs[-1]]['psnr'] - S['avg']['psnr']:+.3f}.\n")
        L.append("Direction test (covered pixels; scene-pooled, then mean over scenes). k* = best gain on the "
                 "contribution (1 = right size, > 1 too small, ~0 noise, < 0 wrong way); SE removed = share of the "
                 "residual's squared error it removes.\n")
        L.append("| test | k* | cos(D, R) | ‖D‖ / ‖R‖ | SE removed |\n|---|---|---|---|---|")
        for key, lab in dkeys:
            v = {m: mean([r[key][m] for r in rows]) for m in ("k", "cos", "rms", "red")}
            S[key] = v
            L.append(f"| {lab} | {v['k']:.3f} | {v['cos']:.3f} | {v['rms']:.3f} | {100 * v['red']:+.2f} % |")
        pairs = [(a, gn) for r in rows for a, gn in zip(r["view_angle"], r["view_gain"]) if a is not None and a == a]
        if len(pairs) > 3:
            pairs.sort()
            n = len(pairs)
            L.append(f"\nPer-view gain of the direction-varying part (PSNR d{md} − avg) by angle to the nearest "
                     "training camera (terciles):\n")
            L.append("| angle | views | mean gain | views with gain > 0 |\n|---|---|---|---|")
            for t in range(3):
                part = pairs[t * n // 3:(t + 1) * n // 3]
                L.append(f"| {part[0][0]:.2f}–{part[-1][0]:.2f}° | {len(part)} | {mean([x[1] for x in part]):+.3f} | "
                         f"{100 * sum(x[1] > 0 for x in part) / len(part):.0f} % |")
            try:
                S["angle_corr"] = st.correlation([x[0] for x in pairs], [x[1] for x in pairs])
                L.append(f"\nCorrelation(angle, gain) over {n} views: {S['angle_corr']:+.3f}")
            except st.StatisticsError:
                pass
        summary[g] = S
    L.append("\n## Per scene\n")
    L.append("| scene | group | env | PSNR d0 | Δ avg − d0 | Δ d3 − avg | Δ d3 − d0, expo | k* all | cos all | "
             "k* varying | cos varying | SE removed varying | spread p50 / p90 | offset p50 / p90 | deg-1 amp p50 | "
             "band energy 1/2/3 ÷ 0 |\n|" + "---|" * 16)
    for r in per_scene:
        ga = r["gauss"]
        be, td, amp = ga["band_energy"], ga.get("train_dirs", {}), ga.get("deg1_amp", {})
        L.append(f"| {r['scene']} | {r['group'].replace('eval_', '')} | {r['env']} | {r['psnr_0']:.2f} | "
                 f"{r['psnr_avg'] - r['psnr_0']:+.3f} | {r[f'psnr_{degs[-1]}'] - r['psnr_avg']:+.3f} | "
                 f"{r[f'psnr_cov_expo_{degs[-1]}'] - r['psnr_cov_expo_0']:+.3f} | "
                 f"{r['dir']['k']:.2f} | {r['dir']['cos']:.3f} | {r['dir_avg']['k']:.2f} | {r['dir_avg']['cos']:.3f} | "
                 f"{100 * r['dir_avg']['red']:+.2f} % | {td.get('spread_p50', nan):.3f} / {td.get('spread_p90', nan):.3f} | "
                 f"{td.get('offset_p50', nan):.3f} / {td.get('offset_p90', nan):.3f} | {amp.get('p50_opaque', nan):.3f} | "
                 + " / ".join(f"{be[str(l)] / be['0']:.3f}" for l in range(1, md + 1)) + " |")
    L.append("\nspread = std of a Gaussian's SH colour over the training cameras that contain it; offset = |its "
             "direction-averaged colour − its degree-0 colour|; both mean over RGB, opaque Gaussians (opacity ≥ 0.05). "
             "deg-1 amp = C1 · |band-1 coefficients| (max over RGB), the largest colour change band 1 can make.")
    (out / "report.md").write_text("\n".join(L) + "\n")
    (out / "summary.json").write_text(json.dumps({"summary": summary, "per_scene": per_scene}))
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "aggregate"])
    ap.add_argument("--run_dir")
    ap.add_argument("--step", default="019999")
    ap.add_argument("--out", default=os.environ.get("OUT", "/projects/hpc/radub/experiments/sh_views_040_v2"))
    ap.add_argument("--scenes", nargs="*")
    ap.add_argument("--groups", nargs="+", default=["eval_unseen", "eval_seen"])
    args = ap.parse_args()
    run(args) if args.mode == "run" else aggregate(args)
