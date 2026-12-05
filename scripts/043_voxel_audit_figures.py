"""Figures for the Utonia voxel audit (scripts/042_utonia_voxel_audit.py): photos and point clouds of
example scenes, and distributions over all cached scenes, incl. COLMAP vs EDGS r95 per scene (the
normalisation scales by the COLMAP points, the network sees the EDGS points).

-> <audit>/fig/*.png, <audit>/colmap_r95.jsonl, <audit>/doc_rows.json (aggregated rows for doc charts)

    python scripts/043_voxel_audit_figures.py
"""
import json
import os
import pickle
import sys
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: parser.pkl needs data.datasets
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tyro
from PIL import Image

REF = 3.56
STAGES = ["0 (0.04)", "1 (0.08)", "2 (0.16)", "3 (0.32)", "4 (0.64)"]
GREY, BLUE, ORANGE, RED = "#9a9a92", "#257de0", "#f47230", "#ec4647"


@dataclass
class Config:
    audit: Path = Path("/projects/hpc/radub/experiments/utonia_voxel_audit")
    cache: Path = Path("/projects/hpc/radub/experiments/scene_cache/2278e06c2e30")
    images: Path = Path("/projects/hpc/radub/datasets/dl3dv_merged")
    examples: Tuple[str, ...] = ("3671f05f", "f0e9cce7", "a4e84d38", "e8b9171c", "bb98074d")
    workers: int = 0


def colmap_r95(args):
    cache, name = args
    try:
        with open(cache / name / "parser.pkl", "rb") as f:
            p = pickle.load(f)
        r = np.linalg.norm(np.asarray(p.points, dtype=np.float64), axis=1)
        cams = np.linalg.norm(p.camtoworlds[:, :3, 3], axis=1)
        return dict(scene=name, colmap_r95=float(np.percentile(r, 95)), colmap_n=int(len(r)),
                    cam_r50=float(np.median(cams)), cam_rmax=float(cams.max()))
    except Exception as e:
        return dict(scene=name, error=repr(e))


def main(cfg: Config):
    fig_dir = cfg.audit / "fig"
    fig_dir.mkdir(exist_ok=True)
    rows = [json.loads(l) for l in open(cfg.audit / "scenes.jsonl")]
    med = float(np.median([r["proxy"] for r in rows]))
    by = {r["scene"]: r for r in rows}
    for r in rows:
        r["px"] = r["proxy"] / med
    # A typical scene: old, train, proxy closest to the median, r95 near the target.
    typical = min((r for r in rows if r["old"] and r["role"] == "train" and abs(r["r95"] / REF - 1) < 0.1),
                  key=lambda r: abs(np.log(r["px"])))
    ex = [typical["scene"]] + [next(n for n in by if n.startswith(p)) for p in cfg.examples]
    print("typical scene:", typical["scene"][:8], f"proxy {typical['px']:.2f}x r95 {typical['r95']:.2f}")

    # ---- COLMAP r95 for every scene ----
    workers = cfg.workers or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))
    with Pool(workers) as pool:
        col = pool.map(colmap_r95, [(cfg.cache, r["scene"]) for r in rows], chunksize=8)
    with open(cfg.audit / "colmap_r95.jsonl", "w") as f:
        for c in col:
            f.write(json.dumps(c) + "\n")
    bad = [c for c in col if "error" in c]
    print(f"COLMAP r95: {len(col) - len(bad)} ok, {len(bad)} errors {bad[:2]}")
    for c in col:
        if "error" not in c:
            by[c["scene"]].update(c)
    ok = [r for r in rows if "colmap_r95" in r]

    def label(r):
        return f"{r['scene'][:8]} ({'new' if not r['old'] else 'old'})"

    # ---- F1: photos ----
    fig, axes = plt.subplots(len(ex), 3, figsize=(12, 2.6 * len(ex)))
    for i, n in enumerate(ex):
        r = by[n]
        d = cfg.images / n / "gaussian_splat" / "images_4"
        frames = sorted(os.listdir(d))
        for j, k in enumerate(np.linspace(0, len(frames) - 1, 3).astype(int)):
            ax = axes[i, j]
            ax.imshow(Image.open(d / frames[k]).convert("RGB"))
            ax.set_xticks([]), ax.set_yticks([])
            if j == 0:
                tag = "typical" if n == typical["scene"] else ""
                ax.set_ylabel(f"{label(r)} {tag}\nproxy {r['px']:.1f}x · EDGS r95 {r['r95']:.1f}", fontsize=9)
    fig.suptitle("Example scenes: first, middle and last training frame", fontsize=12)
    fig.tight_layout()
    fig.savefig(fig_dir / "f1_photos.jpg", dpi=80, pil_kwargs=dict(quality=80))
    plt.close(fig)

    # ---- F2: point clouds, top (x-y) and side (x-z), full extent + zoom to 5x target ----
    fig, axes = plt.subplots(len(ex), 3, figsize=(13, 3.6 * len(ex)))
    rng = np.random.default_rng(0)
    for i, n in enumerate(ex):
        r = by[n]
        m = np.load(cfg.cache / n / "means.npy", mmap_mode="r")
        pts = np.asarray(m[: len(m) - r["num_sky"]], dtype=np.float32)
        pts = pts[rng.choice(len(pts), min(150_000, len(pts)), replace=False)]
        dist = np.linalg.norm(pts, axis=1)
        far = dist > 5 * REF
        for j, (a, b, lim, title) in enumerate([(0, 1, None, "top view (x, y), full extent"),
                                                (0, 2, None, "side view (x, z), full extent"),
                                                (0, 1, 6 * REF, "top view, zoom to ±21")]):
            ax = axes[i, j]
            ax.scatter(pts[~far, a], pts[~far, b], s=0.2, c=GREY, alpha=0.35, linewidths=0, rasterized=True)
            ax.scatter(pts[far, a], pts[far, b], s=0.6, c=RED, alpha=0.6, linewidths=0, rasterized=True)
            for rad, ls, c in ((REF, "-", BLUE), (5 * REF, "--", ORANGE)):
                ax.add_patch(plt.Circle((0, 0), rad, fill=False, ls=ls, color=c, lw=1.2))
            L = lim or max(float(np.abs(pts[:, [a, b]]).max()), 6 * REF) * 1.02
            ax.set_xlim(-L, L), ax.set_ylim(-L, L), ax.set_aspect("equal")
            ax.tick_params(labelsize=7)
            ax.set_title(title if i == 0 else "", fontsize=9)
            if j == 0:
                ax.set_ylabel(f"{label(r)}\nproxy {r['px']:.1f}x · beyond 5x: {r['beyond']['5'] * 100:.1f} %\n"
                              f"COLMAP r95 {r.get('colmap_r95', float('nan')):.2f} · EDGS r95 {r['r95']:.1f}", fontsize=9)
    fig.suptitle("EDGS points fed to Utonia (150k sample). Blue: target r95 3.56. Orange: 5x cut (17.8). "
                 "Red: points beyond 5x", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(fig_dir / "f2_pointclouds.jpg", dpi=80, pil_kwargs=dict(quality=80))
    plt.close(fig)

    # ---- F3: voxels per stage, examples vs the p10-p90 / p99 band of all scenes ----
    V = np.array([r["voxels"] for r in rows], dtype=float)
    fig, ax = plt.subplots(figsize=(8, 5))
    xs = np.arange(5)
    ax.fill_between(xs, np.percentile(V, 10, 0), np.percentile(V, 90, 0), color=GREY, alpha=0.25, label="all scenes, p10–p90")
    ax.plot(xs, np.percentile(V, 50, 0), color=GREY, lw=2, label="all scenes, median")
    ax.plot(xs, np.percentile(V, 99, 0), color=GREY, lw=1, ls="--", label="all scenes, p99")
    cols = [GREY, RED, ORANGE, "#ee7fac", "#6a4ce2", "#00b894"]
    for n, c in zip(ex[1:], cols[1:]):
        ax.plot(xs, by[n]["voxels"], marker="o", color=c, lw=1.8, label=f"{label(by[n])}, {by[n]['px']:.0f}x")
    ax.set_yscale("log"), ax.set_xticks(xs, STAGES), ax.set_xlabel("Utonia encoder stage (voxel size)")
    ax.set_ylabel("voxels (log)")
    ax.set_title("Pooling barely reduces the broken scenes: stage-4 voxels stay ~100x above the median")
    ax.legend(fontsize=8), ax.grid(alpha=0.3, which="both")
    fig.tight_layout(), fig.savefig(fig_dir / "f3_stage_voxels.png", dpi=110), plt.close(fig)

    # ---- F4: distributions ----
    old = np.array([r["old"] for r in rows])
    rr = np.array([r["r95"] / REF for r in rows])
    px = np.array([r["px"] for r in rows])
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    ax = axes[0, 0]
    bins = np.logspace(np.log10(0.2), np.log10(60), 50)
    ax.hist(rr[old], bins, color=GREY, alpha=0.8, label=f"old ({old.sum()})")
    ax.hist(rr[~old], bins, color=BLUE, alpha=0.6, label=f"new ({(~old).sum()})")
    ax.axvline(1, color="k", lw=1), ax.axvline(5, color=ORANGE, ls="--", lw=1.2)
    ax.set_xscale("log"), ax.set_yscale("log"), ax.set_xlabel("EDGS r95 / target 3.56 (log)"), ax.set_ylabel("scenes (log)")
    ax.set_title("EDGS r95 after normalisation: tight around 1x, long tail"), ax.legend(fontsize=8)
    ax = axes[0, 1]
    c95 = np.array([r.get("colmap_r95", np.nan) for r in rows])
    b2 = np.logspace(np.log10(0.5), np.log10(250), 60)
    ax.hist(c95, b2, color="k", alpha=0.85, label="COLMAP r95 (all 2,090 scenes = 3.56)")
    ax.hist(rr * REF, b2, color=BLUE, alpha=0.6, label="EDGS r95 (what Utonia sees)")
    ax.axvline(5 * REF, color=ORANGE, ls="--", lw=1.2, label="5x cut (17.8)")
    ax.set_xscale("log"), ax.set_yscale("log"), ax.set_xlabel("r95 after normalisation (log)"), ax.set_ylabel("scenes (log)")
    ax.set_title("Scaling pins COLMAP r95 at 3.56; EDGS r95 is left free"), ax.legend(fontsize=8)
    ax = axes[1, 0]
    ax.scatter(rr[old], px[old], s=6, c=GREY, alpha=0.6, label="old")
    ax.scatter(rr[~old], px[~old], s=6, c=BLUE, alpha=0.6, label="new")
    ax.axhline(10.27, color="k", ls="--", lw=1)
    ax.text(0.22, 11.5, "040's worst survived scene (10.3x, ~99 GiB)", fontsize=8)
    t4 = sorted(rows, key=lambda r: -r["px"])[:4]
    ax.annotate(t4[0]["scene"][:8], (t4[0]["r95"] / REF, t4[0]["px"]), fontsize=7, xytext=(-50, -12), textcoords="offset points")
    ax.annotate(f"{t4[1]['scene'][:8]}, {t4[2]['scene'][:8]}", (t4[1]["r95"] / REF, t4[1]["px"]), fontsize=7, xytext=(-110, 6), textcoords="offset points")
    ax.annotate(t4[3]["scene"][:8], (t4[3]["r95"] / REF, t4[3]["px"]), fontsize=7, xytext=(-48, 4), textcoords="offset points")
    ax.set_xscale("log"), ax.set_yscale("log"), ax.set_xlabel("EDGS r95 / target (log)"), ax.set_ylabel("memory proxy, x median (log)")
    ax.set_title("Long tails -> more memory (Spearman 0.65 on log r95)"), ax.legend(fontsize=8)
    ax = axes[1, 1]
    for sel, c, lab in ((old, GREY, "old"), (~old, BLUE, "new")):
        s = np.sort(px[sel]); ax.plot(s, 1 - np.arange(len(s)) / len(s), color=c, lw=2, label=f"{lab}, now")
        cut = np.sort([r["cuts"]["5"]["proxy"] / med for r, o in zip(rows, sel) if o])
        ax.plot(cut, 1 - np.arange(len(cut)) / len(cut), color=c, lw=1.2, ls="--", label=f"{lab}, 5x cut")
    ax.axvline(10.27, color="k", ls=":", lw=1)
    ax.set_xscale("log"), ax.set_yscale("log"), ax.set_xlabel("memory proxy, x median (log)"), ax.set_ylabel("share of scenes ≥ x (log)")
    ax.set_title("Tail of the memory distribution, now vs with a 5x cut"), ax.legend(fontsize=8)
    for a in axes.flat:
        a.grid(alpha=0.3, which="both")
    fig.tight_layout(), fig.savefig(fig_dir / "f4_distributions.png", dpi=100), plt.close(fig)

    # ---- F5: stage voxels distribution, old vs new (box) ----
    fig, ax = plt.subplots(figsize=(9, 4.8))
    pos = np.arange(5)
    for k, (sel, c, lab) in enumerate(((old, GREY, "old"), (~old, BLUE, "new"))):
        b = ax.boxplot([V[sel, s] for s in range(5)], positions=pos + (k - 0.5) * 0.35, widths=0.3, patch_artist=True,
                       whis=(1, 99), flierprops=dict(marker=".", markersize=3, markerfacecolor=c, markeredgecolor=c))
        for p in b["boxes"]:
            p.set_facecolor(c), p.set_alpha(0.6)
        ax.plot([], [], color=c, lw=6, alpha=0.6, label=lab)
    ax.set_yscale("log"), ax.set_xticks(pos, STAGES), ax.set_xlabel("Utonia stage (voxel size)"), ax.set_ylabel("voxels (log)")
    ax.set_title("Voxels per stage over all scenes (whiskers p1–p99, dots beyond)"), ax.legend(), ax.grid(alpha=0.3, which="both")
    fig.tight_layout(), fig.savefig(fig_dir / "f5_stage_boxes.png", dpi=100), plt.close(fig)

    # ---- thumbnails (middle frame) for the doc ----
    import base64, io
    thumbs = {}
    for n in ex:
        d = cfg.images / n / "gaussian_splat" / "images_4"
        frames = sorted(os.listdir(d))
        im = Image.open(d / frames[len(frames) // 2]).convert("RGB")
        im.thumbnail((220, 220))
        buf = io.BytesIO(); im.save(buf, "JPEG", quality=55)
        thumbs[n[:8]] = base64.b64encode(buf.getvalue()).decode()
    json.dump(thumbs, open(cfg.audit / "thumbs.json", "w"))
    print("thumb sizes", {k: len(v) for k, v in thumbs.items()})

    # ---- aggregated rows for the doc charts ----
    edges = [0, 0.5, 0.75, 0.9, 1.1, 1.5, 2, 3, 5, 10, 1e9]
    labs = ["<0.5", "0.5-0.75", "0.75-0.9", "0.9-1.1", "1.1-1.5", "1.5-2", "2-3", "3-5", "5-10", ">10"]
    hist = []
    for s, sel in (("old", old), ("new", ~old)):
        cnt, _ = np.histogram(rr[sel], edges)
        hist += [dict(bin=l, set=s, n=int(n)) for l, n in zip(labs, cnt)]
    stage = [dict(stage=k, set=s, p10=float(np.percentile(V[sel, k], 10)), p50=float(np.percentile(V[sel, k], 50)),
                  p90=float(np.percentile(V[sel, k], 90)), p99=float(np.percentile(V[sel, k], 99)), max=float(V[sel, k].max()))
             for k in range(5) for s, sel in (("old", old), ("new", ~old))]
    exrows = [dict(scene=n[:8], kind="typical" if n == typical["scene"] else ("new" if not by[n]["old"] else "old"),
                   **{f"v{k}": by[n]["voxels"][k] for k in range(5)}) for n in ex]
    c95ok = c95[~np.isnan(c95)]
    json.dump(dict(r95_hist=hist, stage=stage, examples=exrows, typical=typical["scene"],
                   colmap_r95_pct={q: float(np.percentile(c95ok, q)) for q in (1, 50, 99)},
                   edgs_over_colmap_pct={q: float(np.nanpercentile(rr * REF / c95, q)) for q in (50, 95, 99, 100)}),
              open(cfg.audit / "doc_rows.json", "w"), indent=1)
    print(json.dumps(json.load(open(cfg.audit / "doc_rows.json")), separators=(",", ":")))


if __name__ == "__main__":
    main(tyro.cli(Config))
