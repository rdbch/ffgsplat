#!/usr/bin/env python3
"""Report of the DL3DV-1K points pipeline for a scene list: step times, sizes, EDGS / DA3-check stats
vs the 133 benchmark scenes, and the trainer-side loader check (normals log: load_edgs_points split
and reprojection checks passed, points per forward).
    python3 report.py <scene list> [--normals_logs DIR]
"""
import argparse, glob, json, re, statistics as st
from pathlib import Path

W = Path("/projects/hpc/radub")
ap = argparse.ArgumentParser()
ap.add_argument("list")
ap.add_argument("--edgs", default=str(W / "experiments/edgs_1k_slim"))
ap.add_argument("--chk", default=str(W / "experiments/edgs_1k_da3_check_t08-16"))
ap.add_argument("--normals", default=str(W / "experiments/normals_1k_up"))
a = ap.parse_args()
scenes = [l.strip() for l in open(a.list) if l.strip()]

ref = [json.load(open(f)) for f in glob.glob(str(W / "experiments/edgs_da3_check_t08-16/*/summary.json"))]
ref_kept = sorted(100 * r["kept"] / r["valid_scene_points"] for r in ref)
q = lambda v, p: v[min(len(v) - 1, int(p * len(v)))]
print(f"133 benchmark (t08-16): kept % p5 {q(ref_kept, .05):.1f}, median {q(ref_kept, .5):.1f}, p95 {q(ref_kept, .95):.1f}\n")

rows, secs = [], {}
for h in scenes:
    e, c = Path(a.edgs) / h, Path(a.chk) / h
    r = {"scene": h[:8], "done": (e / "PIPELINE_DONE").exists()}
    claim = Path(a.edgs) / "_claims" / h
    if (claim / "FAILED").exists():
        r["failed"] = open(claim / "log.txt").read().strip().splitlines()[-3:]
    if (e / "pipeline.json").exists():
        p = json.load(open(e / "pipeline.json"))
        r.update(p["seconds"]); r["temp_mb"], r["kept_mb"] = p["temp_mb"], p["kept_mb"]
        for k, v in p["seconds"].items():
            secs.setdefault(k, []).append(v)
    if (e / "features_meta.json").exists():
        m = json.load(open(e / "features_meta.json"))
        r.update(points=m["num_points"], valid=m["num_valid"], sky=m.get("sky", {}).get("num_points"),
                 uv_colour_err=round(m["ref_uv_colour_error"], 4), cams=m["num_cameras_used"])
    if (c / "summary.json").exists():
        s = json.load(open(c / "summary.json"))
        r.update(kept_pct=round(100 * s["kept"] / s["valid_scene_points"], 1), check_ref_uv_px=round(s["ref_uv_check_px"], 2),
                 align_err=round(s["align_rel_err_median"], 3))
    nl = Path(a.normals) / "_logs" / f"{h}.log"
    if nl.exists():
        t = nl.read_text()
        m = re.search(r"\] \w+: (\d+) points .*?reprojection median ([0-9.]+) px", t)
        r["loader"] = "OK" if (Path(a.normals) / h / "normals.npz").exists() else "FAIL: " + t.strip().splitlines()[-1][:200]
        if m:
            r["loader_points"], r["loader_reproj_px"] = int(m[1]), float(m[2])
    rows.append(r)

for r in rows:
    print(json.dumps(r))
print()
for k, v in secs.items():
    print(f"{k:11s} mean {st.mean(v):7.1f} s  max {max(v):6.0f} s")
if secs:
    tot = [sum(x) for x in zip(*secs.values())]
    print(f"{'total':11s} mean {st.mean(tot):7.1f} s / scene")
kept = [r["kept_mb"] for r in rows if "kept_mb" in r]
tmp = [r["temp_mb"] for r in rows if "temp_mb" in r]
if kept:
    print(f"kept on disk: mean {st.mean(kept):.0f} MB / scene -> x980 = {st.mean(kept) * 980 / 1e3:.0f} GB "
          f"(+ normals ~15 MB / scene); temp peak {max(tmp)} MB / scene")
