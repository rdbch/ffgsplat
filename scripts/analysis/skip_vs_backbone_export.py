#!/usr/bin/env python3
"""Export every skip_vs_backbone run into one compact JSON for the report page
($WORK/viewers/skip_vs_backbone/data.json). Stdlib only (runs on the login node).

    python scripts/analysis/skip_vs_backbone_export.py
"""
import json
from pathlib import Path

E = Path("/projects/hpc/radub/experiments/skip_vs_backbone")
OUT = Path("/projects/hpc/radub/viewers/skip_vs_backbone/data.json")
RUNS = [  # tag, label, short description
    ("022_1016", "022 full (1016)", "narrow LitePT, sky sphere, grid 0.005, 60k"),
    ("019_120", "019", "narrow, no sky, grid 0.005, 60k"),
    ("027", "027", "wide model, bf16, v2 features, 60k"),
    ("028", "028", "wide model, bf16, v1 features, 60k"),
    ("030", "030", "wide, sky sh0 only, 60k"),
    ("031", "031", "narrow, clean points, grid 0.01, cluster views, 200k"),
    ("032s_base", "032s base", "031 recipe, 10 training scenes, 20k"),
    ("032s_knnin_g1_opa0.1", "032s kNN-scale, opacity 0.1", "+ kNN reference scale input, init opacity 0.1, 10 scenes, 20k"),
    ("032s_knnin_g1_opa0.25", "032s kNN-scale, opacity 0.25", "+ kNN reference scale input, init opacity 0.25, 10 scenes, 20k"),
    ("033s_uto_h3_fz500", "033s Utonia, fz500", "Utonia-tiny point stream + separate image stream, height-scaled, frozen 500 steps, 10 scenes, 10k"),
    ("033s_uto_s1_fz1000", "033s Utonia, fz1000", "Utonia-tiny point stream + separate image stream, scale 1, frozen 1000 steps, 10 scenes (still training)"),
]
MODES = ["bb_mean", "bb_shuf", "sk_mean", "sk_shuf", "im_mean", "im_shuf"]


def r3(x):
    return None if x is None else round(float(x), 4)


def export(tag):
    fdir = E / tag / "fwd"
    if not fdir.exists():
        return None
    rows = [json.loads(p.read_text()) for p in sorted(fdir.glob("*.json"))]
    if not rows:
        return None
    steps = sorted({r["step"] for r in rows})
    scenes = {}
    for r in rows:
        sc = scenes.setdefault(r["scene"][:8], {"group": r["group"], "env": r.get("environment"), "by": {}})
        ref = r["modes"]["ref"]["psnr_mean"]
        sc["by"][str(r["step"])] = {
            "psnr": r3(ref),
            "noise": r3(ref - r["modes"]["ref2"]["psnr_mean"]),
            **{f"drop_{m}": r3(ref - r["modes"][m]["psnr_mean"]) for m in MODES if m in r["modes"]},
            **({f"share_{k}": r3(v) for k, v in r["contrib_streams"].items()} if "contrib_streams" in r else {}),
            "r2_spacing_img": r3(r["probe"]["spacing"].get("img")),
            "bb_share": r3(r["contrib"]["scene"]["mean"]),
            "r2_spacing_out": r3(r["probe"]["spacing"]["out"]),
            "r2_spacing_x0": r3(r["probe"]["spacing"]["x0"]),
            "r2_spacing_skip": r3(r["probe"]["spacing"]["skip"]),
            "r2_scale_out": r3(r["probe"]["pred_log_scale"]["out"]),
            "r2_scale_x0": r3(r["probe"]["pred_log_scale"]["x0"]),
            "eff_rank_out": r3(r["health"]["eff_rank"]["out"]),
            "cka_out_x0": r3(r["health"]["cka"]["out_x0"]),
            "d_scale_bbshuf": r3(r["modes"]["bb_shuf"]["delta"]["log_scale"]),
            "d_offset_bbshuf": r3(r["modes"]["bb_shuf"]["delta"]["offset_vox"]),
        }
    grads = {}
    for p in sorted((E / tag / "grads").glob("*.json")):
        g = json.loads(p.read_text())
        grads[str(g["step"])] = {
            "loss": r3(g["loss"]), "dz_bb": g["dz"]["bb"], "dz_skip": g["dz"]["skip"], "dz_img": g["dz"].get("img"),
            "g_over_w": {k: v["grad_over_w"] for k, v in g["param"].items()},
            "fmlp_via_bb": g["shared_via"]["bb"].get("feature_mlp"),
            "fmlp_via_skip": g["shared_via"]["skip"].get("feature_mlp"),
        }
    weights = None
    wp = E / tag / "weights.json"
    if wp.exists():
        w = json.loads(wp.read_text())
        weights = {"steps": w["steps"],
                   "rel_change": {k: [r3(x) if x is not None else None for x in v["rel_change"]] for k, v in w["groups"].items()},
                   "fusion_bb": [r3(f["per_col_bb"]) for f in w["fusion"]],
                   "fusion_skip": [r3(f["per_col_skip"]) for f in w["fusion"]]}
    return {"steps": steps, "scenes": scenes, "grads": grads, "weights": weights}


data = {"runs": []}
for tag, label, desc in RUNS:
    d = export(tag)
    if d is None:
        print(f"skip {tag} (no results)")
        continue
    n = len(d["scenes"])
    print(f"{tag}: {n} scenes x {len(d['steps'])} steps, {len(d['grads'])} grad steps, weights {'y' if d['weights'] else 'n'}")
    data["runs"].append({"tag": tag, "label": label, "desc": desc, **d})
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(data, separators=(",", ":")))
print(f"{OUT} {OUT.stat().st_size / 1024:.0f} KB")
