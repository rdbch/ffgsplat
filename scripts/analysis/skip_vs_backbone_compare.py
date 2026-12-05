#!/usr/bin/env python3
"""Cross-run table from skip_vs_backbone outputs ($WORK/experiments/skip_vs_backbone/<tag>/fwd, grads).

    python scripts/analysis/skip_vs_backbone_compare.py [tags ...]   -> prints markdown, writes compare.md
"""
import json
import sys
from pathlib import Path

from statistics import fmean

E = Path("/projects/hpc/radub/experiments/skip_vs_backbone")
TAGS = sys.argv[1:] or ["022_1016", "019_120", "027", "028", "030", "031"]


def load(tag):
    rows = [json.loads(p.read_text()) for p in (E / tag / "fwd").glob("*.json")]
    grads = {json.loads(p.read_text())["step"]: json.loads(p.read_text()) for p in (E / tag / "grads").glob("*.json")}
    return rows, grads


def mean(rows, grp, step, fn):
    v = [fn(r) for r in rows if r["group"] == grp and r["step"] == step]
    return fmean(v) if v else float("nan")


M = {
    "PSNR": lambda r: r["modes"]["ref"]["psnr_mean"],
    "drop bb_mean": lambda r: r["modes"]["ref"]["psnr_mean"] - r["modes"]["bb_mean"]["psnr_mean"],
    "drop sk_mean": lambda r: r["modes"]["ref"]["psnr_mean"] - r["modes"]["sk_mean"]["psnr_mean"],
    "bb share": lambda r: r["contrib"]["scene"]["mean"],
    "R2 spacing out": lambda r: r["probe"]["spacing"]["out"],
    "R2 spacing x0": lambda r: r["probe"]["spacing"]["x0"],
    "R2 pred scale out": lambda r: r["probe"]["pred_log_scale"]["out"],
}
lines = []
for tag in TAGS:
    rows, grads = load(tag)
    if not rows:
        continue
    steps = sorted({r["step"] for r in rows})
    n = {g: len({r["scene"] for r in rows if r["group"] == g}) for g in ("eval_seen", "eval_unseen")}
    complete = all(sum(1 for r in rows if r["step"] == s) == n["eval_seen"] + n["eval_unseen"] for s in steps)
    peak = max(steps, key=lambda s: mean(rows, "eval_unseen", s, M["PSNR"]))
    pick = sorted({steps[0], peak, steps[-1]})
    lines += [f"### {tag}  ({n['eval_seen']} seen / {n['eval_unseen']} unseen scenes{'' if complete else ', INCOMPLETE'}; "
              f"unseen peak at {peak + 1})", "",
              "| metric | " + " | ".join(f"{s + 1} seen / unseen" for s in pick) + " |", "|---|" + "---|" * len(pick)]
    for name, fn in M.items():
        lines.append(f"| {name} | " + " | ".join(
            f"{mean(rows, 'eval_seen', s, fn):.2f} / {mean(rows, 'eval_unseen', s, fn):.2f}" for s in pick) + " |")
    if grads:
        gs = sorted(grads)
        gp = sorted({gs[0], gs[-1]})
        lines.append("| dL/dz bb / skip | " + " | ".join(
            f"{grads[s]['dz']['bb'] / grads[s]['dz']['skip']:.2f}x" if s in grads else "-" for s in pick) + " |")
        fm = lambda s: grads[s]["shared_via"]["bb"].get("feature_mlp", float("nan")) / max(
            grads[s]["shared_via"]["skip"].get("feature_mlp", float("nan")), 1e-30)
        lines.append("| feature MLP grad via bb / skip | " + " | ".join(f"{fm(s):.1f}x" if s in grads else "-" for s in pick) + " |")
    lines.append("")
out = "\n".join(lines)
(E / "compare.md").write_text(out)
print(out)
