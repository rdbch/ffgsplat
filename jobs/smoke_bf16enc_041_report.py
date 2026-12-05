#!/usr/bin/env python3
"""Report of the bf16-encoder smokes (jobs/smoke_bf16enc_041.sh): memory peaks and per-section step
times, steps 11-29 (Utonia trainable), one column per job. The first job is the reference (A, fp32).

    python3 jobs/smoke_bf16enc_041_report.py <jobA> <jobB> [<jobC>]

Pairing: if every job saw the same scenes (same num_points / utonia_voxels / num_ref_views at each
step), the per-step ratios vs the first job are printed too (more reliable than the medians).
"""
import ast
import glob
import re
import statistics
import sys

LABELS = {"A": "fp32", "B": "bf16", "C": "bf16+CL", "D": "bf16+CL+c64", "E": "D+compile", "F": "C+compile"}
SECTIONS = ("step_time", "t_prep", "t_image_enc", "t_model_fwd", "t_render_loss", "t_model_bwd", "t_optim")
PAIR_KEYS = ("num_points", "utonia_voxels", "num_ref_views")
FIRST = 11   # Utonia trainable from step 10


def read(job):
    paths = glob.glob(f"/projects/hpc/radub/logs/*_{job}.out")
    if not paths:
        sys.exit(f"no log for job {job}")
    text = open(paths[0]).read()
    rows = {}
    for m in re.finditer(r"^\[step (\d+)\] (\{.*\})$", text, re.M):
        try:
            rows[int(m.group(1))] = ast.literal_eval(m.group(2))
        except (ValueError, SyntaxError):
            pass
    v = re.search(r"results/smoke_bf16enc_([A-Z])", text)
    name = LABELS.get(v.group(1), v.group(1)) if v else "?"
    if v and ("(bf16 enc)" in text) != (v.group(1) != "A"):
        name += "(!)"   # label from the output dir disagrees with the trainer's bf16 printout
    return dict(job=job, rows=rows, name=name, ok="exit code 0" in text)


def line(label, vals):
    print(f"{label:24}" + "".join(f"{v:>16}" for v in vals))


def main():
    jobs = sys.argv[1:]
    if not jobs:
        sys.exit(__doc__)
    cols = [read(j) for j in jobs]
    line("", [f"{c['job']} {c['name']}" for c in cols])
    line("finished ok", [str(c["ok"]) for c in cols])
    for key in ("mem_gib", "mem_reserved_gib"):   # mem_gib = peak allocated per update (reset each step)
        line(key + " (max)", [f"{max(v):.1f}" if (v := [r[key] for r in c["rows"].values() if key in r]) else "-"
                              for c in cols])
    for key in ("loss", "psnr") + SECTIONS:
        line(key + " (median)", [f"{statistics.median(v):.3f}"
                                 if (v := [r[key] for s, r in c["rows"].items() if s >= FIRST and key in r]) else "-"
                                 for c in cols])
    steps = sorted(set.intersection(*[{s for s in c["rows"] if s >= FIRST} for c in cols]))
    paired = bool(steps) and all(
        all(c["rows"][s].get(k) == cols[0]["rows"][s].get(k) for k in PAIR_KEYS for c in cols) for s in steps)
    print(f"steps {FIRST}-29; paired (same scenes at every step): {paired} ({len(steps)} common steps)")
    if paired and len(cols) > 1:
        enc = lambda r: r.get("t_image_enc", 0.0) + r.get("t_model_bwd", 0.0)
        for key, f in (("step_time", lambda r: r["step_time"]), ("t_image_enc+t_model_bwd", enc)):
            vals = [statistics.median(f(c["rows"][s]) / f(cols[0]["rows"][s]) for s in steps) if all(
                f(cols[0]["rows"][s]) > 0 for s in steps) else float("nan") for c in cols[1:]]
            line(f"{key} / first", ["1.000"] + [f"{x:.3f}" for x in vals])
    print("The encoder's forward is in t_image_enc (with the JPEG decode); its checkpoint recompute + backward")
    print("are inside t_model_bwd (with the rest of the model's backward).")


if __name__ == "__main__":
    main()
