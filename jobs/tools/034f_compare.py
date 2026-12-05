#!/usr/bin/env python3
"""034f (job 2083) vs 031 (job 1765) vs the predictions logged in docs/research_log.md.

Reads only the Slurm logs; writes experiments/034f_compare/report.md (+ trajectory.csv).
    python3 jobs/tools/034f_compare.py [--run LOG] [--ref LOG] [--out DIR]
"""
import argparse, csv, os, re, statistics
from collections import defaultdict

W = "/projects/hpc/radub"
EVAL = re.compile(r"\[eval step (\d+)\] (eval_(?:seen|unseen)(?:_no_image|_no_point)?) mean over \d+ scenes: "
                  r"PSNR: ([0-9.]+), SSIM: ([0-9.]+), LPIPS: ([0-9.]+)")
SCENE = re.compile(r"\[eval step (\d+)\] (eval_(?:seen|unseen)) ([0-9a-f]{8}) \((\w+)\) PSNR: ([0-9.]+)")
STEP_TIME = re.compile(r"\[step (\d+)\] \{.*'step_time': ([0-9.]+)")

# (metric, step or "best", lo, hi) as logged on 2026-11-25
PRED = [("unseen PSNR best", "best", 18.9, 19.5), ("unseen PSNR 60k", 59999, 18.8, 19.3),
        ("unseen LPIPS 60k", 59999, 0.38, 0.40), ("seen PSNR 60k", 59999, 22.5, 23.5),
        ("seen LPIPS 60k", 59999, 0.27, 0.30)]


def parse(path):
    ev, sc, st = defaultdict(dict), defaultdict(dict), {}
    for line in open(path, errors="replace"):
        if m := EVAL.match(line):
            ev[int(m[1])][m[2]] = (float(m[3]), float(m[4]), float(m[5]))
        elif m := SCENE.match(line):
            sc[(int(m[1]), m[2])][m[3]] = float(m[5])
        elif m := STEP_TIME.match(line):
            st[int(m[1])] = float(m[2])
    return ev, sc, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=f"{W}/logs/ffgs_034f_2083.out")
    ap.add_argument("--ref", default=f"{W}/logs/ffgs_031_1765.out")
    ap.add_argument("--out", default=f"{W}/experiments/034f_compare")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ev, sc, st = parse(a.run)
    rev, rsc, _ = parse(a.ref)
    if not ev:
        raise SystemExit(f"no evals in {a.run}")
    steps = sorted(ev)
    last = steps[-1]
    g = lambda e, s, k, i: e.get(s, {}).get(k, (None,) * 3)[i]
    f = lambda x, d=2: "–" if x is None else f"{x:.{d}f}"

    L = [f"# 034f (job 2083) vs 031 (job 1765)\n", f"Run log: `{a.run}`, last eval step {last + 1}.\n",
         "## Trajectory (PSNR / LPIPS)\n",
         "| step | seen 034f | seen 031 | unseen 034f | unseen 031 | Δ unseen |", "|---|---|---|---|---|---|"]
    rows = []
    for s in steps:
        su, ru = g(ev, s, "eval_unseen", 0), g(rev, s, "eval_unseen", 0)
        L.append(f"| {s + 1} | {f(g(ev, s, 'eval_seen', 0))} / {f(g(ev, s, 'eval_seen', 2), 3)} | "
                 f"{f(g(rev, s, 'eval_seen', 0))} / {f(g(rev, s, 'eval_seen', 2), 3)} | "
                 f"{f(su)} / {f(g(ev, s, 'eval_unseen', 2), 3)} | {f(ru)} / {f(g(rev, s, 'eval_unseen', 2), 3)} | "
                 f"{'–' if su is None or ru is None else f'{su - ru:+.2f}'} |")
        rows.append([s + 1, *(g(ev, s, k, i) for k in ("eval_seen", "eval_unseen") for i in range(3)),
                     *(g(rev, s, k, i) for k in ("eval_seen", "eval_unseen") for i in range(3))])
    with open(os.path.join(a.out, "trajectory.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["step"] + [f"{r}_{k}_{m}" for r in ("034f", "031") for k in ("seen", "unseen")
                               for m in ("psnr", "ssim", "lpips")])
        w.writerows(rows)

    best_s = max(steps, key=lambda s: g(ev, s, "eval_unseen", 0) or -1)
    rbest_s = max(rev, key=lambda s: g(rev, s, "eval_unseen", 0) or -1)
    L += ["", f"Best unseen: 034f **{f(g(ev, best_s, 'eval_unseen', 0))}** at {best_s + 1}; "
              f"031 {f(g(rev, rbest_s, 'eval_unseen', 0))} at {rbest_s + 1} (whole 200k run).\n"]

    L += ["## Predictions (logged 2026-11-25)\n", "| metric | predicted | 034f | 031 same step | verdict |",
          "|---|---|---|---|---|"]
    for name, s, lo, hi in PRED:
        k = "eval_unseen" if name.startswith("unseen") else "eval_seen"
        i = 2 if "LPIPS" in name else 0
        if s == "best":
            v, r = g(ev, best_s, k, i), g(rev, rbest_s, k, i)
        else:
            s = s if s in ev else last
            v, r = g(ev, s, k, i), g(rev, s, k, i)
        verdict = "–" if v is None else ("in range" if lo <= v <= hi else ("above" if v > hi else "below"))
        L.append(f"| {name} | {lo} – {hi} | {f(v, 3 if i else 2)} | {f(r, 3 if i else 2)} | {verdict} |")
    peak_frac = (best_s + 1) / (last + 1)
    drop = (g(ev, best_s, "eval_unseen", 0) or 0) - (g(ev, last, "eval_unseen", 0) or 0)
    rdrop = (g(rev, rbest_s, "eval_unseen", 0) or 0) - (g(rev, last, "eval_unseen", 0) or 0) if last in rev else None
    L += ["", f"- Unseen peak at step {best_s + 1} ({peak_frac:.0%} of the run; predicted 20k–40k).",
          f"- Unseen drop peak → last: 034f {drop:.2f} dB" + (f", 031 {rdrop:.2f} dB over the same steps"
                                                             if rdrop is not None else "") + ".",
          f"- Beats 031's best unseen (19.08): **{'yes' if (g(ev, best_s, 'eval_unseen', 0) or 0) > 19.079 else 'no'}**.\n"]

    L += ["## Stream ablation (PSNR, cost of zeroing a stream)\n",
          "| step | seen full | seen no image | seen no point | unseen full | unseen no image | unseen no point |",
          "|---|---|---|---|---|---|---|"]
    for s in steps:
        if "eval_seen_no_image" in ev[s]:
            vals = [g(ev, s, k, 0) for k in ("eval_seen", "eval_seen_no_image", "eval_seen_no_point",
                                             "eval_unseen", "eval_unseen_no_image", "eval_unseen_no_point")]
            L.append(f"| {s + 1} | " + " | ".join(f(v) for v in vals) + " |")

    if (last, "eval_unseen") in rsc and (last, "eval_unseen") in sc:
        a_, b_ = sc[(last, "eval_unseen")], rsc[(last, "eval_unseen")]
        d = {k: a_[k] - b_[k] for k in a_ if k in b_}
        L += ["", f"## Unseen per scene at {last + 1} (034f − 031)\n",
              f"Better on {sum(v > 0 for v in d.values())} / {len(d)}; mean {statistics.mean(d.values()):+.2f} dB.\n",
              "| scene | 034f | 031 | Δ |", "|---|---|---|---|"]
        for k in sorted(d, key=d.get):
            L.append(f"| {k} | {a_[k]:.2f} | {b_[k]:.2f} | {d[k]:+.2f} |")

    if st:
        fr = [v for k, v in st.items() if 200 <= k < 1000]
        un = [v for k, v in st.items() if k >= 1200]
        L += ["", "## Step time\n",
              f"- frozen (200–1000): {statistics.median(fr):.2f} s" if fr else "- frozen: –",
              f"- unfrozen (≥ 1200): {statistics.median(un):.2f} s (predicted ~5.8)" if un else "- unfrozen: –"]

    open(os.path.join(a.out, "report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
