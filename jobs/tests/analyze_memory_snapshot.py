"""What holds the memory at the peak of a `torch.cuda.memory._dump_snapshot` pickle.

    python analyze_memory_snapshot.py snapshot.pickle [--top 30]

Replays the allocator trace (alloc / free_completed), finds the moment of peak allocated
memory and groups the blocks alive then by their allocation site: the innermost stack frame
inside ffgsplat / LitePT / gsplat / spconv / torch.nn (skipping generic torch internals).
"""
import argparse
import collections
import pickle

ap = argparse.ArgumentParser()
ap.add_argument("snapshot")
ap.add_argument("--top", type=int, default=30)
args = ap.parse_args()
snap = pickle.load(open(args.snapshot, "rb"))
trace = [e for dev in snap["device_traces"] for e in dev]

KEEP = ("ffgsplat/core", "ffgsplat/models", "ffgsplat/data", "litept/", "gsplat/", "spconv/", "torch/nn/", "flash_attn", "fused_ssim", "torch/autograd")


def site(frames):
    first = None
    for f in frames:
        name = f"{f['filename'].split('/projects/hpc/radub/')[-1]}:{f['line']} {f['name']}"
        first = first or name
        if any(k in f["filename"] for k in KEEP):
            return name
    return first or "?"


live, cur, peak, peak_live = {}, 0, 0, {}
for e in trace:
    a = e["action"]
    if a == "alloc":
        live[e["addr"]] = (e["size"], e.get("frames", []))
        cur += e["size"]
        if cur > peak:
            peak, peak_live = cur, dict(live)
    elif a in ("free_completed",):
        if e["addr"] in live:
            cur -= live.pop(e["addr"])[0]
print(f"{len(trace)} events; peak allocated (traced) {peak / 2**30:.2f} GiB, {len(peak_live)} blocks alive")
groups = collections.Counter()
counts = collections.Counter()
for size, frames in peak_live.values():
    s = site(frames)
    groups[s] += size
    counts[s] += 1
for s, size in groups.most_common(args.top):
    print(f"{size / 2**30:8.2f} GiB {100 * size / peak:5.1f} %  x{counts[s]:<5d} {s}")
