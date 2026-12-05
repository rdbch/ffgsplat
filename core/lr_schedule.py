"""(2026-12-05) Warmup-stable-decay LR factor (`optimizer.schedule=wsd`), pure Python so it can be checked
without torch: `python core/lr_schedule.py 20000` prints the curve."""
import math


def wsd_factor(step, total, warmup, decay_frac, shape="1-sqrt", start=0.1, final=0.01):
    """LR / peak LR at training step `step` (0-based) of `total`: linear `start` -> 1 over `warmup` steps,
    1 until the last round(decay_frac x total) steps, then down to `final` at step total - 1."""
    decay_start = total - int(round(decay_frac * total))
    if warmup > 0 and step < warmup:
        return start + (1.0 - start) * step / warmup
    if step < decay_start:
        return 1.0
    p = min(1.0, (step - decay_start) / max(1, total - 1 - decay_start))
    if shape == "1-sqrt":
        d = 1.0 - math.sqrt(p)
    elif shape == "linear":
        d = 1.0 - p
    elif shape == "cos":
        d = 0.5 * (1.0 + math.cos(math.pi * p))
    else:
        raise ValueError(f"optimizer.decay_shape must be 1-sqrt, linear or cos, got {shape!r}")
    return final + (1.0 - final) * d


def ramp_factor(step, start, steps):
    """0 before `start`, linear 0 -> 1 over `steps` steps from `start`, then 1 (steps <= 0: always 1)."""
    if steps <= 0:
        return 1.0
    return min(1.0, max(0.0, (step - start) / steps))


if __name__ == "__main__":
    import sys
    total = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    warm = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    frac = float(sys.argv[3]) if len(sys.argv) > 3 else 0.325
    for s in sorted({0, warm // 2, warm, total // 4, total // 2, total - int(round(frac * total)) - 1,
                     total - int(round(frac * total)), *(total - int(round(frac * total)) + int(k * frac * total / 4)
                                                         for k in (1, 2, 3)), total - 1}):
        f = wsd_factor(s, total, warm, frac)
        print(f"step {s:6d}: x{f:.4f}  lr {4e-4 * f:.2e}   Utonia (x0.3, freeze 1000, ramp 500) "
              f"{4e-4 * 0.3 * f * ramp_factor(s, 1000, 500):.2e}")
