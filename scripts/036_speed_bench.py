"""Speed benchmark of the training step (036 speed plan): one GPU, the config of a checkpoint,
the same micro-batches for every variant. Per variant: one warm-up step, then `--steps` timed
steps with the section timers (`trainer.time_sections`), the peak memory, and (first) the
gradient of one micro-batch against the baseline's (same seed, no random background): cosine
and relative norm difference, so "same gradients" is checked, not assumed.

    python scripts/036_speed_bench.py --config_from <ckpt> [--steps 4] [--variants a,b] [key=value ...]
"""
import argparse
import json
import random
import time

import numpy as np
import torch
from omegaconf import OmegaConf

from core.trainer_dl3dv import DL3DVTrainConfig, TrainerDL3DV

# name -> settings on top of the baseline (see `apply`). Order = run order.
VARIANTS = {
    "baseline": {},
    "render8": dict(render=8),
    "channels_last": dict(channels_last=True),
    "convnext_frozen": dict(img_frozen=True),
    "utonia_frozen": dict(uto_frozen=True),
    "both_frozen": dict(img_frozen=True, uto_frozen=True),
    "every2": dict(every_img=2, every_uto=2),
    "every2_convnext": dict(every_img=2),
    "every4": dict(every_img=4, every_uto=4),
    "convnext_half_res": dict(img_scale=0.5),
    "lowres2_render": dict(low_res=True),
    "no_ckpt": dict(ckpt=False),
    "no_ckpt_half_res": dict(ckpt=False, img_scale=0.5),
    "r8_half_res": dict(render=8, img_scale=0.5),
    "r8_half_res_every2": dict(render=8, img_scale=0.5, every_img=2, every_uto=2),
    "baseline_again": {},
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config_from", required=True)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--variants", default=None)
    ap.add_argument("--out", default=None)
    args, overrides = ap.parse_known_args()
    saved = torch.load(args.config_from, map_location="cpu", weights_only=False)["config"]
    cfg = OmegaConf.merge(OmegaConf.structured(DL3DVTrainConfig), saved, OmegaConf.from_dotlist(overrides))
    cfg.wandb.mode = "disabled"
    cfg.trainer.time_sections = True
    cfg.trainer.num_steps = 60000
    cfg.trainer.output_dir = "results/_speed_bench"
    accum = cfg.trainer.grad_accum_steps
    trainer = TrainerDL3DV(cfg)
    trainer.build_dataloaders()
    trainer.build_model()
    trainer.build_optimizer()
    trainer.model.train()
    enc = trainer.model.image_encoder
    base_chunk = enc.chunk
    torch.backends.cudnn.benchmark = False
    STEP0 = 20000   # past both freezes, SH degree at its maximum

    it = trainer._train_batches()

    def next_batches():
        out = []
        for _ in range(accum):
            b = next(it)
            scene = trainer.scenes[int(b["scene"][0])]
            if "means" not in b:
                b["means"], b["feat"], b["pos_radius"], b["cull_keep_frac"] = trainer._train_points(scene, b)
            b["utonia_scale"] = getattr(scene, "utonia_scale", 1.0)
            out.append(b)
        return out

    fixed = [next_batches() for _ in range(args.steps)]
    print(f"{args.steps} fixed steps x {accum} micro-batches; points per forward "
          f"{[int(b['means'].shape[0]) for bs in fixed for b in bs]}")

    def apply(v):
        c = trainer.cfg
        enc.chunk = v.get("chunk", base_chunk)
        enc.grad_checkpoint = v.get("ckpt", True)
        # Input format only (the weights stay as the optimizer saw them; cuDNN converts them).
        enc.channels_last = v.get("channels_last", False)
        enc.input_scale = v.get("img_scale", 1.0)
        c.trainer.amp = v.get("amp", "none")
        c.trainer.render_views_per_call = v.get("render", 1)
        c.trainer.low_res_until = 10**9 if v.get("low_res") else 0
        c.input.image_encoder_every = v.get("every_img", 1)
        c.backbone.update_every = v.get("every_uto", 1)
        c.input.image_encoder_freeze_steps = 10**9 if v.get("img_frozen") else 1000
        c.backbone.freeze_steps = 10**9 if v.get("uto_frozen") else 1000

    def grads(batch):
        """Gradient of one micro-batch (fixed seed, no random background), flattened."""
        bk = trainer.cfg.trainer.random_bkgd
        trainer.cfg.trainer.random_bkgd = False
        torch.manual_seed(0); random.seed(0); np.random.seed(0)
        trainer.step = STEP0
        trainer._times, trainer._t_last = {}, time.perf_counter()
        trainer._set_encoder_frozen(); trainer._set_image_encoder_frozen()
        trainer.optimizer.zero_grad(set_to_none=True)
        part = trainer._forward_backward(batch, 1.0, log_image=False)
        trainer.cfg.trainer.random_bkgd = bk
        g = {n: p.grad.detach().float().flatten().clone() for n, p in trainer.model.named_parameters() if p.grad is not None}
        trainer.optimizer.zero_grad(set_to_none=True)
        return g, part["loss"]

    names = args.variants.split(",") if args.variants else list(VARIANTS)
    state0 = {k: v.detach().clone() for k, v in trainer.model.state_dict().items()}
    opt0 = None
    rows, g_ref = [], None
    for name in names:
        v = VARIANTS[name]
        row = dict(variant=name, settings=v)
        try:
            # Same weights for every variant (the timed steps update them).
            trainer.model.load_state_dict(state0)
            apply(v)
            torch.cuda.empty_cache()
            g, loss = grads(fixed[0][0])
            if g_ref is None:
                g_ref, row["grad_cos"], row["grad_rel"] = g, 1.0, 0.0
            else:
                keys = [k for k in g_ref if k in g]
                a, b = torch.cat([g_ref[k] for k in keys]), torch.cat([g[k] for k in keys])
                row["grad_cos"] = float(torch.nn.functional.cosine_similarity(a, b, dim=0))
                row["grad_rel"] = float((a - b).norm() / a.norm())
                row["grad_params"] = f"{len(keys)}/{len(g_ref)}"
            row["loss"] = loss
            del g
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            trainer.step = STEP0
            trainer.train_step(fixed[0])   # warm-up (cudnn / compile / allocator)
            times, secs, mem = [], {}, 0.0
            for i, batches in enumerate(fixed):   # 4 steps: every-2 / every-4 variants see their mix
                trainer.step = STEP0 + 2 + i   # even / odd steps alternate (encoder update_every)
                torch.cuda.synchronize(); t0 = time.perf_counter()
                m = trainer.train_step(batches)
                torch.cuda.synchronize(); times.append(time.perf_counter() - t0)
                for k, x in m.items():
                    if k.startswith("t_"):
                        secs[k[2:]] = secs.get(k[2:], 0.0) + x / len(fixed)
                mem = max(mem, m["mem_reserved_gib"])
            row.update(step_time=float(np.mean(times)), step_min=float(np.min(times)), mem_reserved_gib=mem,
                       sections={k: round(x, 3) for k, x in secs.items()})
        except torch.OutOfMemoryError as e:
            row["error"] = "OOM: " + str(e).splitlines()[0][:120]
            trainer.optimizer.zero_grad(set_to_none=True)
        except Exception as e:   # a variant that fails must not stop the others
            row["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            trainer.optimizer.zero_grad(set_to_none=True)
        rows.append(row)
        print("RESULT " + json.dumps(row), flush=True)

    base = next((r for r in rows if r["variant"] == "baseline" and "step_time" in r), None)
    print(f"\n{'variant':20s} {'step s':>7s} {'speedup':>7s} {'mem GiB':>7s} {'grad cos':>9s} {'grad rel':>9s}  sections (s)")
    for r in rows:
        if "error" in r:
            print(f"{r['variant']:20s} {r['error']}")
            continue
        sp = f"{base['step_time'] / r['step_time']:.2f}x" if base else ""
        print(f"{r['variant']:20s} {r['step_time']:7.2f} {sp:>7s} {r['mem_reserved_gib']:7.1f} "
              f"{r['grad_cos']:9.5f} {r['grad_rel']:9.2e}  {r['sections']}")
    if args.out:
        json.dump(rows, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
