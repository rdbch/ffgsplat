"""Checks of the 038 full-resolution stem (`input.image_encoder_fullres`), with a checkpoint's
config (e.g. 2279):

 flag off  the checkpoint loads strictly (same modules / state dict as before); scene-cache key
           unchanged (also with the flag on);
 flag on   encoder channels = config's; the stem's output is exactly 0 at init and the first 291
           per-point channels equal the flag-off encoder's (same stage weights); the stem's zero-init
           parameter (LayerNorm gain, or the last conv without the norm) gets a non-zero gradient with the stages frozen (step 0) and trainable (step 20000); its
           parameters are not in the ConvNeXt x0.1 group and every parameter is in exactly one
           optimizer group; peak memory / time of a micro-batch, off vs on, frozen vs trainable.

    python scripts/038_test_fullres.py --config_from <ckpt> [key=value ...]
"""
import argparse
import time

import numpy as np
import torch
from omegaconf import OmegaConf

from core.trainer_dl3dv import DL3DVTrainConfig, TrainerDL3DV

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)


def build(args, overrides, on):
    saved = torch.load(args.config_from, map_location="cpu", weights_only=False)["config"]
    if not on:   # the stem's settings (e.g. its width) only apply with the flag on
        overrides = [o for o in overrides if not o.startswith("input.image_encoder_fullres")]
    cfg = OmegaConf.merge(OmegaConf.structured(DL3DVTrainConfig), saved, OmegaConf.from_dotlist(overrides))
    cfg.wandb.mode = "disabled"
    cfg.data.train_num_workers = 0
    cfg.dl3dv.points_in_workers = False
    cfg.trainer.output_dir = "results/_fullres_test"
    cfg.trainer.random_bkgd = False
    cfg.input.image_encoder_fullres = on
    t = TrainerDL3DV(cfg)
    t.build_dataloaders()
    t.build_model()
    t.build_optimizer()
    t.model.train()
    return t


def micro_batch(t):
    torch.manual_seed(0)
    b = next(t._train_batches())
    scene = t.scenes[int(b["scene"][0])]
    b["means"], b["feat"], b["pos_radius"], b["cull_keep_frac"] = t._train_points(scene, b)
    b["utonia_scale"] = getattr(scene, "utonia_scale", 1.0)
    return b, scene


def run(t, batch, step):
    t.step = step
    t._set_encoder_frozen()
    t._set_image_encoder_frozen()
    t.optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    part = t._forward_backward(batch, 1.0, log_image=False)
    torch.cuda.synchronize()
    return part, time.perf_counter() - t0, torch.cuda.max_memory_allocated() / 2**30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config_from", required=True)
    ap.add_argument("--expect_key", default=None)
    args, overrides = ap.parse_known_args()

    # ---------------- flag off ----------------
    off = build(args, overrides, False)
    key_off = off._cache_key()[0]
    try:
        off.load_weights(args.config_from)   # strict load_state_dict
        check("flag off: checkpoint loads strictly", True)
    except Exception as e:
        check("flag off: checkpoint loads strictly", False, f"({type(e).__name__}: {str(e)[:200]})")
    check("flag off: no fullres module", not hasattr(off.model.image_encoder, "fullres"))
    batch, scene = micro_batch(off)
    feat = batch["feat"].to(off.device).float()
    _, ref = off._split_ref(feat)
    targets = np.asarray(scene.train_dataset.indices)[batch["image_id"].numpy()]
    with torch.no_grad():
        f_off, _ = off._image_features(scene, ref, exclude=targets)
    run(off, batch, 20000)   # warm-up (cuDNN / allocator)
    res_off = {s: run(off, batch, s) for s in (0, 20000)}
    stage_sd = {k: v.clone() for k, v in off.model.image_encoder.state_dict().items()}
    del off
    torch.cuda.empty_cache()

    # ---------------- flag on ----------------
    on = build(args, overrides, True)
    key_on = on._cache_key()[0]
    check("cache key unchanged by the fullres flag", key_on == key_off, f"({key_off} / {key_on})")
    if args.expect_key:
        check("cache key = expected", key_off == args.expect_key, f"({key_off})")
    enc = on.model.image_encoder
    n_par = sum(p.numel() for p in enc.fullres.parameters())
    check("encoder channels = config", enc.out_channels + 1 == on._image_encoder_channels(),
          f"({enc.out_channels} + 1 = {on._image_encoder_channels()}; stem {n_par} params)")
    missing, unexpected = enc.load_state_dict(stage_sd, strict=False)
    check("flag on: only the fullres keys are new", all(k.startswith("fullres.") for k in missing) and not unexpected,
          f"({len(missing)} new keys, {len(unexpected)} unexpected)")
    with torch.no_grad():
        f_on, _ = on._image_features(scene, ref, exclude=targets)
    n_old = f_off.shape[1] - 1
    check("flag on: first 291 channels = flag off", torch.equal(f_on[:, :n_old], f_off[:, :n_old]),
          f"(max |diff| {(f_on[:, :n_old] - f_off[:, :n_old]).abs().max().item():.2e})")
    new = f_on[:, n_old:-1]
    check("flag on: stem output exactly 0 at init", new.abs().max().item() == 0.0, f"({new.shape[1]} channels)")
    check("flag on: no-view flag still last", torch.equal(f_on[:, -1], f_off[:, -1]))

    # Optimizer groups.
    groups = on.optimizer.param_groups
    ids = {}
    for gi, g in enumerate(groups):
        for p in g["params"]:
            ids.setdefault(id(p), []).append(gi)
    params = list(on.model.parameters())
    bad = sum(1 for p in params if len(ids.get(id(p), [])) != 1)
    check("every parameter in exactly one optimizer group", bad == 0, f"({bad} not)")
    sg = {gi for p in enc.fullres.parameters() for gi in ids.get(id(p), [])}
    desc = {groups[gi].get("tag", gi): (groups[gi]["lr"], "muon" if groups[gi].get("use_muon") else "adamw") for gi in sg}
    check("stem parameters not in the ConvNeXt x0.1 group", all(groups[i].get("tag") != "convnext" for i in sg),
          f"(groups {desc})")

    run(on, batch, 20000)    # warm-up
    res_on = {}
    # With the norm the LayerNorm's gain starts at 0 (so it is the parameter that must get a
    # gradient at init); without it the last conv (zero-init) is.
    norm = enc.fullres.point_norm
    last = norm if norm is not None else enc.fullres.convs[-1]
    lname = "LayerNorm gain" if norm is not None else "last conv"
    first = enc.fullres.convs[0]
    for s in (0, 20000):
        part, dt, mem = run(on, batch, s)
        g, gf = last.weight.grad, first.weight.grad
        check(f"step {s} ({'stages frozen' if s == 0 else 'stages trainable'}): stem's {lname} gets a gradient",
              g is not None and g.abs().sum().item() > 0,
              f"(|grad| {0 if g is None else g.norm().item():.3e}; first conv "
              f"{'None' if gf is None else f'{gf.norm().item():.1e}'} (0 expected at init))")
        res_on[s] = (part, dt, mem)
    print("\n micro-batch (forward + backward), peak allocated memory:")
    for name, res in (("off", res_off), ("on ", res_on)):
        for s, (part, dt, mem) in res.items():
            print(f"   fullres {name} step {s:5d} ({'frozen' if s == 0 else 'trainable'}): {dt:6.2f} s, {mem:6.1f} GiB, "
                  f"loss {part['loss']:.4f}")
    print("ALL PASS" if ok else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
