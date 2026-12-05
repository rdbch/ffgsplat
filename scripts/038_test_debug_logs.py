"""Checks of the 038 debug monitors (`trainer.log_debug_grads`), with a checkpoint's config:
the same micro-batch with the monitors off and on gives bit-identical parameter gradients and loss
(autograd.grad to the render must not touch `.grad`); with them on, the `lossgrad/*` and
`fullres/*` keys are present and finite.

    python scripts/038_test_debug_logs.py --config_from <ckpt> [key=value ...]
"""
import argparse
import math

import torch
from omegaconf import OmegaConf

from core.trainer_dl3dv import DL3DVTrainConfig, TrainerDL3DV


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config_from", required=True)
    ap.add_argument("--max_points", type=int, default=0, help="subsample the batch's points (memory; 0 = all)")
    args, overrides = ap.parse_known_args()
    saved = torch.load(args.config_from, map_location="cpu", weights_only=False)["config"]
    cfg = OmegaConf.merge(OmegaConf.structured(DL3DVTrainConfig), saved, OmegaConf.from_dotlist(overrides))
    cfg.wandb.mode = "disabled"
    cfg.data.train_num_workers = 0
    cfg.dl3dv.points_in_workers = False
    cfg.trainer.output_dir = "results/_debug_logs_test"
    cfg.trainer.random_bkgd = False
    cfg.augment_image.enabled = False
    t = TrainerDL3DV(cfg)
    t.build_dataloaders(); t.build_model(); t.build_optimizer(); t.model.train()
    torch.manual_seed(0)
    b = next(t._train_batches())
    scene = t.scenes[int(b["scene"][0])]
    b["means"], b["feat"], b["pos_radius"], b["cull_keep_frac"] = t._train_points(scene, b)
    b["utonia_scale"] = getattr(scene, "utonia_scale", 1.0)
    if args.max_points and len(b["means"]) > args.max_points:
        idx = torch.randperm(len(b["means"]), generator=torch.Generator().manual_seed(0))[:args.max_points]
        b["means"], b["feat"] = b["means"][idx], b["feat"][idx]
        print(f"points subsampled to {args.max_points}")
    t.step = 2000    # a log step, encoders trainable
    t._set_encoder_frozen(); t._set_image_encoder_frozen()
    ok = True

    def run(debug):
        cfg.trainer.log_debug_grads = debug
        t.optimizer.zero_grad(set_to_none=True)
        torch.manual_seed(1)
        part = t._forward_backward(b, 1.0, log_image=True)
        grads = {n: p.grad.clone() for n, p in t.model.named_parameters() if p.grad is not None}
        return part, grads, (t._fullres_stats() if debug else {})

    def diff(ga, gb):
        rel = [((ga[k] - gb[k]).norm() / ga[k].norm().clamp_min(1e-30)).item() for k in ga if k in gb]
        return ga.keys() == gb.keys(), max(rel, default=0.0)

    # gsplat's backward uses atomics, so two identical runs may differ in the last bits: the
    # monitors-on difference is compared with the off / off difference.
    p0, g0, _ = run(False)
    p0b, g0b, _ = run(False)
    p1, g1, st = run(True)
    _, noise = diff(g0, g0b)
    keys_same, d = diff(g0, g1)
    good = keys_same and d <= max(2.0 * noise, 1e-6)
    print(f"[{'PASS' if good else 'FAIL'}] parameter gradients unchanged by the monitors (max relative diff "
          f"{d:.2e}; off / off run-to-run {noise:.2e}; {len(g0)} tensors)"); ok &= good
    dl = abs(p0["loss"] - p1["loss"]) <= max(2.0 * abs(p0["loss"] - p0b["loss"]), 1e-6)
    print(f"[{'PASS' if dl else 'FAIL'}] loss unchanged ({p0['loss']:.6f} / {p0b['loss']:.6f} off, {p1['loss']:.6f} on)"); ok &= dl
    keys = {**{k: v for k, v in p1.items() if k.startswith("lossgrad/")}, **st}
    for k, v in sorted(keys.items()):
        print(f"    {k}: {v:.4g}")
    need = ["lossgrad/l1", "lossgrad/ssim"] + (["lossgrad/perceptual"] if cfg.trainer.perceptual_lambda > 0 else []) \
        + (["fullres/grad_norm", "fullres/gain_abs_mean", "fullres/mlp_col_stem"] if cfg.input.get("image_encoder_fullres") else [])
    fine = all(k in keys and math.isfinite(keys[k]) for k in need)
    print(f"[{'PASS' if fine else 'FAIL'}] monitors present and finite ({len(keys)} keys)"); ok &= fine
    print("ALL PASS" if ok else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
