"""Checks of the 037 image augmentation (data/image_augment.py + the trainer hooks), on the GPU,
with the config of a checkpoint (e.g. 2279's):

 1. the DL3DV scene-cache key is unchanged by `augment_image.*`;
 2. identity: zero-strength settings change nothing (colour function, reference views, loss);
 3. P / I consistency: the RGB the encoder samples at each point's uv in its (augmented)
    reference view vs the point's (augmented) RGB -- the mean error must stay what it is
    without augmentation, for the global colour draw;
 4. a training micro-batch (forward + backward) with presets A and B: finite loss / gradients;
 5. cost of the reference-view augmentation per micro-batch.

    python scripts/037_test_image_augment.py --config_from <ckpt> [key=value ...]
"""
import argparse
import time

import numpy as np
import torch
from omegaconf import OmegaConf

from core.trainer_dl3dv import DL3DVTrainConfig, TrainerDL3DV
from data import image_augment as ia


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config_from", required=True)
    ap.add_argument("--expect_key", default=None)
    args, overrides = ap.parse_known_args()
    saved = torch.load(args.config_from, map_location="cpu", weights_only=False)["config"]
    cfg = OmegaConf.merge(OmegaConf.structured(DL3DVTrainConfig), saved, OmegaConf.from_dotlist(overrides))
    cfg.wandb.mode = "disabled"
    cfg.data.train_num_workers = 0
    cfg.dl3dv.points_in_workers = False
    cfg.trainer.output_dir = "results/_aug_test"
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)

    trainer = TrainerDL3DV(cfg)
    key0 = trainer._cache_key()[0]
    cfg.augment_image.enabled = True
    cfg.augment_image.preset = "B"
    key1 = trainer._cache_key()[0]
    cfg.augment_image.enabled = False
    cfg.augment_image.preset = None
    check("cache key unchanged by augment_image", key0 == key1, f"({key0} / {key1})")
    if args.expect_key:
        check("cache key = expected", key0 == args.expect_key, f"({key0} vs {args.expect_key})")

    trainer.build_dataloaders()
    trainer.build_model()
    trainer.build_optimizer()
    trainer.load_weights(args.config_from)   # trained weights: losses / PSNRs are meaningful
    trainer.model.train()
    trainer.step = 20000
    enc = trainer.model.image_encoder
    mean, std = enc.mean.view(3), enc.std.view(3)

    it = trainer._train_batches()
    batch = next(it)
    scene = trainer.scenes[int(batch["scene"][0])]
    batch["means"], batch["feat"], batch["pos_radius"], batch["cull_keep_frac"] = trainer._train_points(scene, batch)
    batch["utonia_scale"] = getattr(scene, "utonia_scale", 1.0)
    feat = batch["feat"].to(trainer.device).float()
    feat_r, ref = trainer._split_ref(feat)
    feat_r, _ = trainer._split_scale_ref(feat_r)
    feat_r, _ = trainer._split_normals(feat_r)
    rgb = feat_r[:, :3]
    targets = np.asarray(scene.train_dataset.indices)[batch["image_id"].numpy()]
    print(f"scene {scene.name[:8]}: {len(rgb)} points, {len(batch['image_id'])} targets", flush=True)

    # --- 2. identity
    zero = OmegaConf.create(dict(enabled=True))
    p0 = ia.sample_global(zero, torch.Generator().manual_seed(0))
    x = torch.rand(10000, 3, device=trainer.device)
    check("zero-strength colour function = identity", (ia.apply_color(x, p0) - x).abs().max().item() < 1e-6)

    def sampled_rgb(aug, gen_seed=0):
        with torch.no_grad():
            f, n, info = trainer._image_features(scene, ref, exclude=targets, aug=aug,
                                                 generator=torch.Generator().manual_seed(gen_seed), return_views=True)
        has = f[:, -1] < 0.5
        s = (f[:, :3] * std + mean).clamp(0, 1)   # the encoder's RGB channels, de-normalised
        return s, has, n, info

    s_off, has, n, _ = sampled_rgb(None)
    s_zero, has_z, _, info_z = sampled_rgb(p0)
    check("zero-strength reference views identical", all(torch.equal(a, b) for a, b in zip(info_z["orig"], info_z["imgs"])))
    check("zero-strength encoder features identical", (s_zero - s_off).abs().max().item() < 1e-5)
    d0 = (s_off[has] - rgb[has]).abs().mean().item()
    print(f"    no augmentation: |sampled RGB - point RGB| = {d0:.4f} over {int(has.sum())} points, {n} views")

    # --- 3. P / I consistency
    glob_only = OmegaConf.create(dict(enabled=True, exposure_ev=0.7, wb=0.33, gamma=0.6, contrast=0.5,
                                      saturation=0.6, hue=0.04))
    for name, c in (("global colour", glob_only),):
        ds = []
        for seed in range(4):
            p = ia.sample_global(c, torch.Generator().manual_seed(100 + seed))
            s_aug, has_a, _, info = sampled_rgb(p, seed)
            rgb_aug = ia.apply_color(rgb, p)
            uv = info["uv"]
            inside = has_a & (uv.abs() < 0.98).all(dim=1)
            ds.append((s_aug[inside] - rgb_aug[inside]).abs().mean().item())
            if seed == 0:
                print(f"    {name}, draw 0: {ia.describe(p, info['vparams'])}")
        d = float(np.mean(ds))
        # The colour function is not linear, so the error changes a little; a broken remap or an
        # inconsistent draw gives errors several times larger.
        check(f"P / I consistency, {name}", d < max(1.5 * d0, d0 + 0.02), f"(|sampled - point| {d:.4f} vs {d0:.4f} without)")

    # --- 4. training micro-batch with the presets
    cfg.trainer.random_bkgd = False
    for preset in (None, "A", "B"):
        cfg.augment_image.enabled = preset is not None
        cfg.augment_image.preset = preset
        torch.manual_seed(0)
        trainer.optimizer.zero_grad(set_to_none=True)
        part = trainer._forward_backward(batch, 1.0, log_image=False)
        g = [p.grad for p in trainer.model.parameters() if p.grad is not None]
        gn = torch.sqrt(sum((x.float() ** 2).sum() for x in g)).item()
        fin = all(torch.isfinite(x).all().item() for x in g)
        check(f"micro-batch with augmentation {preset or 'off'}", np.isfinite(part["loss"]) and fin,
              f"(loss {part['loss']:.4f}, |grad| {gn:.4f}, psnr {-10 * np.log10(part['mse']):.2f})")
    trainer.optimizer.zero_grad(set_to_none=True)
    cfg.augment_image.enabled = False
    cfg.augment_image.preset = None

    # --- 5. cost of the reference-view augmentation (preset B)
    pb = ia.sample_global(OmegaConf.create(dict(enabled=True, preset="B")), torch.Generator().manual_seed(1))
    from torchvision.io import decode_jpeg
    blob, off = trainer._image_pkg(scene.name)
    vlist = torch.unique(ref[:, 0].round().long()).tolist()
    imgs = decode_jpeg([torch.from_numpy(np.array(blob[off[v]:off[v + 1]])) for v in vlist], device=trainer.device)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    vp = ia.sample_views(pb, len(imgs), *imgs[0].shape[1:])
    ia.augment_views(imgs, pb, vp)
    torch.cuda.synchronize()
    print(f"    preset B on {len(imgs)} reference views: {time.perf_counter() - t0:.3f} s")
    print("ALL PASS" if ok else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
