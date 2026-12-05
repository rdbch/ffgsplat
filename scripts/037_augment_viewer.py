"""Live viewer of the 037 image augmentation (viser, on a GPU slice): for one training
micro-batch of a scene it shows what the model gets, before / after augmentation:

  3D    the micro-batch's input points (the random subset of the scene's points), coloured by
        raw RGB / augmented RGB (P) / ConvNeXt stage-1 or stage-2 feature PCA (with / without
        augmentation) / feature change / reference view; the reference-view cameras (with
        augmented thumbnails) and the target cameras;
  2D    a reference view (I): original | augmented, its ConvNeXt stage-1 / stage-2 feature maps
        (PCA, same basis for both) and the feature change (viridis); a target view (T):
        original | augmented; the draw's parameters.

Every number comes from the trainer's own code: `_train_points` (points), `_image_features(...,
aug=...)` (reference views, uv remap, encoder), `image_augment.apply_color` (P, T), `_batch_pixels`
(targets), with the config / weights of a checkpoint. The augmentation draw is seeded (seed box).

    python scripts/037_augment_viewer.py --config_from <ckpt> [--port 8090] [--n_train 30]
    forward compute1:8090 -> http://localhost:8090
"""
import argparse
import json
import os
import threading
import time

import numpy as np
import torch
import viser
import viser.transforms as vtf
from matplotlib import colormaps
from omegaconf import OmegaConf

from core.trainer import _collate_camera_batch
from core.trainer_dl3dv import DL3DVTrainConfig, TrainerDL3DV
from data import image_augment as ia

VIRIDIS = (colormaps["viridis"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
FIELDS_GLOBAL = ["exposure_ev", "wb", "gamma", "contrast", "saturation", "hue", "gray_prob", "channel_swap_prob"]
FIELDS_VIEW = ["view_ev", "view_wb", "blur_prob", "blur_sigma", "noise_prob", "noise_sigma",
               "cutout_prob", "cutout_max_boxes", "cutout_min_frac", "cutout_max_frac", "jpeg_prob", "jpeg_quality_min"]
COLOR_MODES = ["RGB (raw)", "RGB (augmented, P)", "stage-1 PCA (no aug)", "stage-1 PCA (aug)",
               "stage-2 PCA (no aug)", "stage-2 PCA (aug)", "feature change |dF| (viridis)", "reference view"]


def viridis(x, lo=None, hi=None):
    x = np.asarray(x, dtype=np.float32)
    lo = np.percentile(x, 1) if lo is None else lo
    hi = np.percentile(x, 99) if hi is None else hi
    t = np.clip((x - lo) / max(hi - lo, 1e-8), 0, 1)
    return VIRIDIS[(t * 255).astype(np.int64)]


class PCA3:
    """3-component PCA fitted on un-augmented features, reused for augmented ones; colours are
    scaled by the fit data's 1st / 99th percentiles per component."""

    def __init__(self, x):
        x = x.float()
        sub = x[torch.randperm(len(x), device=x.device)[:200_000]]
        self.mu = sub.mean(0)
        _, _, v = torch.pca_lowrank(sub - self.mu, q=3, center=False)
        self.v = v[:, :3]
        p = (sub - self.mu) @ self.v
        self.lo, self.hi = torch.quantile(p, 0.01, dim=0), torch.quantile(p, 0.99, dim=0)

    def __call__(self, x):
        p = (x.float() - self.mu) @ self.v
        return ((p - self.lo) / (self.hi - self.lo)).clamp(0, 1)


def make_split(src, n_train, out):
    s = json.load(open(src))
    train_1k = [h for h in s["train"] if h not in set(s["eval_seen"])][-n_train:]
    split = dict(train=s["eval_seen"] + s["eval_unseen"] + train_1k, eval_seen=s["eval_seen"], eval_unseen=[],
                 environment=s["environment"], category=s.get("category", {}), seed=s.get("seed", 0))
    json.dump(split, open(out, "w"))
    groups = {**{h: "seen" for h in s["eval_seen"]}, **{h: "unseen" for h in s["eval_unseen"]},
              **{h: "1K train" for h in train_1k}}
    return split["train"], groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config_from", required=True)
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--n_train", type=int, default=30, help="DL3DV-1K training scenes to offer besides the 23 eval scenes")
    ap.add_argument("--split_src", default="data/splits/dl3dv_1k133.json")
    args, overrides = ap.parse_known_args()
    work = os.environ.get("WORK", "/projects/hpc/radub")
    split_path = f"{work}/tmp/aug_viewer_split.json"
    names, groups = make_split(args.split_src, args.n_train, split_path)

    saved = torch.load(args.config_from, map_location="cpu", weights_only=False)["config"]
    cfg = OmegaConf.merge(OmegaConf.structured(DL3DVTrainConfig), saved, OmegaConf.from_dotlist(overrides))
    cfg.wandb.mode = "disabled"
    cfg.data.train_num_workers = 0
    cfg.dl3dv.points_in_workers = False
    cfg.dl3dv.split_file = split_path
    cfg.trainer.output_dir = f"{work}/tmp/aug_viewer_out"
    trainer = TrainerDL3DV(cfg)
    trainer.build_dataloaders()
    trainer.build_model()
    trainer.load_weights(args.config_from)
    trainer.model.eval()
    trainer.step = 20000
    enc = trainer.model.image_encoder
    mean, std = enc.mean.view(3), enc.std.view(3)
    by_name = {s.name: s for s in trainer.scenes}
    try:
        clusters = trainer._view_clusters()
    except Exception:
        clusters = None
    labels = [f"{groups[n]} · {n[:8]}" for n in names]
    lock = threading.Lock()
    st = {}

    server = viser.ViserServer(host="0.0.0.0", port=args.port)
    server.scene.set_up_direction("+z")   # dl3dv.align_up=camera_ground: z up

    def home(client):
        """3D view: 2 units behind and 1 above the first target camera, looking where it looks."""
        c2w = st.get("home")
        if c2w is None:
            return
        c, fwd = c2w[:3, 3], c2w[:3, 2]
        client.camera.position = c - 2.0 * fwd + np.array([0.0, 0.0, 1.0])
        client.camera.look_at = c + 2.0 * fwd

    @server.on_client_connect
    def _(client):
        home(client)
    server.gui.configure_theme(control_width="large", control_layout="collapsible")
    gui = server.gui

    # ---------------- controls ----------------
    with gui.add_folder("Scene / micro-batch"):
        g_scene = gui.add_dropdown("scene", labels, initial_value=labels[0])
        g_nviews = gui.add_slider("target views", 1, 32, 1, 8)
        g_new = gui.add_button("new micro-batch (targets + point subset)")
        g_info = gui.add_markdown("")
    with gui.add_folder("Augmentation"):
        g_preset = gui.add_dropdown("preset", ["off", "A", "B", "custom"], initial_value="B")
        g_seed = gui.add_number("seed", 0, step=1)
        g_draw = gui.add_button("re-draw (seed + 1)")
        g_apply = gui.add_button("apply settings")
        g_desc = gui.add_markdown("")
    num = {}
    with gui.add_folder("Global: points P, ref views I, targets T", expand_by_default=False):
        for k in FIELDS_GLOBAL:
            num[k] = gui.add_number(k, 0.0, step=0.001)
    with gui.add_folder("Per reference view (I only)", expand_by_default=False):
        for k in FIELDS_VIEW:
            num[k] = gui.add_number(k, 0.0, step=0.001)
    with gui.add_folder("3D"):
        g_color = gui.add_dropdown("point colour", COLOR_MODES, initial_value=COLOR_MODES[1])
        g_npts = gui.add_slider("points shown (k)", 50, 2000, 50, 400)
        g_psize = gui.add_slider("point size", 0.001, 0.05, 0.001, 0.008)
        g_refcams = gui.add_checkbox("reference cameras", True)
        g_thumbs = gui.add_checkbox("augmented thumbnails on cameras", False)
        g_only_ref = gui.add_checkbox("only points of the selected reference view", False)
    with gui.add_folder("Reference view (I)"):
        g_ref = gui.add_slider("reference view # (wraps)", 0, 299, 1, 0)
        g_ref_desc = gui.add_markdown("")
        img_ref = gui.add_image(np.zeros((90, 320, 3), np.uint8), label="original | augmented")
        img_f1 = gui.add_image(np.zeros((90, 320, 3), np.uint8), label="stage 1 (stride 4) PCA: original | augmented")
        img_f2 = gui.add_image(np.zeros((90, 320, 3), np.uint8), label="stage 2 (stride 8) PCA: original | augmented")
        img_df = gui.add_image(np.zeros((90, 160, 3), np.uint8), label="|dF| stage 1+2 (viridis)")
    with gui.add_folder("Target view (T)"):
        g_tgt = gui.add_slider("target # (wraps)", 0, 31, 1, 0)
        img_tgt = gui.add_image(np.zeros((90, 320, 3), np.uint8), label="original | augmented")

    def set_fields(preset):
        vals = ia.resolve(OmegaConf.create(dict(enabled=True, preset=None if preset in ("off", "custom") else preset)))
        for k, h in num.items():
            h.value = float(vals[k])

    def aug_cfg():
        if g_preset.value == "off":
            return OmegaConf.create(dict(enabled=True))   # zero strength = identity (tested)
        return OmegaConf.create(dict(enabled=True, **{k: (int(h.value) if k in ("cutout_max_boxes", "jpeg_quality_min")
                                                             else float(h.value)) for k, h in num.items()}))

    # ---------------- compute ----------------
    def new_batch():
        name = names[labels.index(g_scene.value)]
        scene = by_name[name]
        si = trainer.scenes.index(scene)
        n = int(g_nviews.value)
        rng = np.random.default_rng(int(time.time() * 1e3) % 2**32)
        if clusters is not None:
            # As the trainer's cluster sampler: one view from each of n random viewpoint clusters.
            cl = clusters[si]
            pick = [int(rng.choice(cl[k])) for k in rng.permutation(len(cl))[:n]]
        else:
            pick = rng.choice(len(scene.train_dataset), n, replace=False).tolist()
        items = [scene.train_dataset[i] for i in pick]
        for it in items:
            it["scene"] = si
        batch = _collate_camera_batch(items)
        means, feat, _, keep = trainer._train_points(scene, batch)
        feat_r, ref = trainer._split_ref(feat)
        feat_r, _ = trainer._split_scale_ref(feat_r)
        feat_r, _ = trainer._split_normals(feat_r)
        targets = np.asarray(scene.train_dataset.indices)[batch["image_id"].numpy()]
        pixels = trainer._batch_pixels(batch, scene)
        st.update(scene=scene, batch=batch, means=means, rgb=feat_r[:, :3].clone(), ref=ref, targets=targets,
                  pixels=pixels, keep=keep, subset=None, pca=None)
        n_scene = len(scene.means) - scene.num_sky
        g_info.content = (f"**{groups[name]}** scene `{name[:8]}` ({scene.environment}): {len(means):,} input points "
                          f"this micro-batch = a random {min(scene.num_points, n_scene) / n_scene:.0%} of the scene's "
                          f"{n_scene:,} (then frustum cull kept {keep:.0%}); {n} target views")
        # Start the 3D view behind the first target camera, looking at the scene centre (z up).
        c2w = batch["camtoworld"][0].numpy()
        st["home"] = c2w
        for client in server.get_clients().values():
            home(client)

    def compute():
        scene, ref, targets = st["scene"], st["ref"], st["targets"]
        c = aug_cfg()
        p = ia.sample_global(c, torch.Generator().manual_seed(int(g_seed.value)))
        p0 = ia.sample_global(OmegaConf.create(dict(enabled=True)), torch.Generator().manual_seed(0))
        with torch.no_grad():
            f_off, nv, info0 = trainer._image_features(scene, ref, exclude=targets, aug=p0,
                                                       generator=torch.Generator().manual_seed(0), return_views=True)
            f_aug, _, info = trainer._image_features(scene, ref, exclude=targets, aug=p,
                                                     generator=torch.Generator().manual_seed(int(g_seed.value)),
                                                     return_views=True)
        if st.get("pca") is None:
            has = f_off[:, -1] < 0.5
            st["pca"] = (PCA3(f_off[has, 3:99]), PCA3(f_off[has, 99:291]))
        st.update(p=p, f_off=f_off, f_aug=f_aug, info=info, info0=info0, nv=nv,
                  rgb_aug=ia.apply_color(st["rgb"], p), pix_aug=ia.apply_color(st["pixels"], p))
        g_desc.content = f"draw (seed {int(g_seed.value)}): {ia.describe(p, info['vparams'])}"
        st["n_tgt"] = len(targets)

    # ---------------- drawing ----------------
    def point_colors(rows):
        mode = g_color.value
        f_off, f_aug = st["f_off"][rows], st["f_aug"][rows]
        pca1, pca2 = st["pca"]
        if mode == "RGB (raw)":
            c = st["rgb"][rows]
        elif mode == "RGB (augmented, P)":
            c = st["rgb_aug"][rows]
        elif mode.startswith("stage-1"):
            c = pca1((f_aug if "(aug)" in mode else f_off)[:, 3:99])
        elif mode.startswith("stage-2"):
            c = pca2((f_aug if "(aug)" in mode else f_off)[:, 99:291])
        elif mode.startswith("feature change"):
            return viridis((f_aug[:, 3:291] - f_off[:, 3:291]).norm(dim=1).cpu().numpy())
        else:
            slot = st["info"]["slot"][rows].cpu().numpy()
            rng = np.random.default_rng(1)
            lut = (rng.random((st["nv"] + 1, 3)) * 200 + 55).astype(np.uint8)
            return lut[np.where(slot < 0, st["nv"], slot)]
        return (c.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)

    def draw_points():
        n = len(st["means"])
        k = min(n, int(g_npts.value) * 1000)
        if g_only_ref.value:
            rows = (st["info"]["slot"] == ref_index()).nonzero().squeeze(1)
        else:
            if st.get("subset") is None or len(st["subset"]) != k:
                st["subset"] = torch.randperm(n, device=st["means"].device)[:k]
            rows = st["subset"]
        pts = st["means"][rows].float().cpu().numpy()
        server.scene.add_point_cloud("/points", pts, point_colors(rows), point_size=float(g_psize.value),
                                     point_shape="rounded")

    def cam_pose(c2w):
        c2w = np.asarray(c2w, dtype=np.float64)
        return vtf.SO3.from_matrix(c2w[:3, :3]).wxyz, c2w[:3, 3]

    def draw_cameras():
        scene, info, batch = st["scene"], st["info"], st["batch"]
        K = scene.parser.Ks_dict[scene.parser.camera_ids[0]]
        W, H = scene.parser.imsize_dict[scene.parser.camera_ids[0]] if hasattr(scene.parser, "imsize_dict") else (960, 540)
        fov, aspect = 2 * np.arctan(H / (2 * K[1, 1])), W / H
        for h in st.get("cam_handles", []):
            h.remove()
        handles = []
        if g_refcams.value:
            for i, v in enumerate(info["views"]):
                wxyz, pos = cam_pose(scene.parser.camtoworlds[v])
                sel = i == ref_index()
                img = None
                if g_thumbs.value or sel:
                    img = info["imgs"][i][:, ::6, ::6].permute(1, 2, 0).cpu().numpy()
                handles.append(server.scene.add_camera_frustum(
                    f"/ref/{i}", fov=fov, aspect=aspect, scale=0.12 if sel else 0.05, image=img,
                    color=(255, 200, 0) if sel else (120, 120, 120), format="jpeg", wxyz=wxyz, position=pos))
        for j, c2w in enumerate(batch["camtoworld"].numpy()):
            wxyz, pos = cam_pose(c2w)
            sel = j == tgt_index()
            handles.append(server.scene.add_camera_frustum(
                f"/tgt/{j}", fov=fov, aspect=aspect, scale=0.12 if sel else 0.07, color=(230, 40, 40) if sel else (150, 40, 40),
                image=(st["pix_aug"][j, ::6, ::6].cpu().numpy() * 255).astype(np.uint8) if sel else None, format="jpeg",
                wxyz=wxyz, position=pos))
        st["cam_handles"] = handles

    def fmap(img_u8):
        """Stage-1 / stage-2 maps (after the per-point LayerNorms, as the points get them)."""
        x = (img_u8.float()[None] / 255.0 - enc.mean) / enc.std
        with torch.no_grad():
            f4, f8 = enc._encode(x)
            f4 = enc.point_norms[0](f4[0].permute(1, 2, 0).float())
            f8 = enc.point_norms[1](f8[0].permute(1, 2, 0).float())
        return f4, f8

    def ref_index():
        return int(g_ref.value) % max(1, len(st["info"]["imgs"]))

    def tgt_index():
        return int(g_tgt.value) % max(1, st["n_tgt"])

    def draw_ref():
        i = ref_index()
        info = st["info"]
        a, b = info["orig"][i], info["imgs"][i]
        img_ref.image = np.concatenate([a.permute(1, 2, 0).cpu().numpy(), b.permute(1, 2, 0).cpu().numpy()], 1)
        pca1, pca2 = st["pca"]
        fa4, fa8 = fmap(a)
        fb4, fb8 = fmap(b)
        to_img = lambda x, pca: (pca(x.reshape(-1, x.shape[-1])).reshape(*x.shape[:2], 3).cpu().numpy() * 255).astype(np.uint8)
        img_f1.image = np.concatenate([to_img(fa4, pca1), to_img(fb4, pca1)], 1)
        img_f2.image = np.concatenate([to_img(fa8, pca2), to_img(fb8, pca2)], 1)
        d4 = (fb4 - fa4).norm(dim=-1)
        d8 = torch.nn.functional.interpolate((fb8 - fa8).norm(dim=-1)[None, None], size=d4.shape, mode="nearest")[0, 0]
        img_df.image = viridis((d4 + d8).cpu().numpy()).reshape(*d4.shape, 3)
        v = info["vparams"][i]
        g_ref_desc.content = (f"view {i + 1}/{len(info['imgs'])} (frame {info['views'][i]}), points referencing it: "
                              f"{int((info['slot'] == i).sum()):,} · gain {v['gain'] and ['%.2f' % x for x in v['gain']]}, "
                              f"blur {v['blur']:.2f}, noise {v['noise']:.3f}, "
                              f"cutout {len(v['cutout'])}, jpeg {v['jpeg']}")

    def draw_tgt():
        j = tgt_index()
        a = (st["pixels"][j].cpu().numpy() * 255).astype(np.uint8)
        b = (st["pix_aug"][j].cpu().numpy() * 255).astype(np.uint8)
        img_tgt.image = np.concatenate([a, b], 1)

    def redraw_all():
        draw_points(); draw_cameras(); draw_ref(); draw_tgt()

    def run(fn):
        def cb(_):
            if not lock.acquire(blocking=False):
                return
            try:
                fn()
            except Exception as e:   # keep the server alive; show the error
                g_desc.content = f"**error:** `{type(e).__name__}: {e}`"
                import traceback; traceback.print_exc()
            finally:
                lock.release()
        return cb

    def on_new():
        new_batch(); compute(); redraw_all()

    def on_aug():
        compute(); redraw_all()

    def on_preset():
        if g_preset.value != "custom":
            set_fields(g_preset.value)
        on_aug()

    def on_draw():
        g_seed.value = int(g_seed.value) + 1
        on_aug()

    g_scene.on_update(run(on_new)); g_new.on_click(run(on_new)); g_nviews.on_update(run(on_new))
    g_preset.on_update(run(on_preset)); g_apply.on_click(run(on_aug)); g_draw.on_click(run(on_draw))
    g_seed.on_update(run(on_aug))
    for h in (g_color, g_npts, g_psize, g_only_ref):
        h.on_update(run(draw_points))
    g_refcams.on_update(run(draw_cameras)); g_thumbs.on_update(run(draw_cameras))
    g_ref.on_update(run(lambda: (draw_ref(), draw_cameras(), draw_points() if g_only_ref.value else None)))
    g_tgt.on_update(run(lambda: (draw_tgt(), draw_cameras())))

    set_fields("B")
    with lock:
        new_batch(); compute(); redraw_all()
    print(f"augmentation viewer ready on port {args.port} ({len(names)} scenes)", flush=True)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
