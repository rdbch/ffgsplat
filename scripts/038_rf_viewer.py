"""Field-of-view explorer (038, viser, GPU slice): what one point "sees" with the current inputs,
and what it could see across the scene.

  pick a point     click it in 3D (nearest point to the ray), or a reference view + pixel
                   (snapped to the nearest point referencing that view), or "random point"
  reference view   the point's reference view with boxes for the RGB sample (1 px), a 5x5 patch,
                   ConvNeXt stage 1's theoretical receptive field (76 px) and stage 2's (224 px);
                   native-resolution crops of each
  effective RF     |d feature / d image| for the point's stage-1 / stage-2 feature (pre-LN, 8 random
                   projections), viridis, with the radii holding 50 % / 90 % of the gradient mass
  track            every view (train + eval) the point projects into, visibility by a per-view depth
                   buffer of the scene's points (1/4 resolution, 3 % tolerance); crops of the chosen
                   size around its projection, sorted by viewing angle to the reference direction
                   (green = visible train view, blue = visible eval view, red = occluded)
  colour vs angle  the point's pixel colour in every visible view vs that angle
  3D               scene points, the picked point, lines to the cameras that see it (green / blue)
                   or not (red), the reference camera (yellow)

Weights / config: a checkpoint (default in jobs/rf_viewer.slurm: the newest 036k one).
    python scripts/038_rf_viewer.py --config_from <ckpt> [--port 8091]
"""
import argparse
import io
import json
import math
import os
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F
import viser
import viser.transforms as vtf
from matplotlib import colormaps
from omegaconf import OmegaConf
from PIL import Image, ImageDraw

from core.trainer_dl3dv import DL3DVTrainConfig, TrainerDL3DV
from models.image_encoder import bilinear_gather

VIRIDIS = (colormaps["viridis"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
ZBUF_Q = 0.2   # depth-buffer quantile per 1/4-resolution cell
RF_SIZES = {"1 px (RGB)": 1, "5 x 5": 5, "stage 1 RF (76)": 76, "stage 2 RF (224)": 224}
BOX_COLORS = {1: (255, 255, 255), 5: (255, 60, 60), 76: (255, 200, 0), 224: (0, 200, 255)}


def make_split(src, n_train, out):
    s = json.load(open(src))
    train_1k = [h for h in s["train"] if h not in set(s["eval_seen"])][-n_train:]
    split = dict(train=s["eval_seen"] + s["eval_unseen"] + train_1k, eval_seen=s["eval_seen"], eval_unseen=[],
                 environment=s["environment"], category=s.get("category", {}), seed=s.get("seed", 0))
    json.dump(split, open(out, "w"))
    groups = {**{h: "seen" for h in s["eval_seen"]}, **{h: "unseen" for h in s["eval_unseen"]},
              **{h: "1K train" for h in train_1k}}
    return split["train"], groups


def crop(img, x, y, size, out=None):
    """img [H, W, 3] uint8 -> size x size crop centred on (x, y) (grey outside), resized to `out`."""
    H, W = img.shape[:2]
    half = size // 2
    c = np.full((size, size, 3), 96, np.uint8)
    x0, y0 = int(round(x)) - half, int(round(y)) - half
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(W, x0 + size), min(H, y0 + size)
    if sx1 > sx0 and sy1 > sy0:
        c[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    if out and out != size:
        c = np.asarray(Image.fromarray(c).resize((out, out), Image.NEAREST if size < out else Image.BILINEAR))
    return c


def viridis(x, lo=None, hi=None):
    lo = np.percentile(x, 1) if lo is None else lo
    hi = np.percentile(x, 99.5) if hi is None else hi
    t = np.clip((x - lo) / max(hi - lo, 1e-12), 0, 1)
    return VIRIDIS[(t * 255).astype(np.int64)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config_from", required=True)
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--n_train", type=int, default=30)
    ap.add_argument("--split_src", default="data/splits/dl3dv_1k133.json")
    args, overrides = ap.parse_known_args()
    work = os.environ.get("WORK", "/projects/hpc/radub")
    split_path = f"{work}/tmp/rf_viewer_split.json"
    names, groups = make_split(args.split_src, args.n_train, split_path)
    saved = torch.load(args.config_from, map_location="cpu", weights_only=False)["config"]
    cfg = OmegaConf.merge(OmegaConf.structured(DL3DVTrainConfig), saved, OmegaConf.from_dotlist(overrides))
    cfg.wandb.mode = "disabled"
    cfg.data.train_num_workers = 0
    cfg.dl3dv.points_in_workers = False
    cfg.dl3dv.split_file = split_path
    cfg.trainer.output_dir = f"{work}/tmp/rf_viewer_out"
    trainer = TrainerDL3DV(cfg)
    trainer.build_dataloaders()
    trainer.build_model()
    trainer.load_weights(args.config_from)
    trainer.model.eval()
    enc = trainer.model.image_encoder
    dev = trainer.device
    by_name = {s.name: s for s in trainer.scenes}
    labels = [f"{groups[n]} · {n[:8]}" for n in names]
    lock = threading.Lock()
    st = {}

    server = viser.ViserServer(host="0.0.0.0", port=args.port)
    server.scene.set_up_direction("+z")
    server.gui.configure_theme(control_width="large", control_layout="collapsible")
    gui = server.gui
    with gui.add_folder("Scene / point"):
        g_scene = gui.add_dropdown("scene", labels, initial_value=labels[0])
        g_rand = gui.add_button("random point")
        g_view = gui.add_slider("reference view #", 0, 999, 1, 0)
        g_u = gui.add_slider("pixel x", 0, 959, 1, 480)
        g_v = gui.add_slider("pixel y", 0, 539, 1, 270)
        g_snap = gui.add_button("pick nearest point to this pixel")
        gui.add_markdown("Or **click a point in the 3D view**.")
        g_info = gui.add_markdown("")
    with gui.add_folder("Track"):
        g_size = gui.add_dropdown("crop = receptive field", list(RF_SIZES), initial_value="stage 1 RF (76)")
        g_ntrack = gui.add_slider("views shown", 4, 48, 4, 16)
        g_occl = gui.add_checkbox("show occluded views", True)
        g_tol = gui.add_slider("depth tolerance (%)", 0.5, 10.0, 0.5, 3.0)
    with gui.add_folder("3D"):
        g_npts = gui.add_slider("points shown (k)", 50, 1500, 50, 300)
        g_psize = gui.add_slider("point size", 0.001, 0.03, 0.001, 0.006)
    with gui.add_folder("Reference view: receptive fields"):
        img_ref = gui.add_image(np.zeros((54, 96, 3), np.uint8),
                                label="boxes: white 1 px · red 5x5 · yellow 76 (stage 1) · cyan 224 (stage 2)")
        img_crops = gui.add_image(np.zeros((40, 160, 3), np.uint8), label="native crops: 5x5 | 76 | 224 (enlarged to the same height)")
        img_erf = gui.add_image(np.zeros((40, 160, 3), np.uint8), label="effective RF |dF/dI|, 320 px window: stage 1 | stage 2")
        g_erf = gui.add_markdown("")
    with gui.add_folder("Track: the point in other views"):
        img_track = gui.add_image(np.zeros((40, 160, 3), np.uint8), label="sorted by angle to the reference direction")
        img_plot = gui.add_image(np.zeros((40, 160, 3), np.uint8), label="pixel colour vs viewing angle")

    # ---------------- scene ----------------
    def load_scene():
        name = names[labels.index(g_scene.value)]
        scene = by_name[name]
        feat = scene.feat.to(dev).float()
        feat, ref = trainer._split_ref(feat)
        n_scene = len(scene.means) - scene.num_sky
        means = scene.means[:n_scene].to(dev).float()
        p = scene.parser
        cid = p.camera_ids[0]
        K = torch.as_tensor(p.Ks_dict[cid], dtype=torch.float32, device=dev)
        W, H = p.imsize_dict[cid]
        c2w = torch.as_tensor(np.asarray(p.camtoworlds), dtype=torch.float32, device=dev)
        w2c = torch.linalg.inv(c2w)
        train_idx = set(np.asarray(scene.train_dataset.indices).tolist())
        # Per-view depth buffers of the scene's points at 1/4 resolution: a robust surface depth per
        # cell = the ZBUF_Q quantile of the points' camera depths in it (the minimum is dominated by
        # stray points in front: with it nothing, not even the reference view, passed the test).
        h4, w4 = H // 4, W // 4
        zbufs = torch.full((len(c2w), h4 * w4), float("inf"), device=dev)
        for v in range(len(c2w)):
            pc = means @ w2c[v, :3, :3].T + w2c[v, :3, 3]
            z = pc[:, 2]
            ok = z > 1e-3
            x = (K[0, 0] * pc[:, 0] / z + K[0, 2]) / 4
            y = (K[1, 1] * pc[:, 1] / z + K[1, 2]) / 4
            ok &= (x >= 0) & (x < w4) & (y >= 0) & (y < h4)
            cell, zz = y[ok].long() * w4 + x[ok].long(), z[ok]
            o = torch.argsort(zz)
            cell, zz = cell[o], zz[o]
            o = torch.argsort(cell, stable=True)          # by cell, depth ascending within a cell
            cell, zz = cell[o], zz[o]
            cnt = torch.bincount(cell, minlength=h4 * w4)
            start = torch.cumsum(cnt, 0) - cnt
            has = cnt > 0
            k = start[has] + (ZBUF_Q * (cnt[has] - 1).float()).floor().long()
            zbufs[v, has] = zz[k]
        blob, off = trainer._image_pkg(name)
        st.update(name=name, scene=scene, means=means, ref=ref[:n_scene], K=K, W=W, H=H, c2w=c2w, w2c=w2c,
                  train_idx=train_idx, zbufs=zbufs, h4=h4, w4=w4, blob=blob, off=off, imgs={}, sub=None)
        g_view.value = int(ref[0, 0].item())

    def image(v):
        from torchvision.io import decode_jpeg
        if v not in st["imgs"]:
            if len(st["imgs"]) > 64:
                st["imgs"].clear()
            d = torch.from_numpy(np.array(st["blob"][st["off"][v]:st["off"][v + 1]]))
            st["imgs"][v] = decode_jpeg(d, device=dev)
        return st["imgs"][v]

    # ---------------- point ----------------
    def uv_to_px(uv):
        return ((uv[..., 0] + 1) * 0.5 * st["W"] - 0.5, (uv[..., 1] + 1) * 0.5 * st["H"] - 0.5)

    def select(i):
        st["sel"] = int(i)
        compute_point()
        draw_all()

    def pick_pixel():
        ref = st["ref"]
        v = int(g_view.value)
        rows = (ref[:, 0].round().long() == v).nonzero().squeeze(1)
        if rows.numel() == 0:
            g_info.content = f"no point has view {v} as reference; pick another view"
            return
        x, y = uv_to_px(ref[rows, 1:3])
        d = (x - float(g_u.value)) ** 2 + (y - float(g_v.value)) ** 2
        select(rows[torch.argmin(d)])

    def project(p, views):
        pc = (st["w2c"][views, :3, :3] @ p) + st["w2c"][views, :3, 3]
        z = pc[:, 2]
        K = st["K"]
        x = K[0, 0] * pc[:, 0] / z + K[0, 2]
        y = K[1, 1] * pc[:, 1] / z + K[1, 2]
        return x, y, z

    def compute_point():
        i = st["sel"]
        p = st["means"][i]
        r = int(st["ref"][i, 0].round().item())
        xr, yr = uv_to_px(st["ref"][i, 1:3])
        V = len(st["c2w"])
        views = torch.arange(V, device=dev)
        x, y, z = project(p, views)
        W, H = st["W"], st["H"]
        inside = (z > 1e-3) & (x >= 0) & (x < W) & (y >= 0) & (y < H)
        cell = (y.clamp(0, H - 1) / 4).long().clamp(max=st["h4"] - 1) * st["w4"] + (x.clamp(0, W - 1) / 4).long().clamp(max=st["w4"] - 1)
        zb = st["zbufs"][views, cell]
        visible = inside & (z <= zb * (1 + float(g_tol.value) / 100) + 1e-4)
        visible[r] = True   # its own reference view, by construction
        centers = st["c2w"][:, :3, 3]
        dirs = F.normalize(centers - p, dim=1)
        ang = torch.rad2deg(torch.acos((dirs @ dirs[r]).clamp(-1, 1)))
        st.update(r=r, xr=float(xr), yr=float(yr), proj=(x, y, z), inside=inside, visible=visible, ang=ang, p=p)
        n_in, n_vis = int(inside.sum()), int(visible.sum())
        n_tr = sum(1 for v in visible.nonzero().squeeze(1).tolist() if v in st["train_idx"])
        va = ang[visible]
        g_info.content = (f"point {i:,} of {len(st['means']):,} · reference view {r} at ({xr:.0f}, {yr:.0f}) px, depth "
                          f"{float(z[r]):.2f} · projects into {n_in} of {V} views, **visible in {n_vis}** "
                          f"({n_tr} train, {n_vis - n_tr} eval) · angles to the reference direction "
                          f"{float(va.min()):.0f}–{float(va.max()):.0f} deg (median {float(va.median()):.0f})")

    # ---------------- 2D panels ----------------
    def draw_ref():
        r, xr, yr = st["r"], st["xr"], st["yr"]
        img = image(r).permute(1, 2, 0).cpu().numpy()
        pil = Image.fromarray(img.copy())
        d = ImageDraw.Draw(pil)
        for s, col in BOX_COLORS.items():
            h = max(1, s) / 2
            d.rectangle([xr - h, yr - h, xr + h, yr + h], outline=col, width=2 if s > 5 else 1)
        img_ref.image = np.asarray(pil)
        hgt = 224
        parts = [crop(img, xr, yr, 5, hgt), crop(img, xr, yr, 76, hgt), crop(img, xr, yr, 224, hgt)]
        sep = np.full((hgt, 6, 3), 255, np.uint8)
        img_crops.image = np.concatenate([parts[0], sep, parts[1], sep, parts[2]], 1)
        # Effective receptive field: |d (w . f) / d image| summed over 8 random unit projections w.
        x = ((image(r).float()[None] / 255.0 - enc.mean) / enc.std).detach().requires_grad_(True)
        uv = st["ref"][st["sel"], 1:3][None]
        slot = torch.zeros(1, dtype=torch.long, device=dev)
        f4, f8 = enc._encode(x)
        g = torch.Generator(device="cpu").manual_seed(0)
        maps, radii = [], []
        for fm in (f4, f8):
            fv = bilinear_gather(fm, slot, uv)[0]
            acc = torch.zeros_like(x[0, 0])
            for _ in range(8):
                w = F.normalize(torch.randn(fv.shape[0], generator=g), dim=0).to(dev)
                (gx,) = torch.autograd.grad((fv * w).sum(), x, retain_graph=True)
                acc += gx[0].abs().sum(0)
            a = acc.detach()
            yy, xx = torch.meshgrid(torch.arange(a.shape[0], device=dev), torch.arange(a.shape[1], device=dev), indexing="ij")
            rad = torch.maximum((xx - xr).abs(), (yy - yr).abs()).flatten()     # square "radius" (Chebyshev)
            o = torch.argsort(rad)
            cum = torch.cumsum(a.flatten()[o], 0) / a.sum()
            radii.append([float(rad[o][torch.searchsorted(cum, torch.tensor(q, device=dev))]) for q in (0.5, 0.9)])
            m = a.cpu().numpy()
            maps.append(crop(viridis(np.log10(m + m.max() * 1e-6), np.log10(m.max()) - 4, np.log10(m.max()))
                             .reshape(*m.shape, 3), xr, yr, 320, 320))
        img_erf.image = np.concatenate([maps[0], np.full((320, 6, 3), 255, np.uint8), maps[1]], 1)
        g_erf.content = (f"effective RF (half-width of the square holding 50 % / 90 % of |dF/dI|): stage 1 "
                         f"**{2 * radii[0][0] + 1:.0f} / {2 * radii[0][1] + 1:.0f} px**, stage 2 "
                         f"**{2 * radii[1][0] + 1:.0f} / {2 * radii[1][1] + 1:.0f} px** (theoretical 76 / 224); "
                         f"log scale, 4 decades")

    def draw_track():
        x, y, z = st["proj"]
        vis, ins, ang = st["visible"], st["inside"], st["ang"]
        r = st["r"]
        cand = (ins if g_occl.value else vis).clone()
        cand[r] = False
        idx = cand.nonzero().squeeze(1)
        if idx.numel() == 0:
            img_track.image = np.zeros((40, 160, 3), np.uint8)
            return
        idx = idx[torch.argsort(ang[idx])]
        n = int(g_ntrack.value)
        if idx.numel() > n:   # spread over the angle range
            idx = idx[torch.linspace(0, idx.numel() - 1, n).round().long()]
        size = RF_SIZES[g_size.value]
        tile = 128
        tiles = [(r, True)] + [(int(v), bool(vis[v])) for v in idx.tolist()]
        cols = 8
        rows_n = math.ceil(len(tiles) / cols)
        canvas = np.full((rows_n * (tile + 22), cols * (tile + 6), 3), 255, np.uint8)
        for k, (v, ok) in enumerate(tiles):
            img = image(v).permute(1, 2, 0).cpu().numpy()
            xv, yv = (st["xr"], st["yr"]) if v == r else (float(x[v]), float(y[v]))
            c = crop(img, xv, yv, max(size, 3), tile)
            col = (255, 200, 0) if v == r else ((0, 170, 0) if ok and v in st["train_idx"] else (40, 90, 255) if ok else (220, 30, 30))
            pil = Image.fromarray(c)
            ImageDraw.Draw(pil).rectangle([0, 0, tile - 1, tile - 1], outline=col, width=4)
            rr, cc = divmod(k, cols)
            y0, x0 = rr * (tile + 22), cc * (tile + 6)
            canvas[y0:y0 + tile, x0:x0 + tile] = np.asarray(pil)
            lab = Image.fromarray(canvas[y0 + tile:y0 + tile + 22, x0:x0 + tile].copy())
            ImageDraw.Draw(lab).text((2, 4), "ref" if v == r else f"v{v} {float(ang[v]):.0f}°", fill=(0, 0, 0))
            canvas[y0 + tile:y0 + tile + 22, x0:x0 + tile] = np.asarray(lab)
        img_track.image = canvas

    def draw_plot():
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        x, y, _ = st["proj"]
        vis, ang = st["visible"].clone(), st["ang"]
        idx = vis.nonzero().squeeze(1).tolist()
        cols, angs, kinds = [], [], []
        for v in idx:
            img = image(v).float()[None] / 255.0
            xv, yv = (st["xr"], st["yr"]) if v == st["r"] else (float(x[v]), float(y[v]))
            uv = torch.tensor([[(xv + 0.5) / st["W"] * 2 - 1, (yv + 0.5) / st["H"] * 2 - 1]], device=dev)
            c = F.grid_sample(img, uv[None, None], align_corners=False)[0, :, 0, 0].cpu().numpy()
            cols.append(c); angs.append(float(ang[v])); kinds.append("ref" if v == st["r"] else ("train" if v in st["train_idx"] else "eval"))
        cols, angs = np.array(cols), np.array(angs)
        fig, ax = plt.subplots(figsize=(6.4, 2.6), dpi=100)
        for ch, cc in enumerate(("tab:red", "tab:green", "tab:blue")):
            ax.scatter(angs, cols[:, ch], s=10, c=cc, alpha=0.8)
        lum = cols @ np.array([0.299, 0.587, 0.114])
        ax.scatter(angs, lum, s=14, c="k", marker="x", label="luma")
        k = np.array(kinds)
        if (k == "eval").any():
            ax.scatter(angs[k == "eval"], lum[k == "eval"], s=60, facecolors="none", edgecolors="tab:blue", label="eval views")
        ax.axvline(0, color="orange", lw=1)
        ax.set_xlabel("angle to the reference viewing direction (deg)"); ax.set_ylabel("pixel value")
        ax.set_ylim(0, 1); ax.legend(loc="upper right", fontsize=7); ax.grid(alpha=0.3)
        ax.set_title(f"{len(idx)} visible views · luma range {lum.min():.2f}–{lum.max():.2f}", fontsize=9)
        fig.tight_layout()
        buf = io.BytesIO(); fig.savefig(buf, format="png"); plt.close(fig)
        img_plot.image = np.asarray(Image.open(buf).convert("RGB"))

    # ---------------- 3D ----------------
    def cam_pose(c2w):
        c2w = np.asarray(c2w, dtype=np.float64)
        return vtf.SO3.from_matrix(c2w[:3, :3]).wxyz, c2w[:3, 3]

    def draw_points():
        n = len(st["means"])
        k = min(n, int(g_npts.value) * 1000)
        if st.get("sub") is None or len(st["sub"]) != k:
            st["sub"] = torch.randperm(n, device=dev)[:k]
        rows = st["sub"]
        feat = st["scene"].feat[rows.cpu()][:, :3].float().numpy()
        server.scene.add_point_cloud("/points", st["means"][rows].cpu().numpy(), (np.clip(feat, 0, 1) * 255).astype(np.uint8),
                                     point_size=float(g_psize.value), point_shape="rounded")

    def draw_3d_point():
        p = st["p"].cpu().numpy()
        vis, ins = st["visible"].cpu().numpy(), st["inside"].cpu().numpy()
        centers = st["c2w"][:, :3, 3].cpu().numpy()
        server.scene.add_icosphere("/sel", radius=0.03, color=(255, 0, 255), position=p)
        seg, col = [], []
        for v in range(len(centers)):
            if v == st["r"] or not ins[v] or (not vis[v] and not g_occl.value):
                continue
            seg.append([p, centers[v]])
            col.append([[0, 170, 0]] * 2 if vis[v] and v in st["train_idx"] else [[40, 90, 255]] * 2 if vis[v] else [[220, 30, 30]] * 2)
        if seg:
            server.scene.add_line_segments("/track", np.array(seg, np.float32), np.array(col, np.uint8), thickness=0.004)
        K = st["K"].cpu().numpy()
        fov, aspect = 2 * np.arctan(st["H"] / (2 * K[1, 1])), st["W"] / st["H"]
        wxyz, pos = cam_pose(st["c2w"][st["r"]].cpu().numpy())
        server.scene.add_camera_frustum("/ref_cam", fov=fov, aspect=aspect, scale=0.15, color=(255, 200, 0),
                                        image=image(st["r"]).permute(1, 2, 0).cpu().numpy()[::4, ::4], format="jpeg",
                                        wxyz=wxyz, position=pos)

    def draw_all():
        draw_ref(); draw_track(); draw_plot(); draw_3d_point()

    # ---------------- events ----------------
    def run(fn):
        def cb(*_):
            if not lock.acquire(blocking=False):
                return
            try:
                fn()
            except Exception as e:
                g_info.content = f"**error:** `{type(e).__name__}: {e}`"
                import traceback; traceback.print_exc()
            finally:
                lock.release()
        return cb

    def on_scene():
        load_scene(); draw_points(); on_random()

    def on_random():
        select(torch.randint(len(st["means"]), ()).item())

    @server.scene.on_click()
    def _(event):
        def pick():
            o = torch.tensor(event.ray_origin, dtype=torch.float32, device=dev)
            d = F.normalize(torch.tensor(event.ray_direction, dtype=torch.float32, device=dev), dim=0)
            pts = st["means"]
            t = (pts - o) @ d
            dist = (pts - o - t[:, None] * d).norm(dim=1)
            ok = (t > 0) & (dist < 0.02 * t.clamp(min=1.0))
            i = torch.nonzero(ok).squeeze(1)
            i = i[torch.argmin(t[i])] if i.numel() else torch.argmin(dist + 1e6 * (t <= 0))
            select(i)
        run(pick)()

    g_scene.on_update(run(on_scene)); g_rand.on_click(run(on_random)); g_snap.on_click(run(pick_pixel))
    g_size.on_update(run(draw_track)); g_ntrack.on_update(run(draw_track))
    g_occl.on_update(run(lambda: (draw_track(), draw_3d_point())))
    g_tol.on_update(run(lambda: (compute_point(), draw_all())))
    g_npts.on_update(run(draw_points)); g_psize.on_update(run(draw_points))

    @server.on_client_connect
    def _(client):
        if "p" in st:
            r = st["r"]
            c2w = st["c2w"][r].cpu().numpy()
            client.camera.position = c2w[:3, 3] - 1.5 * c2w[:3, 2] + np.array([0.0, 0.0, 0.8])
            client.camera.look_at = st["p"].cpu().numpy()

    with lock:
        load_scene(); draw_points()
        torch.manual_seed(0)
        select(torch.randint(len(st["means"]), ()).item())
    print(f"field-of-view viewer ready on port {args.port} ({len(names)} scenes)", flush=True)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
