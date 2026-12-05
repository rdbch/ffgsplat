"""(041) Checks of the spatial neck (Utonia blocks), the fusion's state mode, the frame6 rotation and
the model with `head.neck=utonia` (modules only, random inputs, no data, no training).

    python scripts/041_check_neck.py            # small sizes (GPU: flash attention; CPU: SDPA fallback)
    python scripts/041_check_neck.py --bench    # + neck time / peak memory at 1.13 M points (GPU)

Needs the container (spconv, torch_scatter, flash_attn) and the Utonia repo.
Checks:
  neck    width rule (d / heads multiple of 6); shapes; finite; gradients reach every parameter; checkpoint
          on / off give the same output and gradients; points of one voxel get the same update; the G stages
          carry information across the scene;
  fusion  state mode: [N, d]; no-view rows = h0 + noview exactly; drop_image; chunks + checkpoint vs one pass;
  frame6  unit quaternions; third axis = the input normal at zero output; e_z for missing normals; R is a
          rotation for random outputs; finite gradients;
  model   flag off = the pre-041 model (state dict and outputs identical for the same seed); flag on: output
          shapes, Gaussians start at the input cloud (zero offsets, scale = reference scale, colour = rgb,
          shN = 0, frame = normal), gradients reach the neck / fusion / heads, both stream ablations run.
"""
import argparse
import importlib.util
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.image_fusion import LevelCrossAttention  # noqa: E402
from models.point_model import LitePtGSModel, Point, frame6_to_quat  # noqa: E402
from models.spatial_neck import UtoniaNeck  # noqa: E402

REPO = "/projects/hpc/radub/GitHub/Utonia"
CKPT_DIR = "/projects/hpc/radub/.cache/utonia/ckpt"
LEVELS = [32, 64, 96, 192, 256, 256]
C0 = 0.28209479177387814


def ok(cond, msg):
    print(("OK   " if cond else "FAIL ") + msg)
    if not cond:
        ok.failed = True


ok.failed = False


def cube_shell(n, side, g, dev, noise=0.002):
    """n points on the 6 faces of a cube (surfaces, like a scene), + a little noise."""
    face = torch.randint(0, 6, (n,), generator=g)
    uv = torch.rand(n, 2, generator=g) * side - side / 2
    w = (face % 2).float() * side - side / 2
    p = torch.empty(n, 3)
    for a in range(3):
        m = (face // 2) == a
        o = [i for i in range(3) if i != a]
        p[m, a], p[m, o[0]], p[m, o[1]] = w[m], uv[m, 0], uv[m, 1]
    return (p + noise * torch.randn(n, 3, generator=g)).to(dev)


def quat_to_rotmat(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], dim=-1).view(-1, 3, 3)


def grads(module):
    return {k: p.grad.clone() for k, p in module.named_parameters() if p.grad is not None}


def close(a, b, atol, rtol=1e-3):
    return all(torch.allclose(a[k], b[k], atol=atol, rtol=rtol) for k in a) and a.keys() == b.keys()


def check_neck(dev, flash, g):
    print("---- neck ----")
    try:
        UtoniaNeck(256, REPO, heads=8, enable_flash=flash)
        ok(False, "width 256 / 8 heads is rejected (head dim 32 is not a multiple of 6)")
    except ValueError:
        ok(True, "width 256 / 8 heads is rejected (head dim 32 is not a multiple of 6)")
    d, n = 288, 40_000
    torch.manual_seed(0)
    neck = UtoniaNeck(d, REPO, patch_size=256, global_stride=8, enable_flash=flash).to(dev)
    n_all = sum(p.numel() for p in neck.parameters())
    n_conv = sum(p.numel() for p in neck.parameters() if p.ndim == 5)
    n_lin = sum(p.numel() for p in neck.parameters() if p.ndim == 2)
    print(f"     neck (defaults, d {d}): {n_all / 1e6:.2f}M params = sparse-conv kernels {n_conv / 1e6:.2f}M + "
          f"Linear weights {n_lin / 1e6:.2f}M + biases / norms {(n_all - n_conv - n_lin) / 1e6:.3f}M")
    xyz = cube_shell(n, 1.2, g, dev)
    xyz = torch.cat([xyz, xyz[:2000] + 1e-4])            # near-duplicates: points sharing a voxel
    h = torch.randn(xyz.shape[0], d, generator=g).to(dev).requires_grad_(True)
    w = torch.randn(xyz.shape[0], d, generator=g).to(dev)

    torch.manual_seed(1)
    out = neck(h, xyz)
    ok(out.shape == h.shape and bool(torch.isfinite(out).all()),
       f"output {tuple(out.shape)}, finite; {neck.last_num_voxels} voxels, {neck.last_num_tokens} tokens")
    (out * w).sum().backward()
    missing = [k for k, p in neck.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0]
    ok(not missing, f"gradients reach every neck parameter ({len(list(neck.parameters()))} tensors)"
       + (f"; none for {missing[:6]}" if missing else ""))
    g_ck, gh_ck = grads(neck), h.grad.clone()
    neck.zero_grad()
    h.grad = None
    neck.grad_checkpoint = False
    torch.manual_seed(1)                                  # same shuffled serialization orders
    out2 = neck(h, xyz)
    (out2 * w).sum().backward()
    d_out = float((out - out2).abs().max())
    ok(d_out < 2e-2 and close(g_ck, grads(neck), atol=2e-2, rtol=5e-2)
       and torch.allclose(gh_ck, h.grad, atol=2e-2, rtol=5e-2),
       f"checkpoint on / off: same output (max |diff| {d_out:.2e}) and gradients")
    neck.grad_checkpoint = True

    # Points of one voxel get the same update.
    grid = torch.floor((xyz - xyz.min(0).values) / neck.grid_size).long()
    _, inv, cnt = torch.unique(grid, dim=0, return_inverse=True, return_counts=True)
    upd = (out - h).detach()
    mean = torch.zeros(cnt.numel(), d, device=dev).index_add_(0, inv, upd) / cnt[:, None]
    shared = cnt[inv] > 1
    dev_max = float((upd - mean[inv])[shared].abs().max()) if bool(shared.any()) else float("nan")
    ok(bool(shared.any()) and dev_max < 1e-3,
       f"{int(shared.sum())} points share a voxel; their neck updates are equal (max deviation {dev_max:.1e})")

    # The 041 config (120 wide, 4 heads, no conv) and the conv variant (Utonia's full Block) both run.
    for name, kw in (("041 config: no conv, width 120, 4 heads", dict(heads=4, neck_dim=120)),
                     ("conv variant (Utonia Block), width 288", dict(conv=True))):
        torch.manual_seed(0)
        m = UtoniaNeck(d, REPO, patch_size=256, enable_flash=flash, **kw).to(dev)
        torch.manual_seed(1)
        o = m(h, xyz)
        o.sum().backward()
        none = [k for k, p in m.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0]
        ok(o.shape == h.shape and bool(torch.isfinite(o).all()) and not none,
           f"{name}: output {tuple(o.shape)}, finite, gradients everywhere; "
           f"{sum(p.numel() for p in m.parameters()) / 1e6:.3f}M params" + (f"; no gradient for {none[:4]}" if none else ""))
        h.grad = None
        del m, o
    # Global reach: gradient of the outputs in one corner w.r.t. the inputs in the opposite corner.
    far = (xyz > 0.3).all(1).nonzero().squeeze(1)
    near = (xyz < -0.3).all(1).nonzero().squeeze(1)
    reach = {}
    for name, depth in (("with G", 2), ("without G", 0)):
        torch.manual_seed(0)
        m = UtoniaNeck(d, REPO, patch_size=256, global_stride=8, global_depth=depth, enable_flash=flash).to(dev)
        hh = h.detach().clone().requires_grad_(True)
        torch.manual_seed(1)
        m(hh, xyz)[far].sum().backward()
        reach[name] = float(hh.grad[near].abs().mean())
    ok(far.numel() > 0 and near.numel() > 0 and reach["with G"] > 0,
       f"opposite corners ({near.numel()} -> {far.numel()} points): mean |d out / d h| {reach['with G']:.2e} with "
       f"the G stages, {reach['without G']:.2e} without")


def check_fusion(dev, g):
    print("---- fusion, state mode ----")
    n, G, E, d = 3000, 384, 1, 288
    torch.manual_seed(0)
    fus = LevelCrossAttention(LEVELS, E, G, dim=d, out_channels=None, chunk=700).to(dev)
    with torch.no_grad():
        fus.noview.normal_()
    ok(fus.out_proj is None and fus.out_norm is None and fus.out_channels == d and tuple(fus.noview.shape) == (d,),
       "state mode: no output projection, noview [d]")
    geom = torch.randn(n, G, generator=g).to(dev).requires_grad_(True)
    flag = (torch.rand(n, generator=g) < 0.2).float().to(dev)
    lev = torch.randn(n, sum(LEVELS), generator=g).to(dev) * (1 - flag)[:, None]
    feat = torch.cat([torch.randn(n, E, generator=g).to(dev), lev, flag[:, None]], 1).requires_grad_(True)
    out = fus(geom, feat)
    q_in = torch.cat([geom, feat[:, :E]], 1)
    h0 = fus.query_proj(fus.query_norm(q_in)) + fus.noview
    miss = flag > 0.5
    ok(out.shape == (n, d) and torch.allclose(out[miss], h0[miss], atol=1e-6),
       f"output {tuple(out.shape)}; the {int(miss.sum())} no-view points are h0 + noview")
    ok(float((out[~miss] - h0[~miss]).abs().mean()) > 1e-3, "points with a view differ from h0 (the image was read)")
    w = torch.randn(n, d, generator=g).to(dev)
    (out * w).sum().backward()
    named = dict(fus.named_parameters())
    none = [k for k, p in named.items() if p.grad is None or float(p.grad.abs().sum()) == 0]
    ok(not none, "gradients reach every fusion parameter (noview included)" + (f"; none for {none}" if none else ""))
    ok(bool((feat.grad[miss, E:-1] == 0).all()), "no gradient into the image features of no-view points")
    g1, gg1 = grads(fus), geom.grad.clone()
    fus.zero_grad()
    geom.grad = None
    fus.chunk, fus.grad_checkpoint = 10 ** 9, False
    out2 = fus(geom, feat)
    (out2 * w).sum().backward()
    ok(torch.allclose(out, out2, atol=1e-5) and close(g1, grads(fus), atol=1e-4) and
       torch.allclose(gg1, geom.grad, atol=1e-4, rtol=1e-3), "chunks + checkpoint vs one pass: same output and gradients")
    with torch.no_grad():
        ok(torch.allclose(fus(geom, feat, drop_image=True), h0, atol=1e-6), "drop_image: every point is h0 + noview")
        old = LevelCrossAttention(LEVELS, E, G, out_channels=384).to(dev)
        try:
            old(geom, feat, drop_image=True)
            ok(False, "drop_image is refused outside the state mode")
        except ValueError:
            ok(True, "drop_image is refused outside the state mode")
        ok(tuple(old.noview.shape) == (384,) and old.out_proj is not None and old(geom, feat).shape == (n, 384),
           "default mode unchanged: output projection to 384, noview [384]")


def check_frame6(dev, g):
    print("---- frame6 rotation ----")
    n = 5000
    normal = torch.nn.functional.normalize(torch.randn(n, 3, generator=g), dim=-1).to(dev)
    normal[:50] = 0                                                    # missing normals
    normal[50:60] = torch.tensor([1.0, 0.0, 0.0])                      # the helper-axis switch
    normal[60:70] = torch.tensor([0.0, 0.0, -1.0])
    q = frame6_to_quat(torch.zeros(n, 6, device=dev), normal)
    R = quat_to_rotmat(q)
    ok(q.shape == (n, 4) and torch.allclose(q.norm(dim=-1), torch.ones(n, device=dev), atol=1e-4),
       "zero output: unit quaternions [N, 4]")
    ez = torch.tensor([0.0, 0.0, 1.0], device=dev)
    ok(torch.allclose(R[50:, :, 2], normal[50:], atol=1e-4), "zero output: the frame's third axis is the input normal")
    ok(torch.allclose(R[:50, :, 2], ez.expand(50, 3), atol=1e-4), "missing (zero) normals: third axis e_z")
    raw = (0.5 * torch.randn(n, 6, generator=g)).to(dev).requires_grad_(True)
    q = frame6_to_quat(raw, normal)
    R = quat_to_rotmat(q)
    eye = torch.eye(3, device=dev).expand(n, 3, 3)
    n_pred = torch.nn.functional.normalize(torch.where(normal.norm(dim=-1, keepdim=True) > 0.5, normal, ez) + raw[:, :3],
                                           dim=-1)
    ok(torch.allclose(R.transpose(1, 2) @ R, eye, atol=1e-3) and torch.allclose(torch.linalg.det(R),
                                                                                torch.ones(n, device=dev), atol=1e-3),
       "random outputs: R is a rotation (orthonormal, det +1)")
    ok(torch.allclose(R[:, :, 2], n_pred, atol=1e-3), "random outputs: third axis = normalize(normal + residual)")
    (q * torch.randn(n, 4, generator=g).to(dev)).sum().backward()
    ok(bool(torch.isfinite(raw.grad).all()) and float(raw.grad.abs().sum()) > 0, "finite, non-zero gradients")


def model_kwargs(d, neck, rot, hidden, flash=True):
    return dict(
        backbone_cfg=dict(in_channels=9), sh_degree=3, init_opacity=0.25, max_scale=0.4, scale_ref="knn",
        max_offset=0.03, skip="concat", skip_dim=128, hidden_dim=hidden, color_residual=True, direct_channels=9,
        backbone_input="utonia", image_channels=1 + sum(LEVELS) + 1, image_out=384, fusion_norm=True,
        utonia_cfg=dict(name="utonia_tiny", repo=REPO, ckpt_dir=CKPT_DIR, out_channels=256, pretrained=False,
                        verbose=False, grid_size=0.04, enable_flash=flash),
        split_head=True, image_fusion="geo_xattn", image_level_channels=LEVELS,
        image_xattn=dict(dim=d, heads=8, layers=2, mlp_ratio=2, self_layers=0, chunk=131072, grad_checkpoint=True),
        **({} if neck is None else dict(neck=neck, rot_param=rot)))


def make_point(xyz, rgb, normal, image_feat, log_sigma, bound):
    p = Point(coord=xyz, feat=torch.cat([xyz, rgb, normal], 1), grid_size=0.01,
              offset=torch.tensor([xyz.shape[0]], device=xyz.device))
    p["image_feat"], p["log_scale_ref"], p["offset_bound"] = image_feat, log_sigma, bound
    return p


def check_model(dev, flash, g):
    print("---- model ----")
    n = 30_000
    xyz = cube_shell(n, 1.2, g, dev)
    rgb = torch.rand(n, 3, generator=g).to(dev)
    normal = torch.nn.functional.normalize(torch.randn(n, 3, generator=g), dim=-1).to(dev)
    flag = (torch.rand(n, generator=g) < 0.2).float().to(dev)
    image_feat = torch.cat([torch.randn(n, 1, generator=g).to(dev),
                            torch.randn(n, sum(LEVELS), generator=g).to(dev) * (1 - flag)[:, None], flag[:, None]], 1)
    log_sigma = torch.log(0.004 + 0.01 * torch.rand(n, generator=g)).to(dev)
    bound = (0.03 + 0.05 * torch.rand(n, generator=g)).to(dev)
    args = (xyz, rgb, normal, image_feat, log_sigma, bound)

    # Flag off = the model before 041 (the backed-up point_model.py), same seed.
    spec = importlib.util.spec_from_file_location("point_model_pre041", ROOT / "backups/pre041_20261203/point_model.py")
    pre = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pre)
    torch.manual_seed(0)
    m_old = pre.LitePtGSModel(**model_kwargs(256, None, "quat", 512, flash)).to(dev).eval()
    torch.manual_seed(0)
    m_off = LitePtGSModel(**model_kwargs(256, None, "quat", 512, flash)).to(dev).eval()
    so, sn = m_old.state_dict(), m_off.state_dict()
    ok(list(so) == list(sn) and all(torch.equal(so[k], sn[k]) for k in so),
       f"flag off: state dict identical to the pre-041 model ({len(so)} tensors, same order, same values)")
    ok(m_off.neck is None and m_off.neck_norm is None and m_off.rot_param == "quat", "flag off: no neck modules")
    with torch.no_grad():
        torch.manual_seed(2)
        a = m_old(make_point(*args))
        torch.manual_seed(2)
        b = m_off(make_point(*args))
    worst = max(float((a[k].float() - b[k].float()).abs().max()) for k in a)
    ok(a.keys() == b.keys() and worst < 1e-4, f"flag off: outputs equal to the pre-041 model (max |diff| {worst:.1e})")
    del m_old, m_off

    for bad, msg in ((dict(hidden=512), "hidden_dim > 0 with the neck is rejected"),):
        try:
            LitePtGSModel(**model_kwargs(288, dict(enable_flash=flash), "frame6", bad["hidden"], flash))
            ok(False, msg)
        except ValueError:
            ok(True, msg)

    torch.manual_seed(0)
    neck_cfg = dict(patch_size=256, global_stride=8, enable_flash=flash)
    model = LitePtGSModel(**model_kwargs(288, neck_cfg, "frame6", 0, flash)).to(dev)
    keys = set(model.state_dict())
    ok(not any(k.startswith(("head_mlp.", "point_norm.", "image_norm.", "image_xattn.out_")) for k in keys)
       and any(k.startswith("neck.") for k in keys) and any(k.startswith("neck_norm.") for k in keys),
       "flag on: neck + neck_norm exist; no head MLP, fusion norms or image output projection")
    ok(model.heads["quats"].out_features == 6 and all(v.in_features == 288 for v in model.heads.values())
       and model.offset_head.in_features == 288, "flag on: every output linear reads 288 channels; rotation head 6")
    torch.manual_seed(3)
    out = model(make_point(*args))
    shapes = {k: tuple(v.shape) for k, v in out.items()}
    ok(shapes == {"scales": (n, 3), "quats": (n, 4), "opacities": (n,), "sh0": (n, 1, 3), "shN": (n, 15, 3),
                  "offsets": (n, 3)}, f"output shapes {shapes}")
    ok(all(bool(torch.isfinite(v).all()) for v in out.values()), "all outputs finite")
    ok(float(out["offsets"].abs().max()) == 0.0, "init: offsets exactly 0 (every Gaussian at its input point)")
    ok(float(out["shN"].abs().max()) == 0.0, "init: shN exactly 0")
    rel = (out["scales"].float().exp() / log_sigma.exp()[:, None] - 1).abs().max()
    ok(float(rel) < 0.15, f"init: scale = the point's reference scale (max relative deviation {float(rel):.3f})")
    d_rgb = (out["sh0"].float()[:, 0] * C0 + 0.5 - rgb).abs().max()
    ok(float(d_rgb) < 0.05, f"init: colour = the input rgb (max deviation {float(d_rgb):.3f})")
    cosn = (quat_to_rotmat(out["quats"].float())[:, :, 2] * normal).sum(-1).min()
    ok(float(cosn) > 0.98, f"init: frame's third axis = the input normal (min cosine {float(cosn):.4f})")
    opa = torch.sigmoid(out["opacities"].float())
    ok(float((opa - 0.25).abs().max()) < 0.05, f"init: opacity ~ 0.25 (range {float(opa.min()):.3f} .. {float(opa.max()):.3f})")
    loss = sum((v.float() * torch.randn(v.shape, generator=g).to(dev)).sum() for v in out.values())
    loss.backward()
    groups = {"neck": model.neck, "neck_norm": model.neck_norm, "image_xattn": model.image_xattn,
              "heads": model.heads, "offset_head": model.offset_head, "skip_proj": model.skip_proj,
              "backbone": model.backbone}
    for name, mod in groups.items():
        none = [k for k, p in mod.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0]
        total = len(list(mod.parameters()))
        ok(not none or name == "backbone", f"gradients reach {name}: {total - len(none)} / {total} tensors"
           + (f"; none for {none[:5]}" if none else ""))
    model.eval()
    with torch.no_grad():
        torch.manual_seed(3)
        base = model(make_point(*args))
        for stream in ("image", "point"):
            model.zero_stream = stream
            torch.manual_seed(3)
            abl = model(make_point(*args))
            model.zero_stream = None
            diff = float((abl["sh0"].float() - base["sh0"].float()).abs().mean())
            ok(all(bool(torch.isfinite(v).all()) for v in abl.values()) and diff > 0,
               f"stream ablation no_{stream}: runs, outputs finite and changed (mean |d sh0| {diff:.2e})")
    # Optimizer view of the neck: Linear weights -> Muon, 5-D kernels -> flattened Muon with muon_extend.
    kinds = {}
    for k, p in model.neck.named_parameters():
        kinds[p.ndim] = kinds.get(p.ndim, 0) + p.numel()
    print("     neck parameters by tensor rank: " + ", ".join(f"{r}-D {v / 1e6:.3f}M" for r, v in sorted(kinds.items())))
    ok(set(kinds) <= {1, 2}, "neck parameters are 1-D (AdamW) or 2-D Linear weights (Muon): no conv kernels")
    lin = [k for k, m in model.neck.named_modules() if isinstance(m, torch.nn.Linear)]
    ok(sum(k.endswith(".qkv") for k in lin) == sum(len(s) for s in model.neck.local) + sum(len(s) for s in model.neck.global_blocks),
       f"one fused qkv Linear per block ({sum(k.endswith('.qkv') for k in lin)}), named *.qkv for the muon_qkv group")


def bench(dev, g):
    print("---- bench: neck alone, 1.13 M points on a cube shell (side 2.6), d 288 ----")
    n, d = 1_130_000, 288
    xyz = cube_shell(n, 2.6, g, dev)
    for grid, stride in ((0.04, 8), (0.01, 32)):
        torch.manual_seed(0)
        neck = UtoniaNeck(d, REPO, heads=4, neck_dim=120, grid_size=grid, global_stride=stride,
                          rope_scale=0.3 / grid).to(dev)   # the 041 config: attention blocks, no conv, 120 wide
        h = torch.randn(n, d, device=dev, requires_grad=True)
        for it in range(2):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            t0 = time.perf_counter()
            out = neck(h, xyz)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            fwd_peak = (torch.cuda.max_memory_allocated() - base) / 2 ** 30
            out.square().mean().backward()
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            peak = (torch.cuda.max_memory_allocated() - base) / 2 ** 30
            print(f"BENCH grid {grid}: {neck.last_num_voxels} voxels, {neck.last_num_tokens} tokens (iter {it}): "
                  f"forward {t1 - t0:.2f}s (peak +{fwd_peak:.1f} GiB), backward {t2 - t1:.2f}s, peak +{peak:.1f} GiB")
            neck.zero_grad()
            h.grad = None
            del out
        del neck, h
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    flash = dev.type == "cuda"
    g = torch.Generator().manual_seed(0)
    print(f"device {dev}, flash attention {flash}, torch {torch.__version__}")
    check_frame6(dev, g)
    check_fusion(dev, g)
    check_neck(dev, flash, g)
    check_model(dev, flash, g)
    if a.bench and dev.type == "cuda":
        bench(dev, g)
    print("ALL OK" if not ok.failed else "SOME CHECKS FAILED")
    sys.exit(1 if ok.failed else 0)


if __name__ == "__main__":
    main()
