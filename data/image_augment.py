"""Image-level augmentation (037): photometric changes that make every visit of a scene look
different, applied where images enter the model:

    P  the points' RGB (EDGS colour, `feat[:, :3]`)        -> the model input
    I  the reference views (JPEG packages)                  -> ConvNeXt, sampled at each point's uv
    T  the target views                                     -> the photometric loss

Rule: the *global* part (exposure, white balance, gamma, contrast, saturation, hue, grayscale,
channel swap) is one per-pixel colour function drawn once per micro-batch and applied identically
to P, I and T, so the model learns to carry appearance over from its inputs instead of
remembering it (applying it to the inputs only would ask the model to guess the true colours).
The *per-view* part (exposure / white-balance jitter, blur, noise, cutout, JPEG re-compression)
only touches I: it trains robustness of the image
stream, not the colours the model must reproduce.

Every random number is drawn here, outside the model (`sample_global`, `sample_views`), so the
ConvNeXt chunks' gradient checkpoints recompute exactly the same thing in backward. Train only:
the trainer passes the parameters explicitly to its train path; eval never gets them.
No resolution change of any image (the user's rule): no zoom / crop. No rotation / roll either
(user's decision, 2026-11-29): the reference views keep their geometry, so the points' uv are unchanged.
"""
import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

# ITU-R BT.601 luma weights (saturation / grayscale pivot, white-balance normalisation).
LUMA = (0.299, 0.587, 0.114)


@dataclass
class ImageAugmentConfig:
    """`augment_image.*`. All off by default (= no image augmentation). `preset` ("A", "B") fills
    the fields from `PRESETS` first; fields set explicitly away from their defaults still win."""

    enabled: bool = False
    preset: Optional[str] = None
    # ---- global (P, I and T identically), per micro-batch ----
    # Exposure: gain 2^ev in linear light, ev uniform in [-exposure_ev, exposure_ev].
    exposure_ev: float = 0.0
    # White balance: per-channel gains log-uniform in [1/(1+wb), 1+wb] (linear light),
    # normalised to keep the luma of grey unchanged.
    wb: float = 0.0
    # Gamma x -> x^g, g log-uniform in [1/(1+gamma), 1+gamma].
    gamma: float = 0.0
    # Contrast about a FIXED pivot 0.5 (not the image mean: that would differ between P, I and T),
    # factor log-uniform in [1/(1+contrast), 1+contrast].
    contrast: float = 0.0
    # Saturation: blend with luma, factor log-uniform in [1/(1+saturation), 1+saturation].
    saturation: float = 0.0
    # Hue rotation (YIQ), uniform in [-hue, hue] turns (0.08 = +-29 deg).
    hue: float = 0.0
    gray_prob: float = 0.0
    channel_swap_prob: float = 0.0
    # ---- per reference view (I only) ----
    view_ev: float = 0.0          # extra exposure per view, uniform +-view_ev EV
    view_wb: float = 0.0          # extra white balance per view (as `wb`)
    blur_prob: float = 0.0
    blur_sigma: float = 0.0       # Gaussian sigma uniform in [0.3, blur_sigma] px
    noise_prob: float = 0.0
    noise_sigma: float = 0.0      # additive Gaussian noise, std uniform in [0, noise_sigma] (0-1 scale)
    cutout_prob: float = 0.0
    cutout_max_boxes: int = 3     # 1..max boxes, random colour
    cutout_min_frac: float = 0.005  # each box covers [min, max] of the view's area (0.005-0.03 at
    cutout_max_frac: float = 0.03   # 960x540: ~50x50 to ~125x125 px)
    jpeg_prob: float = 0.0
    jpeg_quality_min: int = 50    # re-encode at quality uniform in [jpeg_quality_min, 95]


# Strong presets (the 037 plan's table). A = global photometric (1-8 of the plan; hue / grayscale /
# channel swap moderate); B = A + the reference-view-only degradations (blur, noise, cutout, JPEG).
PRESETS = {
    "A": dict(exposure_ev=0.7, wb=0.33, gamma=0.6, contrast=0.5, saturation=0.6, hue=0.04,
              gray_prob=0.03, channel_swap_prob=0.03, view_ev=0.25, view_wb=0.1),
    "B": dict(exposure_ev=0.7, wb=0.33, gamma=0.6, contrast=0.5, saturation=0.6, hue=0.04,
              gray_prob=0.03, channel_swap_prob=0.03, view_ev=0.25, view_wb=0.1,
              blur_prob=0.3, blur_sigma=1.5, noise_prob=0.3,
              noise_sigma=0.03, cutout_prob=0.3, cutout_max_boxes=3, cutout_min_frac=0.005, cutout_max_frac=0.03,
              jpeg_prob=0.3, jpeg_quality_min=50),
}


def resolve(cfg) -> dict:
    """The effective settings: defaults <- preset <- fields changed from their defaults."""
    defaults = ImageAugmentConfig()
    out = {k: getattr(defaults, k) for k in defaults.__dataclass_fields__}

    def get(k):   # a missing key (partial dict / DictConfig) = its default
        v = cfg.get(k, None) if hasattr(cfg, "get") else getattr(cfg, k, None)
        return getattr(defaults, k) if v is None else v

    preset = get("preset")
    if preset:
        if preset not in PRESETS:
            raise ValueError(f"augment_image.preset must be one of {sorted(PRESETS)}, got {preset!r}")
        out.update(PRESETS[preset])
    for k in out:
        v = get(k)
        if k not in ("enabled", "preset") and v != getattr(defaults, k):
            out[k] = v
    out["enabled"] = bool(get("enabled"))
    return out


def _u(g, lo, hi):
    return lo + (hi - lo) * torch.rand((), generator=g).item()


def _logu(g, r):
    """Log-uniform in [1/(1+r), 1+r] (1 for r = 0)."""
    if r <= 0:
        return 1.0
    a = math.log1p(r)
    return math.exp(_u(g, -a, a))


def _wb_gains(g, r):
    if r <= 0:
        return [1.0, 1.0, 1.0]
    gains = [_logu(g, r) for _ in range(3)]
    norm = sum(w * x for w, x in zip(LUMA, gains))
    return [x / norm for x in gains]


def _hue_matrix(turns):
    """3x3 RGB -> RGB rotation of the hue by `turns` (YIQ chroma rotation), for x @ M."""
    if turns == 0:
        return None
    t = 2 * math.pi * turns
    c, s = math.cos(t), math.sin(t)
    to_yiq = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]])
    rot = torch.tensor([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    m = torch.linalg.inv(to_yiq) @ rot @ to_yiq          # column-vector form: y = m @ x
    return m.T.contiguous()                               # row-vector form: y = x @ M


def sample_global(cfg, generator: Optional[torch.Generator] = None) -> Optional[dict]:
    """One draw of the global colour function (per micro-batch), or None when disabled."""
    s = resolve(cfg)
    if not s["enabled"]:
        return None
    g = generator
    ev = _u(g, -s["exposure_ev"], s["exposure_ev"]) if s["exposure_ev"] > 0 else 0.0
    wb = _wb_gains(g, s["wb"])
    p = dict(
        ev=ev, wb=wb, gain=[2.0 ** ev * w for w in wb],
        gamma=_logu(g, s["gamma"]), contrast=_logu(g, s["contrast"]), saturation=_logu(g, s["saturation"]),
        hue=_u(g, -s["hue"], s["hue"]) if s["hue"] > 0 else 0.0,
        gray=s["gray_prob"] > 0 and torch.rand((), generator=g).item() < s["gray_prob"],
        perm=None, settings=s,
    )
    if s["channel_swap_prob"] > 0 and torch.rand((), generator=g).item() < s["channel_swap_prob"]:
        perm = torch.randperm(3, generator=g).tolist()
        p["perm"] = perm if perm != [0, 1, 2] else [2, 0, 1]
    return p


def apply_color(x: torch.Tensor, p: Optional[dict], channel_dim: int = -1) -> torch.Tensor:
    """The global colour function: per pixel / per point, values in [0, 1], channels on
    `channel_dim`. Identical for P, I and T by construction (same ops, order and clamps)."""
    if p is None:
        return x
    dtype = x.dtype
    y = x.float().movedim(channel_dim, -1).clamp(0.0, 1.0)
    dev = y.device
    if any(gg != 1.0 for gg in p["gain"]):
        y = (y ** 2.2 * torch.tensor(p["gain"], device=dev)).clamp(0.0, 1.0) ** (1 / 2.2)
    if p["gamma"] != 1.0:
        y = y.clamp_min(0.0) ** p["gamma"]
    if p["contrast"] != 1.0:
        y = ((y - 0.5) * p["contrast"] + 0.5).clamp(0.0, 1.0)
    luma = torch.tensor(LUMA, device=dev)
    if p["saturation"] != 1.0:
        lum = (y * luma).sum(-1, keepdim=True)
        y = (lum + (y - lum) * p["saturation"]).clamp(0.0, 1.0)
    if p["hue"] != 0.0:
        y = (y @ _hue_matrix(p["hue"]).to(dev)).clamp(0.0, 1.0)
    if p["gray"]:
        y = (y * luma).sum(-1, keepdim=True).expand_as(y)
    if p["perm"] is not None:
        y = y[..., p["perm"]]
    return y.clamp(0.0, 1.0).movedim(-1, channel_dim).to(dtype)


def sample_views(p: dict, n_views: int, height: int, width: int,
                 generator: Optional[torch.Generator] = None) -> list:
    """Per-reference-view draws (I only), one dict per view."""
    s, g = p["settings"], generator
    out = []
    for _ in range(n_views):
        v = dict(gain=None, blur=0.0, noise=0.0, cutout=[], jpeg=None)
        if s["view_ev"] > 0 or s["view_wb"] > 0:
            ev = _u(g, -s["view_ev"], s["view_ev"]) if s["view_ev"] > 0 else 0.0
            v["gain"] = [2.0 ** ev * w for w in _wb_gains(g, s["view_wb"])]
        if s["blur_prob"] > 0 and torch.rand((), generator=g).item() < s["blur_prob"]:
            v["blur"] = _u(g, 0.3, max(0.3, s["blur_sigma"]))
        if s["noise_prob"] > 0 and torch.rand((), generator=g).item() < s["noise_prob"]:
            v["noise"] = _u(g, 0.0, s["noise_sigma"])
        if s["cutout_prob"] > 0 and torch.rand((), generator=g).item() < s["cutout_prob"]:
            nb = 1 + int(torch.randint(s["cutout_max_boxes"], (), generator=g).item())
            for _ in range(nb):
                frac = _u(g, min(s["cutout_min_frac"], s["cutout_max_frac"]), s["cutout_max_frac"])
                aspect = math.exp(_u(g, -0.7, 0.7))
                bw = max(1, min(width, int(round(math.sqrt(frac * height * width * aspect)))))
                bh = max(1, min(height, int(round(math.sqrt(frac * height * width / aspect)))))
                x0 = int(torch.randint(width - bw + 1, (), generator=g).item())
                y0 = int(torch.randint(height - bh + 1, (), generator=g).item())
                col = [torch.rand((), generator=g).item() for _ in range(3)]
                v["cutout"].append((x0, y0, bw, bh, col))
        if s["jpeg_prob"] > 0 and torch.rand((), generator=g).item() < s["jpeg_prob"]:
            v["jpeg"] = int(torch.randint(s["jpeg_quality_min"], 96, (), generator=g).item())
        out.append(v)
    return out


def _gauss_blur(img, sigma):
    r = max(1, int(math.ceil(3 * sigma)))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=img.device, dtype=torch.float32) / sigma) ** 2)
    k = (k / k.sum())
    x = F.conv2d(F.pad(img[:, None], (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
    return x[:, 0]


def augment_views(imgs, p: dict, views: list, generator: Optional[torch.Generator] = None):
    """Reference views (list / tensor of [3, H, W] uint8 on the GPU, slot order) -> augmented
    uint8 views, same size: global colour, per-view gain, blur, noise, cutout, JPEG.
    `views` = `sample_views(...)` (one dict per view). Noise uses `generator` if given."""
    from torchvision.io import decode_jpeg, encode_jpeg
    out = []
    for img, v in zip(imgs, views):
        x = img.float() / 255.0
        x = apply_color(x, p, channel_dim=0)
        if v["gain"] is not None:
            x = ((x.clamp(0, 1) ** 2.2 * torch.tensor(v["gain"], device=x.device)[:, None, None])
                 .clamp(0, 1) ** (1 / 2.2))
        if v["blur"]:
            x = _gauss_blur(x, v["blur"])
        if v["noise"]:
            noise = torch.randn(x.shape, generator=generator, device="cpu").to(x.device) if generator is not None \
                else torch.randn_like(x)
            x = x + v["noise"] * noise
        for x0, y0, bw, bh, col in v["cutout"]:
            x[:, y0:y0 + bh, x0:x0 + bw] = torch.tensor(col, device=x.device)[:, None, None]
        u8 = (x.clamp(0, 1) * 255.0).round().to(torch.uint8)
        if v["jpeg"] is not None:
            # nvjpeg encode on the GPU; decode_jpeg wants the bytes on the CPU.
            u8 = decode_jpeg(encode_jpeg(u8, quality=v["jpeg"]).cpu(), device=u8.device)
        out.append(u8)
    return out


def describe(p: Optional[dict], views: Optional[list] = None) -> str:
    """Short text of a draw (viewer / logs)."""
    if p is None:
        return "off"
    t = (f"EV {p['ev']:+.2f}, WB {['%.2f' % w for w in p['wb']]}, gamma {p['gamma']:.2f}, contrast "
         f"{p['contrast']:.2f}, sat {p['saturation']:.2f}, hue {p['hue'] * 360:+.0f} deg"
         + (", GRAY" if p["gray"] else "") + (f", perm {p['perm']}" if p["perm"] else ""))
    if views:
        n = len(views)
        t += (f" | views: blur {sum(1 for v in views if v['blur'])}/{n},"
              f" noise {sum(1 for v in views if v['noise'])}/{n}, cutout {sum(1 for v in views if v['cutout'])}/{n},"
              f" jpeg {sum(1 for v in views if v['jpeg'] is not None)}/{n}")
    return t
