import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

_LITEPT_ROOT = Path(__file__).resolve().parent.parent / "submodules" / "LitePT"
if str(_LITEPT_ROOT) not in sys.path:
    sys.path.append(str(_LITEPT_ROOT))

from litept.model import LitePT, Point  # noqa: E402

from models.pos_encoding import fourier_pos, pos_channels  # noqa: E402


class _GradTap(torch.autograd.Function):
    """Identity on the head's input features (a view, no copy). In backward it records
    the squared norm of the gradient this output group sends into the shared features
    (`owner.trunk_grad_sq[name]`, summed until the trainer reads it) and multiplies that
    gradient by `owner.trunk_grad_scale[name]` (default 1, read at backward time)."""

    @staticmethod
    def forward(ctx, x, owner, name):
        ctx.owner, ctx.name = owner, name
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        owner, name = ctx.owner, ctx.name
        if owner.record_trunk_grad:
            # In chunks, in fp32: `grad` is [N, C] in the autocast dtype.
            sq = sum(float(c.float().pow(2).sum()) for c in grad.split(262144))
            owner.trunk_grad_sq[name] = owner.trunk_grad_sq.get(name, 0.0) + sq
        scale = owner.trunk_grad_scale.get(name, 1.0)
        return (grad if scale == 1.0 else grad * scale), None, None


class LitePtGSModel(nn.Module):
    """LitePT backbone + a per-point linear head predicting Gaussian Splatting
    parameters for every input point.

    Outputs are *raw* (pre-activation) params in `simple_trainer.py`'s checkpoint
    convention -- log `scales`, unnormalized `quats`, logit `opacities`, `sh0`,
    `shN` -- with `exp`/normalize/`sigmoid` applied at render time. With
    `max_offset > 0` it also predicts `offsets`, bounded world-space
    displacements added to the input points' positions.

    With `pos_encoding="fourier"`, Fourier features of the points' positions
    (`models/pos_encoding.py`) are added: concatenated to the input after the
    feature MLP (`pos_inject="input"`, widens LitePT's `in_channels`), added
    to the stem's output through a zero-initialized linear (`"embed"`), or
    both.

    `skip` adds a path from the backbone's input `x0` ([rgb | projected
    features | PE], before LitePT's stem) straight to the head: `"add"` adds
    a zero-initialized `Linear(x0)` to the backbone output, `"concat"`
    concatenates `GELU(Linear(x0))` to it. `hidden_dim > 0` puts a hidden
    layer (+ GELU) before the output linears. With `color_residual`, `sh0` is
    predicted as a residual on the input rgb (every Gaussian starts at its
    input colour instead of grey).

    `split_head` (036): one output `nn.Linear` per parameter type (`heads`: scales,
    quats, opacities, sh0, shN) instead of the single `head`, same init, so each
    can be its own optimizer group (per-type LR); each reads the shared features
    through a `_GradTap` (per-group gradient norm into the shared features, and a
    scale on it, e.g. to cap shN's). `point["offset_bound"]` ([N], optional)
    replaces the constant `max_offset` as each point's offset bound.

    `backbone_input="utonia"` (033): LitePT gets only `point.feat` = [xyz | rgb
    | normal] (9 ch, no feature MLP, no PE); `point["image_feat"]` (image
    features + sky flag) goes through its own MLP (`image_dim`) and is
    concatenated with [backbone output | skip] for the head, each stream
    LayerNorm-ed first with `fusion_norm`. `zero_stream` ("image" / "point",
    set from outside for an ablation eval) replaces that stream by zeros.
    """

    # Output groups of the GS head, in `split` order (the split head's module names).
    HEAD_GROUPS = ("scales", "quats", "opacities", "sh0", "shN")

    def __init__(
        self,
        backbone_cfg: Dict[str, Any],
        sh_degree: int = 3,
        init_scale: float = 0.01,
        init_opacity: float = 0.1,
        max_scale: float = 1.0,
        scale_ref: str = "none",
        scale_ref_mult: float = 1.0,
        scale_gain: float = 1.0,
        direct_channels: int = 3,
        feature_channels: int = 0,
        feature_mlp_dim: int = 64,
        feature_mlp_layers: int = 2,
        max_offset: float = 0.0,
        pos_encoding: str = "none",
        pos_freqs: int = 4,
        pos_percentile: float = 95.0,
        pos_include_raw: bool = True,
        pos_inject: str = "input",
        pos_norm: str = "none",
        pos_clamp_percentile: float = 0.0,
        skip: str = "none",
        skip_dim: int = 64,
        hidden_dim: int = 0,
        color_residual: bool = False,
        backbone_input: str = "default",
        image_channels: int = 0,
        image_dim: int = 128,
        image_layers: int = 2,
        image_out: Optional[int] = None,
        fusion_norm: bool = False,
        utonia_cfg: Optional[Dict[str, Any]] = None,
        split_head: bool = False,
        image_fusion: str = "concat",
        image_level_channels: Optional[List[int]] = None,
        image_xattn: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        if backbone_input not in ("default", "utonia"):
            raise ValueError(f"backbone_input must be default or utonia, got {backbone_input!r}")
        self.backbone_input = backbone_input
        # Where rgb sits in the backbone input (colour residual): [rgb | ...] or
        # [xyz | rgb | normal].
        self.rgb_offset = 3 if backbone_input == "utonia" else 0
        self.zero_stream = None
        if backbone_input == "utonia":
            if feature_channels or pos_encoding != "none" or direct_channels != 9:
                raise ValueError("backbone_input=utonia: backbone input is [xyz | rgb | normal] only "
                                 f"(got direct {direct_channels}, features {feature_channels}, PE {pos_encoding})")
            if image_channels <= 0 or skip != "concat":
                raise ValueError("backbone_input=utonia needs image_channels > 0 and skip=concat")
        # Input `feat` = [direct_channels (rgb) | feature_channels (image features)].
        # Image features go through an MLP to `feature_mlp_dim` and are concatenated
        # back with the direct channels, so the backbone's `in_channels` must be
        # `direct_channels + feature_mlp_dim`. Without image features there is no
        # MLP (no extra weights), so rgb-only models and checkpoints are unchanged.
        self.direct_channels = direct_channels
        self.feature_mlp = None
        if feature_channels > 0:
            layers, width = [], feature_channels
            for i in range(feature_mlp_layers):
                layers.append(nn.Linear(width, feature_mlp_dim))
                if i < feature_mlp_layers - 1:
                    layers.append(nn.GELU())
                width = feature_mlp_dim
            self.feature_mlp = nn.Sequential(*layers)
        # `utonia_cfg` (033, `backbone.name=utonia*`): the pretrained Utonia encoder +
        # a hypercolumn decoder (models/utonia_backbone.py) instead of LitePT.
        if utonia_cfg is not None:
            if backbone_input != "utonia":
                raise ValueError("a Utonia backbone needs backbone_input='utonia' ([xyz | rgb | normal])")
            from models.utonia_backbone import UtoniaBackbone
            self.backbone = UtoniaBackbone(**utonia_cfg)
        else:
            self.backbone = LitePT(**backbone_cfg)

        # Positional encoding (see the class docstring). With `"none"` nothing
        # below exists, so models and checkpoints are unchanged.
        self.pos_encoding = pos_encoding
        self.pos_freqs = pos_freqs
        self.pos_percentile = pos_percentile
        self.pos_include_raw = pos_include_raw
        self.pos_inject = pos_inject
        self.pos_clamp_percentile = pos_clamp_percentile
        self.pos_to_input = pos_encoding != "none" and pos_inject in ("input", "both")
        # Optional per-point LayerNorm over the PE channels (before concat / pe_proj):
        # bounds the raw-p tail (|p| up to ~46 on bonsai) like the other inputs.
        self.pe_norm = None
        if pos_encoding != "none" and pos_norm == "layer":
            self.pe_norm = nn.LayerNorm(pos_channels(pos_freqs, pos_include_raw))
        self.pe_proj = None
        if pos_encoding != "none" and pos_inject in ("embed", "both"):
            # Zero init: at step 0 the stem output is exactly that of the model
            # without this path.
            self.pe_proj = nn.Linear(pos_channels(pos_freqs, pos_include_raw), backbone_cfg["enc_channels"][0])
            nn.init.zeros_(self.pe_proj.weight)
            nn.init.zeros_(self.pe_proj.bias)
        # Last forward's percentile radius `r` (for logging); None without PE.
        self.pos_radius = None
        self.num_sh_rest = (sh_degree + 1) ** 2 - 1
        self.log_max_scale = math.log(max_scale)
        # Per-point reference scale (`scale_ref="knn"`): the raw scale output is
        # a residual on `point["log_scale_ref"]` (see `forward`); `scale_gain`
        # multiplies the raw scale output (head config docs in core/trainer.py).
        if scale_ref not in ("none", "knn"):
            raise ValueError(f"scale_ref must be none or knn, got {scale_ref!r}")
        if scale_gain <= 0:
            raise ValueError(f"scale_gain must be > 0, got {scale_gain}")
        self.scale_ref = scale_ref
        self.log_scale_ref_mult = math.log(scale_ref_mult)
        self.scale_gain = scale_gain

        # LitePT's decoder ends at `dec_channels[0]` (one row per input point).
        out_channels = self.backbone.out_channels if utonia_cfg is not None else backbone_cfg["dec_channels"][0]

        # Input -> head skip (see the class docstring). With `"none"`,
        # `hidden_dim=0` and no `color_residual` nothing below exists, so
        # models and checkpoints are unchanged.
        if skip not in ("none", "add", "concat"):
            raise ValueError(f"skip must be none, add or concat, got {skip!r}")
        if color_residual and direct_channels != 3 + self.rgb_offset * 2:
            raise ValueError("color_residual needs the rgb input channels (input.features with rgb)")
        self.skip = skip
        self.color_residual = color_residual
        self.skip_proj = None
        if skip == "add":
            # Zero init: at step 0 the head sees exactly the backbone output.
            self.skip_proj = nn.Linear(backbone_cfg["in_channels"], out_channels)
            nn.init.zeros_(self.skip_proj.weight)
            nn.init.zeros_(self.skip_proj.bias)
        elif skip == "concat":
            self.skip_proj = nn.Sequential(nn.Linear(backbone_cfg["in_channels"], skip_dim), nn.GELU())
            out_channels += skip_dim
        # Image stream + fusion (backbone_input="utonia"); nothing otherwise.
        self.image_mlp = self.point_norm = self.image_norm = None
        # (040) image_fusion="geo_xattn": geometry -> image cross-attention over the encoder's levels
        # (models/image_fusion.py) instead of the image MLP. Only created when on (strict loads of old runs).
        self.image_xattn = None
        if image_fusion not in ("concat", "geo_xattn"):
            raise ValueError(f"image_fusion must be concat or geo_xattn, got {image_fusion!r}")
        if image_fusion == "geo_xattn" and backbone_input != "utonia":
            raise ValueError("image_fusion=geo_xattn needs backbone_input=utonia")
        if backbone_input == "utonia" and image_fusion == "geo_xattn":
            from models.image_fusion import LevelCrossAttention
            if not image_level_channels:
                raise ValueError("image_fusion=geo_xattn needs the image encoder's level channels")
            extra = image_channels - sum(image_level_channels) - 1
            if extra < 0:
                raise ValueError(f"image_fusion=geo_xattn: {image_channels} image channels < levels "
                                 f"{sum(image_level_channels)} + flag")
            image_out = image_out or image_dim
            self.image_xattn = LevelCrossAttention(image_level_channels, extra, out_channels,
                                                   out_channels=image_out, **(image_xattn or {}))
            if fusion_norm:
                self.point_norm = nn.LayerNorm(out_channels)
                self.image_norm = nn.LayerNorm(image_out)
            out_channels += image_out
        elif backbone_input == "utonia":
            layers, width = [], image_channels
            # Hidden layers `image_dim` wide; the last one `image_out` (default image_dim).
            image_out = image_out or image_dim
            for i in range(image_layers):
                dim = image_out if i == image_layers - 1 else image_dim
                layers.append(nn.Linear(width, dim))
                if i < image_layers - 1:
                    layers.append(nn.GELU())
                width = dim
            self.image_mlp = nn.Sequential(*layers)
            if fusion_norm:
                self.point_norm = nn.LayerNorm(out_channels)
                self.image_norm = nn.LayerNorm(image_out)
            out_channels += image_out
        self.head_mlp = None
        if hidden_dim > 0:
            self.head_mlp = nn.Sequential(nn.Linear(out_channels, hidden_dim), nn.GELU())
            out_channels = hidden_dim

        self.split = [3, 4, 1, 3, self.num_sh_rest * 3]
        self.head = nn.Linear(out_channels, sum(self.split))
        # `_GradTap` state (split head only): see its docstring.
        self.record_trunk_grad = False
        self.trunk_grad_sq: Dict[str, float] = {}
        self.trunk_grad_scale: Dict[str, float] = {}

        # Start from the same constant init `create_splats_with_optimizers` uses
        # (identity rotation, `init_scale`, `init_opacity`, black SH): near-zero
        # weights so the first renders are well-behaved, biases carry the init.
        nn.init.normal_(self.head.weight, std=1e-3)
        bias = torch.zeros(sum(self.split))
        # Inverse of the bounded scale activation in `forward`.
        # With a reference scale the residual starts at 0 (scale = s_ref). The
        # raw output is multiplied by `scale_gain` in `forward`.
        bias[0:3] = 0.0 if scale_ref != "none" else math.log(init_scale / (max_scale - init_scale)) / scale_gain
        bias[3] = 1.0
        bias[7] = math.log(init_opacity / (1.0 - init_opacity))
        with torch.no_grad():
            self.head.bias.copy_(bias)
            # `shN` exactly zero until trained: rendered below its degree it
            # gets no gradient and stays zero, so raising the SH degree mid-run
            # starts from the current render instead of from random-weight
            # outputs on the trained features (which made the loss jump).
            self.head.weight[sum(self.split[:4]):].zero_()
        # Split head: the same init, one Linear per group; `head` is dropped.
        self.heads = None
        if split_head:
            self.heads = nn.ModuleDict()
            start = 0
            for name, width in zip(self.HEAD_GROUPS, self.split):
                lin = nn.Linear(out_channels, width)
                with torch.no_grad():
                    lin.weight.copy_(self.head.weight[start:start + width])
                    lin.bias.copy_(self.head.bias[start:start + width])
                self.heads[name] = lin
                start += width
            self.head = None

        # Position offsets: a separate zero-initialized linear (not extra rows
        # of `head`), so with `max_offset=0` the model and its checkpoints are
        # unchanged, and with it every Gaussian starts exactly at its input
        # point. `max_offset * tanh` keeps each one inside a box around it.
        self.max_offset = max_offset
        self.offset_head = None
        if max_offset > 0:
            self.offset_head = nn.Linear(out_channels, 3)
            nn.init.zeros_(self.offset_head.weight)
            nn.init.zeros_(self.offset_head.bias)

    def forward(self, point: Point, pos_radius=None) -> Dict[str, torch.Tensor]:
        """`pos_radius` (optional): the PE divider `r` to use instead of the
        percentile radius of `point.coord` (see `fourier_pos`). With
        `scale_ref="knn"`, `point["log_scale_ref"]` ([N], log of each point's
        reference scale) is required; it is taken out of `point` here."""
        log_scale_ref = point.pop("log_scale_ref", None)
        offset_bound = point.pop("offset_bound", None)
        image_feat = point.pop("image_feat", None)
        if (self.image_mlp is not None or self.image_xattn is not None) and image_feat is None:
            raise ValueError("backbone_input='utonia' needs point['image_feat']")
        if self.scale_ref != "none" and log_scale_ref is None:
            raise ValueError("scale_ref='knn' needs point['log_scale_ref']")
        pe = None
        if self.pos_encoding != "none":
            # From the (augmented) coordinates the backbone sees.
            pe, self.pos_radius = fourier_pos(
                point.coord, self.pos_freqs, self.pos_percentile, self.pos_include_raw,
                self.pos_clamp_percentile, radius=pos_radius)
            if self.pe_norm is not None:
                pe = self.pe_norm(pe)
        if self.feature_mlp is not None:
            direct, image = point.feat.split(
                [self.direct_channels, point.feat.shape[1] - self.direct_channels], dim=1)
            point.feat = torch.cat([direct, self.feature_mlp(image)], dim=1)
        if self.pos_to_input:
            # [rgb | projected features | PE]
            point.feat = torch.cat([point.feat, pe.to(point.feat.dtype)], dim=1)
        # The backbone's input, kept for the skip / colour residual (LitePT
        # returns one row per input point, in the input order).
        x0 = point.feat
        if self.pe_proj is None:
            out = self.backbone(point).feat
        else:
            out = self._backbone_with_embed_pe(point, pe).feat
        if self.skip == "add":
            out = out + self.skip_proj(x0)
        elif self.skip == "concat":
            out = torch.cat([out, self.skip_proj(x0)], dim=1)
        if self.image_mlp is not None or self.image_xattn is not None:
            if self.image_xattn is not None:
                img = self.image_xattn(out, image_feat)   # the point stream is the query (before its norm)
            else:
                img = self.image_mlp(image_feat.to(out.dtype))
            if self.point_norm is not None:
                out, img = self.point_norm(out), self.image_norm(img)
            if self.zero_stream == "image":
                img = torch.zeros_like(img)
            elif self.zero_stream == "point":
                out = torch.zeros_like(out)
            elif self.zero_stream is not None:
                raise ValueError(f"zero_stream must be None, image or point, got {self.zero_stream!r}")
            out = torch.cat([out, img], dim=1)
        if self.head_mlp is not None:
            out = self.head_mlp(out)
        if self.heads is None:
            feat = self.head(out)
            scales, quats, opacities, sh0, shN = feat.split(self.split, dim=-1)
            tap = lambda name: out
        else:
            taps = self.training and out.requires_grad
            tap = lambda name: _GradTap.apply(out, self, name) if taps else out
            scales, quats, opacities, sh0, shN = (self.heads[name](tap(name)) for name in self.HEAD_GROUPS)
        if self.color_residual:
            # Degree-0 SH of the input rgb: `rgb = 0.5 + C0 * sh0`.
            rgb = x0[:, self.rgb_offset:self.rgb_offset + 3]
            sh0 = sh0 + (rgb - 0.5) / 0.28209479177387814
        # Bounded log-scale: `exp(scales) <= max_scale`. Unbounded, a few steps
        # of network updates can blow Gaussians up to cover whole images, and
        # rasterization's tile-intersection buffers grow with that (OOM).
        if self.scale_gain != 1.0:
            scales = scales * self.scale_gain
        if self.scale_ref != "none":
            # Logit of s_ref / max_scale, so that zero output gives exactly s_ref
            # (capped at max_scale / 2 to keep the logit finite).
            ref = (log_scale_ref.to(scales.dtype) + self.log_scale_ref_mult).clamp(max=self.log_max_scale - math.log(2.0))
            scales = scales + (ref - self.log_max_scale - torch.log1p(-torch.exp(ref - self.log_max_scale)))[:, None]
        scales = self.log_max_scale + F.logsigmoid(scales)
        splats = {
            "scales": scales,                             # [N, 3]
            "quats": quats,                               # [N, 4]
            "opacities": opacities.squeeze(-1),           # [N]
            "sh0": sh0.view(-1, 1, 3),                    # [N, 1, 3]
            "shN": shN.view(-1, self.num_sh_rest, 3),     # [N, K-1, 3]
        }
        if self.offset_head is not None:
            # World units (the input `coord`'s frame); means = coord + offsets.
            # `offset_bound` ([N]): each point's own bound instead of `max_offset`.
            raw = self.offset_head(tap("offsets"))
            if offset_bound is None:
                splats["offsets"] = self.max_offset * torch.tanh(raw)                 # [N, 3]
            else:
                # fp32: bounds reach ~1 (bf16 would quantize far points' offsets).
                splats["offsets"] = offset_bound.float()[:, None] * torch.tanh(raw.float())
        return splats

    def _backbone_with_embed_pe(self, point: Point, pe: torch.Tensor) -> Point:
        """`LitePT.forward`, with `pe_proj(pe)` added to the stem's output."""
        bb = self.backbone
        if not isinstance(point, Point):
            point = Point(point)
        if bb.enc_attn[0]:
            point.serialization(order=bb.order, shuffle_orders=bb.shuffle_orders)
        point.sparsify()
        # The stem is a submanifold conv: one output row per input row, in input
        # order, so `pe` (computed from `point.coord`) stays aligned.
        point = bb.embedding(point)
        point.feat = point.feat + self.pe_proj(pe).to(point.feat.dtype)
        # Sparse convs read `sparse_conv_feat`, not `feat`.
        point.sparse_conv_feat = point.sparse_conv_feat.replace_feature(point.feat)
        point = bb.enc(point)
        if not bb.enc_mode:
            point = bb.dec(point)
        return point
