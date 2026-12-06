"""Image stream from the input views (034): pretrained DINOv3 ConvNeXt-T (distilled,
facebook/dinov3-convnext-tiny-pretrain-lvd1689m), stem + stages 1-2 only, run on each
point's reference view during training / eval and sampled at the point's reference pixel.

Per point: [normalized RGB (3) | LN(stage 1, stride 4, 96) | LN(stage 2, stride 8, 192)]
= 291 channels, bilinear at `ref_uv` (EDGS convention: [-1, 1] with -1 / +1 at the image's
outer edges = align_corners=False). Theoretical receptive field: 76 px (stage 1), 224 px
(stage 2) at the input resolution.

(038) Optional full-resolution level (`fullres`): a small stride-1 conv stem on the view (no
downsampling, no decoder), sampled at the point's exact pixel and concatenated after the stage
features (+`ch` channels; per-point LayerNorm with its gain at 0, or with `norm` off un-normalised
with the last conv at zero: either way it adds nothing at init).
Fine detail comes from it, context from stages 1-2.

Memory: views are encoded in chunks; each chunk's encode + gather is one gradient
checkpoint, so only the chunk's input images and its points' sampled features are kept
for backward (the feature maps are recomputed). Points with slot -1 (no usable view, e.g.
their reference view is a target of the step) get zeros.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class LayerNorm2d(nn.LayerNorm):
    """LayerNorm over channels of an NCHW tensor (ConvNeXt's channels_first LN).

    `low_precision` (set by `PlainImageEncoder.set_speed(bf16=True)` only): a bf16 input stays bf16
    (autocast would run layer_norm in fp32 and return fp32); PyTorch's kernel still accumulates the
    mean / variance in fp32. Off (default) = the behaviour before."""

    low_precision = False

    def forward(self, x):
        if self.low_precision and x.dtype == torch.bfloat16:
            with torch.autocast("cuda", enabled=False):
                return F.layer_norm(x.permute(0, 2, 3, 1), self.normalized_shape, self.weight.to(x.dtype),
                                    self.bias.to(x.dtype), self.eps).permute(0, 3, 1, 2)
        return F.layer_norm(x.permute(0, 2, 3, 1), self.normalized_shape, self.weight, self.bias,
                            self.eps).permute(0, 3, 1, 2)


class ConvNeXtLayer(nn.Module):
    """HF DINOv3ConvNextLayer: dw 7x7 -> LN -> Linear x4 -> GELU -> Linear -> gamma, residual."""

    def __init__(self, dim):
        super().__init__()
        self.depthwise_conv = nn.Conv2d(dim, dim, 7, padding=3, groups=dim)
        self.layer_norm = nn.LayerNorm(dim, eps=1e-6)
        self.pointwise_conv1 = nn.Linear(dim, 4 * dim)
        self.pointwise_conv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(torch.full((dim,), 1e-6))

    def forward(self, x):
        y = self.depthwise_conv(x).permute(0, 2, 3, 1)
        y = self.pointwise_conv2(F.gelu(self.pointwise_conv1(self.layer_norm(y))))
        return x + (self.gamma * y).permute(0, 3, 1, 2)


class ConvNeXtStage(nn.Module):
    def __init__(self, cin, cout, depth, first):
        super().__init__()
        if first:   # stem: conv 4x4 / 4, then LN
            self.downsample_layers = nn.Sequential(nn.Conv2d(cin, cout, 4, stride=4), LayerNorm2d(cout, eps=1e-6))
        else:       # LN, then conv 2x2 / 2
            self.downsample_layers = nn.Sequential(LayerNorm2d(cin, eps=1e-6), nn.Conv2d(cin, cout, 2, stride=2))
        self.layers = nn.Sequential(*[ConvNeXtLayer(cout) for _ in range(depth)])

    def forward(self, x):
        return self.layers(self.downsample_layers(x))


class _RowsF32(torch.autograd.Function):
    """`flat[idx].float()` whose backward sums the gradients of rows that are read several times in
    fp32 (then casts to flat's dtype): with bf16 maps, many points share a coarse-level pixel."""

    @staticmethod
    def forward(ctx, flat, idx):
        ctx.save_for_backward(idx)
        ctx.shape, ctx.dtype = flat.shape, flat.dtype
        return flat[idx].float()

    @staticmethod
    def backward(ctx, grad):
        (idx,) = ctx.saved_tensors
        acc = torch.zeros(ctx.shape, dtype=torch.float32, device=grad.device).index_add_(0, idx, grad)
        return acc.to(ctx.dtype), None


def bilinear_gather(fmap, slot, uv, f32_grad=False):
    """Bilinear sample of `fmap` [n, C, h, w] at `uv` [P, 2] ([-1, 1], align_corners=False)
    in view `slot` [P] (0..n-1). One flat gather for all points, no padding. -> [P, C].
    `f32_grad` (bf16 maps): same forward, the map's gradient accumulated in fp32 (`_RowsF32`)."""
    n, C, h, w = fmap.shape
    flat = fmap.permute(0, 2, 3, 1).reshape(n * h * w, C)
    x = (uv[:, 0].float() + 1.0) * 0.5 * w - 0.5
    y = (uv[:, 1].float() + 1.0) * 0.5 * h - 0.5
    x0, y0 = torch.floor(x), torch.floor(y)
    wx, wy = (x - x0)[:, None], (y - y0)[:, None]
    x0i, y0i = x0.long(), y0.long()
    x0c, x1c = x0i.clamp(0, w - 1), (x0i + 1).clamp(0, w - 1)
    y0c, y1c = y0i.clamp(0, h - 1), (y0i + 1).clamp(0, h - 1)
    base = slot.long() * (h * w)
    if f32_grad and flat.dtype != torch.float32:
        idx = torch.cat([base + y0c * w + x0c, base + y0c * w + x1c, base + y1c * w + x0c, base + y1c * w + x1c])
        v = _RowsF32.apply(flat, idx).view(4, -1, C)
        return v[0] * (1 - wx) * (1 - wy) + v[1] * wx * (1 - wy) + v[2] * (1 - wx) * wy + v[3] * wx * wy
    g = lambda yy, xx: flat[base + yy * w + xx].float()
    out = (g(y0c, x0c) * (1 - wx) * (1 - wy) + g(y0c, x1c) * wx * (1 - wy)
           + g(y1c, x0c) * (1 - wx) * wy + g(y1c, x1c) * wx * wy)
    return out


class FullResStem(nn.Module):
    """(038) Full-resolution level: `depth` conv3x3 at stride 1 on the normalised view, GELU between
    them, `ch` channels: x [n, 3, H, W] -> [n, ch, H, W] (receptive field 2 * depth + 1 px).
    `point()` is applied to the per-point samples: with `norm` a LayerNorm over the `ch` channels
    (unit scale, like the stages' point norms) whose gain starts at 0; without it the last conv is
    zero-initialised. Either way the level adds exactly 0 at init."""

    def __init__(self, ch=32, depth=2, norm=True):
        super().__init__()
        layers = []
        for i in range(depth):
            layers.append(nn.Conv2d(3 if i == 0 else ch, ch, 3, padding=1))
            if i < depth - 1:
                layers.append(nn.GELU())
        self.convs = nn.Sequential(*layers)
        if norm:
            self.point_norm = nn.LayerNorm(ch)
            nn.init.zeros_(self.point_norm.weight)   # gain 0 (bias 0): exactly 0 at init
        else:
            self.point_norm = None
            nn.init.zeros_(self.convs[-1].weight)
            nn.init.zeros_(self.convs[-1].bias)
        self.out_channels = ch

    def forward(self, x):
        return self.convs(x)

    def point(self, f):
        return self.point_norm(f) if self.point_norm is not None else f


class ConvNeXtImageEncoder(nn.Module):
    def __init__(self, weights: str = "", pretrained: bool = True, chunk: int = 16, grad_checkpoint: bool = True,
                 verbose: bool = True, fullres: dict = None):
        super().__init__()
        dims, depths = [96, 192], [3, 3]
        self.stages = nn.ModuleList([ConvNeXtStage(3, dims[0], depths[0], True),
                                     ConvNeXtStage(dims[0], dims[1], depths[1], False)])
        # Per-point LayerNorm of the sampled stage features (raw ConvNeXt stage outputs are
        # unnormalized; the final LN of the full model is not used).
        self.point_norms = nn.ModuleList([nn.LayerNorm(d) for d in dims])
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.chunk = chunk
        self.grad_checkpoint = grad_checkpoint
        self.channels_last = False
        self.input_scale = 1.0   # < 1: the stages see the views downscaled by this factor (bilinear, antialiased)
        self._encode_fn = self._encode
        self.out_channels = 3 + sum(dims)
        self.level_channels = [3] + list(dims)   # (040) per-point channel blocks, for image_stream_fusion
        # (038) Only created when on: with it off the module / state dict are exactly as before.
        if fullres:
            self.fullres = FullResStem(**fullres)
            self.out_channels += self.fullres.out_channels
            self.level_channels.append(self.fullres.out_channels)
        if pretrained:
            from safetensors.torch import load_file
            sd = load_file(weights)
            own = self.stages.state_dict()
            # HF keys "stages.{0,1}.*" -> ours "{0,1}.*"; stages 2-3 and the final norm are dropped.
            sub = {k[len("stages."):]: v for k, v in sd.items() if k.split(".")[1] in ("0", "1") and k.startswith("stages.")}
            missing = sorted(set(own) - set(sub))
            unexpected = sorted(set(sub) - set(own))
            if missing or unexpected:
                raise ValueError(f"ConvNeXt weights {weights}: missing {missing[:5]}, unexpected {unexpected[:5]}")
            self.stages.load_state_dict(sub, strict=True)
        if verbose:
            n = sum(p.numel() for p in self.parameters()) / 1e6
            print(f"ConvNeXt-T image encoder (stages 1-2, {'pretrained ' + weights if pretrained else 'random init'}): "
                  f"{n:.2f}M params, {self.out_channels} ch per point, chunks of {chunk} views, "
                  f"checkpoint {grad_checkpoint}"
                  + (f"; + full-resolution stem {dict(fullres)} "
                     f"({sum(p.numel() for p in self.fullres.parameters()) / 1e3:.1f}k params)" if fullres else ""))

    def set_speed(self, channels_last=False, compile_stages=False, input_scale=1.0):
        """Speed options: channels_last convs, torch.compile of the two stages (same outputs);
        `input_scale` < 1 runs the stages on downscaled views (changes the features)."""
        self.channels_last = channels_last
        self.input_scale = input_scale
        if channels_last:
            self.stages.to(memory_format=torch.channels_last)
        if compile_stages:
            self._encode_fn = torch.compile(self._encode)

    def _encode(self, x):
        f4 = self.stages[0](x)   # bf16 under the trainer's autocast
        return f4, self.stages[1](f4)

    def _stages_trainable(self):
        return any(p.requires_grad for p in self.stages.parameters())

    def _fullres_trainable(self):
        return hasattr(self, "fullres") and any(p.requires_grad for p in self.fullres.parameters())

    def _chunk(self, imgs, slot, uv):
        """imgs [n, 3, H, W] uint8 -> per-point features [P, 291 (+ fullres ch)] of the points in these views.
        With the stages frozen they run without a graph (only the per-point LayerNorms train):
        same gradients, no activations kept."""
        x = (imgs.float() / 255.0 - self.mean) / self.std
        rgb = bilinear_gather(x, slot, uv)   # RGB always from the full-resolution view
        # Full-resolution stem on the full-resolution view (before any input_scale), outside the
        # stage block: it trains even while the stages are frozen.
        fr = self.fullres.point(bilinear_gather(self.fullres(x), slot, uv)) if hasattr(self, "fullres") else None
        if self.input_scale != 1.0:
            x = F.interpolate(x, scale_factor=self.input_scale, mode="bilinear", antialias=True, align_corners=False)
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.set_grad_enabled(torch.is_grad_enabled() and self._stages_trainable()):
            f4, f8 = self._encode_fn(x)
            a, b = bilinear_gather(f4, slot, uv), bilinear_gather(f8, slot, uv)
        parts = [rgb, self.point_norms[0](a), self.point_norms[1](b)]
        if fr is not None:
            parts.append(fr)
        return torch.cat(parts, dim=1)

    def forward(self, imgs, slot, uv):
        """imgs: list / tensor of V decoded views [3, H, W] uint8 (same size, on the GPU);
        slot [P] long: view index per point (-1 = none); uv [P, 2]. -> [P, 291] fp32."""
        P = slot.shape[0]
        out = torch.zeros(P, self.out_channels, device=slot.device)
        V = len(imgs)
        # Checkpointing only pays when something in the chunk needs gradients (the stages, or the
        # full-resolution stem, whose activations would otherwise be kept for every view).
        track = torch.is_grad_enabled() and (self._stages_trainable() or self._fullres_trainable())
        for v0 in range(0, V, self.chunk):
            v1 = min(V, v0 + self.chunk)
            idx = ((slot >= v0) & (slot < v1)).nonzero().squeeze(1)
            if idx.numel() == 0:
                continue
            chunk = torch.stack(list(imgs[v0:v1])) if isinstance(imgs, (list, tuple)) else imgs[v0:v1]
            ls, u = slot[idx] - v0, uv[idx]
            if track and self.grad_checkpoint:
                f = checkpoint(self._chunk, chunk, ls, u, use_reentrant=False)
            else:
                f = self._chunk(chunk, ls, u)
            out = out.index_copy(0, idx, f.float())
        return out


class PlainLevel(nn.Module):
    """(040) One level of the plain pyramid: conv3x3 (stride `stride`, pad 1) cin -> cout -> LN -> GELU ->
    conv3x3 s1 cout -> cout -> + (the first conv's activation) -> LN -> GELU."""

    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1)
        self.norm1 = LayerNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, stride=1, padding=1)
        self.norm2 = LayerNorm2d(cout)

    def forward(self, x):
        y = F.gelu(self.norm1(self.conv1(x)))
        return F.gelu(self.norm2(y + self.conv2(y)))


class PlainImageEncoder(nn.Module):
    """(040) `input.image_encoder_arch=plain`: one chain of 3x3 convs, trained from scratch, replacing the
    ConvNeXt stages 1-2 (+ 038 stem). Level k has stride 2^k (L0 at full resolution, stride 1) and
    `channels[k]` channels; default 32 / 64 / 96 / 192 / 256 / 256 at /1 ... /32 (theoretical receptive
    field ~190 px). Per point: the raw samples of every level, bilinear at `ref_uv`, concatenated
    [P, sum(channels)] (no per-point norm here: the image stream's fusion normalises each level).
    Points with slot -1 get exact zeros. Chunks of views + one gradient checkpoint per chunk, as
    ConvNeXtImageEncoder; no frozen phase (every weight is new)."""

    def __init__(self, channels=(32, 64, 96, 192, 256, 256), chunk: int = 16, grad_checkpoint: bool = True,
                 verbose: bool = True):
        super().__init__()
        self.level_channels = [int(c) for c in channels]
        cins = [3] + self.level_channels[:-1]
        self.levels = nn.ModuleList([PlainLevel(ci, co, 1 if k == 0 else 2)
                                     for k, (ci, co) in enumerate(zip(cins, self.level_channels))])
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.chunk = chunk
        self.grad_checkpoint = grad_checkpoint
        self.channels_last = False
        self.bf16 = False
        self.feat_dtype = torch.float32   # per-point output dtype (bf16 with input.image_stream_feat_bf16)
        self._encode_fn = self._encode
        self.out_channels = sum(self.level_channels)
        if verbose:
            n = sum(p.numel() for p in self.parameters()) / 1e6
            print(f"(040) plain image encoder, {len(self.level_channels)} levels {self.level_channels} "
                  f"(strides 1..{2 ** (len(self.level_channels) - 1)}), scratch: {n:.2f}M params, "
                  f"{self.out_channels} ch per point, chunks of {chunk} views, checkpoint {grad_checkpoint}")

    def set_speed(self, channels_last=False, compile_stages=False, input_scale=1.0, bf16=False):
        """`bf16` (`input.image_encoder_bf16`): the conv chain under bf16 autocast with its LayerNorms
        kept in bf16 (activations, maps and stored tensors bf16; weights / optimizer fp32); the per-point
        samples are interpolated in fp32 and the maps' gradients accumulated in fp32."""
        if input_scale != 1.0:
            raise ValueError("input.image_encoder_input_scale is not supported with image_encoder_arch=plain")
        self.bf16 = bool(bf16)
        for m in self.modules():
            if isinstance(m, LayerNorm2d):
                m.low_precision = self.bf16
        self.channels_last = channels_last
        if channels_last:
            self.levels.to(memory_format=torch.channels_last)
        if compile_stages:
            # Static shapes only: with automatic dynamic shapes (a 2nd chunk size -> a dynamic recompile),
            # inductor's backward under the per-chunk checkpoint failed a stride assert on the LayerNorm
            # statistics (smoke 2493, torch 2.11; repro scripts/bf16enc_compile_repro.py). The chunk is padded
            # to a multiple of `compile_pad` views (below), so at most chunk / compile_pad shapes get compiled.
            import torch._dynamo.config as dcfg
            for name in ("recompile_limit", "cache_size_limit"):
                if hasattr(dcfg, name) and getattr(dcfg, name) < 32:
                    setattr(dcfg, name, 32)
            self._encode_fn = torch.compile(self._encode, dynamic=False)
            self.compile_pad = 8

    compile_pad = 0   # > 0 only with compile_stages (see set_speed)

    def _encode(self, x):
        maps = []
        for level in self.levels:
            x = level(x)
            maps.append(x)
        return maps

    def _chunk(self, imgs, slot, uv):
        x = (imgs.float() / 255.0 - self.mean) / self.std
        if self.compile_pad:
            # (compiled) one layout + chunk sizes in steps of compile_pad: blank views appended, never sampled
            # (slot < the real view count), so the output and gradients are those of the real views.
            pad = -x.shape[0] % self.compile_pad
            if pad:
                x = torch.cat([x, x.new_zeros(pad, *x.shape[1:])])
            x = x.contiguous()
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        if self.bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                maps = self._encode_fn(x)
            return torch.cat([bilinear_gather(m, slot, uv, f32_grad=True) for m in maps], dim=1)
        return torch.cat([bilinear_gather(m, slot, uv) for m in self._encode_fn(x)], dim=1)

    def forward(self, imgs, slot, uv):
        """imgs: V decoded views [3, H, W] uint8; slot [P] (-1 = none); uv [P, 2] -> [P, sum(channels)] fp32."""
        P = slot.shape[0]
        # `feat_dtype` (`input.image_stream_feat_bf16`: bf16): the samples are interpolated in fp32, then stored.
        out = torch.zeros(P, self.out_channels, device=slot.device, dtype=self.feat_dtype)
        track = torch.is_grad_enabled() and any(p.requires_grad for p in self.parameters())
        for v0 in range(0, len(imgs), self.chunk):
            v1 = min(len(imgs), v0 + self.chunk)
            idx = ((slot >= v0) & (slot < v1)).nonzero().squeeze(1)
            if idx.numel() == 0:
                continue
            chunk = torch.stack(list(imgs[v0:v1])) if isinstance(imgs, (list, tuple)) else imgs[v0:v1]
            ls, u = slot[idx] - v0, uv[idx]
            if track and self.grad_checkpoint:
                f = checkpoint(self._chunk, chunk, ls, u, use_reentrant=False)
            else:
                f = self._chunk(chunk, ls, u)
            out = out.index_copy(0, idx, f.to(out.dtype))
        return out
