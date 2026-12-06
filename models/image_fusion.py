"""(040) Geometry -> image cross-attention over the levels of the image encoder
(`input.image_stream_fusion=geo_xattn`). Replaces the image MLP of the Utonia image stream.

Per point with a usable reference view:
    tokens   t_k = Linear_k(LN_k(level sample k)) + e_k            K tokens x d (e_k: learned level embedding)
    [optional `self_layers` pre-norm self-attention blocks over the K tokens]
    query    q   = Linear(LN([g | extra]))                         g = point stream (Utonia hypercolumn + skip)
    `layers` x { q = q + CrossAttn(LN(q), LN(T));  q = q + MLP(LN(q)) }   heads x (d / heads), MLP d -> r*d -> d
    img      = Linear(LN(q))                                       d -> out
`extra` = the image_feat channels before the encoder's (point features from `input.features`, e.g. a
sky flag); usually none. Points without a view (no-view flag 1) never enter the attention: their
img is a learned vector (`noview`, zero at init), so no fully-masked softmax.

(041) `out_channels=None` ("state" mode, for `head.neck`): no output projection; the result is the
d-wide residual stream itself, for every point: the state after the cross-attention blocks for points
with a view, and h0 + `noview` (h0 = the query projection, `noview` [d], zero at init) for points
without one. `forward(..., drop_image=True)` treats every point as without a view (stream ablation).

Memory: runs over the valid points in chunks of `chunk`, each one gradient checkpoint (only the
chunk's inputs are kept for backward; the K x d tokens are recomputed).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class _Attn(nn.Module):
    """Multi-head attention of a [n, Lq, d] query over [n, Lk, d] tokens (einsum; Lk is tiny)."""

    def __init__(self, d, heads):
        super().__init__()
        if d % heads:
            raise ValueError(f"image_stream_xattn_dim {d} not divisible by heads {heads}")
        self.h, self.dh = heads, d // heads
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x, ctx):
        n, lq, _ = x.shape
        q = self.q(x).view(n, lq, self.h, self.dh)
        k, v = self.kv(ctx).view(n, ctx.shape[1], 2, self.h, self.dh).unbind(2)
        w = torch.einsum("nqhd,nkhd->nhqk", q, k).mul(self.dh ** -0.5).softmax(-1)
        return self.out(torch.einsum("nhqk,nkhd->nqhd", w, v).reshape(n, lq, -1))


class _Block(nn.Module):
    """Pre-norm: x = x + Attn(LN(x), LN(ctx) or LN(x)); x = x + MLP(LN(x))."""

    def __init__(self, d, heads, mlp_ratio, cross):
        super().__init__()
        self.cross = cross
        self.norm_x = nn.LayerNorm(d)
        self.norm_ctx = nn.LayerNorm(d) if cross else None
        self.attn = _Attn(d, heads)
        self.norm_mlp = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, mlp_ratio * d), nn.GELU(), nn.Linear(mlp_ratio * d, d))

    def forward(self, x, ctx=None):
        h = self.norm_x(x)
        x = x + self.attn(h, self.norm_ctx(ctx) if self.cross else h)
        return x + self.mlp(self.norm_mlp(x))


class LevelCrossAttention(nn.Module):
    def __init__(self, level_channels, extra_channels, geom_channels, dim=256, heads=8, layers=2, mlp_ratio=2,
                 self_layers=0, out_channels=384, chunk=131072, grad_checkpoint=True):
        super().__init__()
        self.level_channels = [int(c) for c in level_channels]
        self.extra_channels = int(extra_channels)
        self.level_norms = nn.ModuleList([nn.LayerNorm(c) for c in self.level_channels])
        self.level_proj = nn.ModuleList([nn.Linear(c, dim, bias=False) for c in self.level_channels])
        self.level_emb = nn.Parameter(torch.randn(len(self.level_channels), dim) * 0.02)
        self.query_norm = nn.LayerNorm(geom_channels + self.extra_channels)
        self.query_proj = nn.Linear(geom_channels + self.extra_channels, dim)
        self.self_blocks = nn.ModuleList([_Block(dim, heads, mlp_ratio, cross=False) for _ in range(self_layers)])
        self.cross_blocks = nn.ModuleList([_Block(dim, heads, mlp_ratio, cross=True) for _ in range(layers)])
        # (041) out_channels=None: return the d-wide state (no output projection; see the module docstring).
        self.out_norm = self.out_proj = None
        if out_channels is not None:
            self.out_norm = nn.LayerNorm(dim)
            self.out_proj = nn.Linear(dim, out_channels)
        else:
            out_channels = dim
        self.noview = nn.Parameter(torch.zeros(out_channels))
        self.out_channels = out_channels
        self.chunk = chunk
        self.grad_checkpoint = grad_checkpoint
        self.bf16 = False   # (2026-12-05) `input.image_stream_xattn_bf16`: _run under bf16 autocast

    def _run(self, geom, levels):
        """geom [n, G (+extra)], levels [n, sum(level_channels)] -> [n, out] (state mode: [n, d])."""
        if self.bf16 and geom.is_cuda:
            # Inside the checkpointed function, so the backward's recompute runs in bf16 too.
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return self._run_blocks(geom, levels)
        return self._run_blocks(geom, levels)

    def _run_blocks(self, geom, levels):
        parts = levels.split(self.level_channels, dim=1)
        t = torch.stack([p(nm(x)) for x, nm, p in zip(parts, self.level_norms, self.level_proj)], dim=1)
        t = t + self.level_emb.to(t.dtype)
        for blk in self.self_blocks:
            t = blk(t)
        q = self.query_proj(self.query_norm(geom))[:, None]
        for blk in self.cross_blocks:
            q = blk(q, t)
        if self.out_proj is None:
            return q[:, 0]
        return self.out_proj(self.out_norm(q[:, 0]))

    def forward(self, geom, image_feat, drop_image=False):
        """geom [N, G]: the point stream (before fusion_norm); image_feat [N, extra + sum(levels) + 1]
        = [extra | level samples | no-view flag] -> [N, out]. `drop_image` (state mode only): no point
        reads its image."""
        E, C = self.extra_channels, sum(self.level_channels)
        if image_feat.shape[1] != E + C + 1:
            raise ValueError(f"image_feat has {image_feat.shape[1]} channels, expected {E} + {C} + 1")
        flag = image_feat[:, -1]
        q_in = torch.cat([geom, image_feat[:, :E].to(geom.dtype)], dim=1) if E else geom
        # bf16 image features (`input.image_stream_feat_bf16`, with self.bf16): levels stay bf16 (the blocks
        # compute in bf16 anyway; LayerNorms run in fp32). The query input q_in stays fp32, but its extra
        # channels image_feat[:, :E] (e.g. the scale_ref feature) arrive already rounded to bf16.
        feat_bf16 = self.bf16 and image_feat.dtype == torch.bfloat16
        levels = image_feat[:, E:E + C] if feat_bf16 else image_feat[:, E:E + C].to(geom.dtype)
        valid = (flag < 0.5).nonzero().squeeze(1)
        if self.out_proj is None:
            # State mode: points without a view keep h0 (the query projection) + the learned vector.
            if drop_image:
                valid = valid[:0]
                missing = torch.arange(geom.shape[0], device=geom.device)
            else:
                missing = (flag >= 0.5).nonzero().squeeze(1)
            out = geom.new_zeros(geom.shape[0], self.out_channels)
            if missing.numel():
                h0 = self.query_proj(self.query_norm(q_in[missing])) + self.noview.to(geom.dtype)
                out = out.index_copy(0, missing, h0.to(out.dtype))
        elif drop_image:
            raise ValueError("drop_image needs the state mode (out_channels=None)")
        else:
            out = self.noview.to(geom.dtype).expand(geom.shape[0], -1).clone()
        track = torch.is_grad_enabled() and self.grad_checkpoint
        for i in range(0, valid.numel(), self.chunk):
            idx = valid[i:i + self.chunk]
            if track:
                f = checkpoint(self._run, q_in[idx], levels[idx], use_reentrant=False)
            else:
                f = self._run(q_in[idx], levels[idx])
            out = out.index_copy(0, idx, f.to(out.dtype))
        return out
