"""(041) Spatial neck between the per-point fusion and the Gaussian heads (`head.neck=utonia`):
Utonia's own serialized patch attention (3-D RoPE, flash attention; `GitHub/Utonia/utonia/model.py`
`SerializedAttention`) on the fused per-point stream, so that points see each other after the image has
been read. Nothing here is pretrained.

    h [N, d] (fused points)                       d = the fusion's width
    v = mean of h per `grid_size` voxel           [Nv, d]   (one row per voxel, Utonia's voxel size by default)
    x = Linear(v)                                 [Nv, w]   w = `neck_dim` (only if w != d); w / heads must be a
                                                            multiple of 6 (RoPE)
    stages x {  L: `local_depth` blocks, patches of `patch_size` voxels along the serialization curves
                G (between two L stages): pool the voxels of every `global_stride`^3 cell into one token
                   (Linear -> max / mean -> LN -> GELU, as Utonia's GridPooling), `global_depth` blocks whose
                   patch (`global_patch_size`) normally holds every token of the scene (global attention),
                   then x = x + Linear(LN(token))[cell of the voxel]  }
    return h + Linear(x - x_in)[voxel of the point]   every point keeps its own h; the neck adds its voxel's
                                                      update (the Linear, without bias, only if w != d)

Block (`conv=False`, the default): attention only, no convolution:
    x = x + Attn(LN(x));  x = x + MLP(LN(x))      Utonia's SerializedAttention and MLP (w -> mlp_ratio * w -> w)
`conv=True`: Utonia's full `Block` instead, i.e. the same with a sparse 3x3x3 conv positional encoding in
front (27 * w^2 parameters per block; needs spconv).

The cells of the G stages are the same in every stage (computed once per forward); each stage pools the
current features again with its own weights.

Coordinates: the attention's RoPE reads `point.coord`. The voxels' coordinates are multiplied by `rope_scale`
(tokens: `global_rope_scale`), so the RoPE frequencies (1 ... `rope_base`^-(5/6) rad per unit) resolve
voxel-level offsets in the L blocks and cell-level offsets in the G blocks.

Memory: every block (and every G stage) is one gradient checkpoint (`grad_checkpoint`): only its input
[Nv, w] is kept for backward. The serialization orders are shuffled once per forward (outside the
checkpoints), as in Utonia (`shuffle_orders`), in eval too.
"""
import sys

import contextlib
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


class _AttnBlock(nn.Module):
    """Pre-norm attention block without convolution, from Utonia's own parts:
    x = x + SerializedAttention(LN(x)); x = x + MLP(LN(x)). Takes and returns a Utonia `Point`."""

    def __init__(self, attn_cls, mlp_cls, dim, heads, patch_size, mlp_ratio, order_index, enable_flash, rope_base):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        # Flash attention needs the upcast flags off (asserted in Utonia's SerializedAttention).
        self.attn = attn_cls(channels=dim, num_heads=heads, patch_size=patch_size, order_index=order_index,
                             enable_flash=enable_flash, upcast_attention=False, upcast_softmax=False,
                             rope_base=rope_base)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = mlp_cls(in_channels=dim, hidden_channels=int(dim * mlp_ratio), out_channels=dim)

    def forward(self, point):
        x = point.feat
        point.feat = self.norm1(x)
        x = x + self.attn(point).feat
        x = x + self.mlp(self.norm2(x))
        point.feat = x
        return point


class UtoniaNeck(nn.Module):
    def __init__(self, dim, repo, heads=8, stages=3, local_depth=2, global_depth=2, grid_size=0.04,
                 global_stride=8, patch_size=1024, global_patch_size=8192, mlp_ratio=2.0,
                 rope_base=10.0, rope_scale=7.5, global_rope_scale=1.0, pool="max",
                 order=("z", "z-trans", "hilbert", "hilbert-trans"), shuffle_orders=True,
                 enable_flash=True, grad_checkpoint=True, conv=False, neck_dim=None):
        super().__init__()
        width = int(neck_dim) if neck_dim else int(dim)
        if width % heads or (width // heads) % 6:
            raise ValueError(f"neck: width {width} / heads {heads} must be an integer multiple of 6 "
                             f"(Utonia's 3-D RoPE), e.g. 120 = 4 x 30, 144 = 8 x 18 or 288 = 8 x 36")
        if stages < 1 or local_depth < 0 or global_depth < 0 or local_depth + global_depth == 0:
            raise ValueError(f"neck: stages {stages}, local_depth {local_depth}, global_depth {global_depth}")
        if pool not in ("max", "mean"):
            raise ValueError(f"neck: pool must be max or mean, got {pool!r}")
        if grid_size <= 0 or global_stride < 1:
            raise ValueError(f"neck: grid_size {grid_size}, global_stride {global_stride}")
        if repo not in sys.path:
            sys.path.insert(0, repo)
        import torch_scatter  # noqa: E402
        from utonia.model import MLP, Block, SerializedAttention  # noqa: E402  (Utonia repo)
        from utonia.structure import Point  # noqa: E402

        self._Point, self._segment_csr = Point, torch_scatter.segment_csr
        self.dim, self.width, self.stages = int(dim), width, stages
        self.conv = bool(conv)
        self.grid_size, self.global_stride = float(grid_size), int(global_stride)
        self.rope_scale, self.global_rope_scale = float(rope_scale), float(global_rope_scale)
        self.pool = pool
        self.order = list(order)
        self.shuffle_orders = shuffle_orders
        self.grad_checkpoint = grad_checkpoint

        def block(index, patch, key):
            if self.conv:
                return Block(channels=width, num_heads=heads, patch_size=patch, mlp_ratio=mlp_ratio, drop_path=0.0,
                             order_index=index % len(self.order), cpe_indice_key=key, enable_flash=enable_flash,
                             upcast_attention=False, upcast_softmax=False, rope_base=rope_base)
            return _AttnBlock(SerializedAttention, MLP, width, heads, patch, mlp_ratio, index % len(self.order),
                              enable_flash, rope_base)

        # Into / out of the neck's own width (nothing when it is the stream's).
        self.in_proj = self.out_proj = None
        if width != self.dim:
            self.in_proj = nn.Linear(self.dim, width)
            self.out_proj = nn.Linear(width, self.dim, bias=False)
        # L stages: consecutive blocks walk through the serialization orders (also across stages).
        self.local = nn.ModuleList(
            nn.ModuleList(block(s * local_depth + i, patch_size, "neck_local") for i in range(local_depth))
            for s in range(stages))
        # G stages, one between every two L stages.
        num_global = stages - 1 if global_depth > 0 else 0
        self.pool_proj = nn.ModuleList(nn.Linear(width, width) for _ in range(num_global))
        self.pool_norm = nn.ModuleList(nn.LayerNorm(width) for _ in range(num_global))
        self.pool_act = nn.GELU()
        self.global_blocks = nn.ModuleList(
            nn.ModuleList(block(s * global_depth + i, global_patch_size, "neck_global") for i in range(global_depth))
            for s in range(num_global))
        self.read_norm = nn.ModuleList(nn.LayerNorm(width) for _ in range(num_global))
        self.read_proj = nn.ModuleList(nn.Linear(width, width) for _ in range(num_global))
        # Utonia's init (PointTransformerV3._init_weights): Linears and sparse-conv kernels.
        for m in self.modules():
            w = getattr(m, "weight", None)
            if isinstance(m, nn.Linear) or (w is not None and w.ndim == 5):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Last forward's sizes (logging).
        self.last_num_voxels = None
        self.last_num_tokens = None

    def _run_block(self, blk, point, feat):
        """One block on `point`'s structure with `feat` [n, w] as its features."""
        point.feat = feat
        if self.conv:
            point.sparse_conv_feat = point.sparse_conv_feat.replace_feature(feat)
        return blk(point).feat

    def _global(self, s, tokens, indices, idx_ptr, cluster, v):
        """G stage `s`: pool the voxels into the cell tokens, attend, read each voxel's token back."""
        t = self._segment_csr(self.pool_proj[s](v)[indices], idx_ptr, reduce=self.pool)
        t = self.pool_act(self.pool_norm[s](t))
        for blk in self.global_blocks[s]:
            t = self._run_block(blk, tokens, t)
        return v + self.read_proj[s](self.read_norm[s](t))[cluster]

    def _ckpt(self, fn, feat):
        if self.grad_checkpoint and torch.is_grad_enabled() and feat.requires_grad:
            return checkpoint(fn, feat, use_reentrant=False)
        return fn(feat)

    def forward(self, h, coord):
        """h [N, d]: the fused per-point stream; coord [N, 3]: the points (training frame) -> [N, d]."""
        if h.shape[1] != self.dim:
            raise ValueError(f"neck: got {h.shape[1]} channels, built for {self.dim}")
        Point = self._Point
        dev, n = h.device, h.shape[0]
        with torch.no_grad():
            xyz = coord.detach().float()
            grid = torch.floor((xyz - xyz.min(0).values) / self.grid_size).long()
            vgrid, inverse = torch.unique(grid, dim=0, return_inverse=True)
            nv = vgrid.shape[0]
            count = torch.zeros(nv, device=dev).index_add_(0, inverse, torch.ones(n, device=dev))[:, None]
            vcoord = torch.zeros(nv, 3, device=dev).index_add_(0, inverse, xyz) / count
        # One row per voxel: the mean of its points' features, in the neck's width.
        v_in = torch.zeros(nv, self.dim, device=dev, dtype=h.dtype).index_add_(0, inverse, h) / count.to(h.dtype)
        if self.in_proj is not None:
            v_in = self.in_proj(v_in)
        point = Point(coord=vcoord * self.rope_scale, grid_coord=vgrid.int(), feat=v_in,
                      offset=torch.tensor([nv], device=dev), grid_size=self.grid_size)
        point.serialization(order=self.order, shuffle_orders=self.shuffle_orders)
        if self.conv:
            point.sparsify()
        tokens = None
        if len(self.global_blocks):
            with torch.no_grad():
                cell = torch.div(vgrid, self.global_stride, rounding_mode="floor")
                tgrid, cluster, tcount = torch.unique(cell, dim=0, sorted=True, return_inverse=True,
                                                      return_counts=True)
                nt = tgrid.shape[0]
                # Voxels sorted by cell + the cells' row pointers (torch_scatter.segment_csr).
                indices = torch.sort(cluster).indices
                idx_ptr = torch.cat([tcount.new_zeros(1), torch.cumsum(tcount, dim=0)])
                tcoord = self._segment_csr(vcoord[indices], idx_ptr, reduce="mean")
            tokens = Point(coord=tcoord * self.global_rope_scale, grid_coord=tgrid.int(),
                           feat=v_in.new_zeros(nt, self.width), offset=torch.tensor([nt], device=dev),
                           grid_size=self.grid_size * self.global_stride)
            tokens.serialization(order=self.order, shuffle_orders=self.shuffle_orders)
            if self.conv:
                tokens.sparsify()
            self.last_num_tokens = nt
        self.last_num_voxels = nv

        # (2026-12-05) `head.neck_bf16`: the blocks under bf16 autocast (the checkpoints recompute under it too).
        amp = (torch.autocast("cuda", dtype=torch.bfloat16) if getattr(self, "bf16", False) and h.is_cuda
               else contextlib.nullcontext())
        with amp:
            delta = self._blocks(v_in, point, tokens, indices if tokens is not None else None,
                                 idx_ptr if tokens is not None else None, cluster if tokens is not None else None)
        return h + delta.to(h.dtype)[inverse]

    def _blocks(self, v_in, point, tokens, indices, idx_ptr, cluster):
        v = v_in
        for s in range(self.stages):
            for blk in self.local[s]:
                v = self._ckpt(lambda f, b=blk: self._run_block(b, point, f), v)
            if tokens is not None and s < self.stages - 1:
                v = self._ckpt(lambda f, s=s: self._global(s, tokens, indices, idx_ptr, cluster, f), v)
        delta = v - v_in
        if self.out_proj is not None:
            delta = self.out_proj(delta)
        return delta
