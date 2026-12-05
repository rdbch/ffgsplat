"""Pretrained Utonia encoder (Pointcept PTv3, https://github.com/Pointcept/Utonia) as the
point backbone of `LitePtGSModel` (033, `backbone.name=utonia*`), in place of LitePT.

Input: our `Point` with `coord` [N, 3] (training frame) and `feat` [N, 9] = [xyz | rgb |
normal] (`input.backbone_input=utonia`: xyz centred in x / y, floor at z = 0; rgb in [0, 1] as
Utonia's NormalizeColor gives; normals unit or zero). xyz is multiplied by `coord_scale` (the
Utonia frame = training frame x `coord_scale`; Utonia's grid is fixed at 0.01 in its frame) and
used both as the coordinate (voxels, serialization, RoPE) and as the xyz input channels, as
Utonia's own transform does.

Voxels: the points are averaged per 0.01 voxel first (Utonia was pretrained on one point per
voxel, `GridSample`), the encoder runs on the voxels, and its output goes back to every point
of the voxel; per-point detail comes from the model's input skip and image stream.

Output (`.feat`, [N, out_channels] per point, input order): a "hypercolumn" decoder, the sum
over the 5 encoder stages of `Linear_s(stage-s features)` upcast to the voxels (= one Linear on
the concatenated stages, as Utonia's linear-probe features, without materializing the
concatenation). No pretrained decoder exists; this one is new (random init).
"""
import os
import sys

import contextlib
import torch
import torch.nn as nn


class UtoniaBackbone(nn.Module):
    def __init__(
        self,
        name: str = "utonia_small",
        repo: str = "/projects/hpc/radub/GitHub/Utonia",
        ckpt_dir: str = "/projects/hpc/radub/.cache/utonia/ckpt",
        coord_scale: float = 1.0,
        drop_path: float = 0.0,
        out_channels: int = 96,
        pretrained: bool = True,
        enable_flash: bool = True,
        verbose: bool = True,
        grid_size: float = 0.01,
    ):
        super().__init__()
        if repo not in sys.path:
            sys.path.insert(0, repo)
        import utonia  # noqa: E402  (Utonia repo; spconv / torch_scatter / flash_attn from the env)

        local = os.path.join(ckpt_dir, f"{name}.pth")
        # A local file is used as is (no HF request); otherwise downloaded into ckpt_dir.
        ckpt = utonia.model.load(local if os.path.isfile(local) else name, repo_id="Pointcept/Utonia",
                                 download_root=ckpt_dir, ckpt_only=True)
        config = dict(ckpt["config"])
        if not config.get("enc_mode", False):
            raise ValueError(f"{name}: expected an encoder-only checkpoint (enc_mode=True)")
        if config.get("in_channels") != 9:
            raise ValueError(f"{name}: expected in_channels 9 ([coord | color | normal]), got {config.get('in_channels')}")
        config.update(drop_path=drop_path, enable_flash=enable_flash)
        self.encoder = utonia.model.PointTransformerV3(**config)
        if pretrained:
            self.encoder.load_state_dict(ckpt["state_dict"], strict=True)
        # Voxel size of the encoder's tokens in the Utonia frame (036: `backbone.grid_size`; Utonia's
        # own transform uses 0.01). Coordinates (RoPE, xyz input) are unchanged by it.
        self.grid_size = float(grid_size)
        self.coord_scale = coord_scale
        self.stage_channels = list(config["enc_channels"])
        self.out_channels = out_channels
        self.proj = nn.ModuleList(nn.Linear(c, out_channels) for c in self.stage_channels)
        self.name = name
        if verbose:
            n = sum(p.numel() for p in self.encoder.parameters()) / 1e6
            print(f"Utonia backbone {name}: {n:.2f}M encoder params ({'pretrained' if pretrained else 'random init'}), "
                  f"stages {self.stage_channels}, coord_scale {coord_scale}, grid {self.grid_size:g}, drop_path {drop_path}, "
                  f"hypercolumn -> {out_channels}")

    def forward(self, point):
        feat = point.feat
        xyz = feat[:, :3].float() * self.coord_scale
        feat = torch.cat([xyz.to(feat.dtype), feat[:, 3:]], dim=1)

        # One entry per voxel (mean coordinate and input), as Utonia's GridSample-ed input.
        grid = torch.floor(xyz / self.grid_size).long()
        grid = grid - grid.min(0).values
        vgrid, inverse = torch.unique(grid, dim=0, return_inverse=True)
        num_vox = vgrid.shape[0]
        count = torch.zeros(num_vox, device=xyz.device, dtype=torch.float32).index_add_(
            0, inverse, torch.ones_like(xyz[:, 0]))[:, None]
        vcoord = torch.zeros(num_vox, 3, device=xyz.device).index_add_(0, inverse, xyz) / count
        vfeat = torch.zeros(num_vox, feat.shape[1], device=xyz.device).index_add_(0, inverse, feat.float()) / count
        data = {
            "coord": vcoord,
            "grid_coord": vgrid.int(),
            "feat": vfeat.to(feat.dtype),
            "offset": torch.tensor([num_vox], device=xyz.device),
            "grid_size": self.grid_size,
        }
        # (2026-12-05) `backbone.bf16`: encoder + hypercolumn under bf16 autocast, output back to fp32.
        amp = (torch.autocast("cuda", dtype=torch.bfloat16) if getattr(self, "bf16", False) and xyz.is_cuda
               else contextlib.nullcontext())
        with amp:
            out = self.encoder(data)
            acc = self._hypercolumn(out, num_vox)
        point.feat = acc.float()[inverse]
        self.last_num_voxels = num_vox
        return point

    def _hypercolumn(self, out, num_vox):

        # Hypercolumn: deepest stage first, projected, upcast and added stage by stage.
        stages = [out]
        while "pooling_parent" in stages[-1].keys():
            stages.append(stages[-1]["pooling_parent"])
        # stages[0] = deepest (stage 4), stages[-1] = stage 0 (the input voxels).
        if len(stages) != len(self.stage_channels):
            raise RuntimeError(f"Utonia returned {len(stages)} stages, expected {len(self.stage_channels)}")
        acc = None
        for depth, st in enumerate(stages):
            s = len(stages) - 1 - depth
            y = self.proj[s](st.feat)
            if acc is not None:
                y = y + acc
            # `pooling_inverse` (on the pooled point): parent row -> pooled row.
            acc = y[st["pooling_inverse"]] if s > 0 else y
        if acc.shape[0] != num_vox:
            raise RuntimeError(f"hypercolumn has {acc.shape[0]} rows, expected {num_vox} voxels")
        return acc
