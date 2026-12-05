from dataclasses import dataclass, field
from typing import Dict, Optional

from data.augment import AugmentConfig
from data.image_augment import ImageAugmentConfig
from data.edgs_points import InputConfig
from core.trainer import BackboneConfig, DataConfig, HeadConfig, ModelConfig, TrainerConfig, WandbConfig


@dataclass
class OptimizerConfig:
    """AdamW or Muon + one-cycle LR schedule: linear warmup to `lr`, then cosine decay."""

    # "adamw": AdamW on every parameter. "muon": Muon (`others/muon_optimizer.py`)
    # on the backbone's / feature MLP's hidden `nn.Linear` weights, AdamW on the
    # rest (biases, norms, sparse-conv kernels, first feature-MLP layer, GS head);
    # see `Trainer.build_optimizer`.
    name: str = "adamw"
    # Peak learning rate (reached at the end of warmup).
    lr: float = 1e-3
    # Muon only. Peak LR of the Muon groups; None = `lr`. With
    # `muon_update_scale=moonlight` Muon's update RMS is ~0.2 x lr, close to
    # AdamW's, so the two can share `lr`.
    muon_lr: Optional[float] = None
    # Muon only: "moonlight" | "keller" | "none" (see `Muon`).
    muon_update_scale: str = "moonlight"
    muon_momentum: float = 0.95
    muon_polar_steps: int = 6
    # (039) Muon on every weight it can take, not only the hidden Linears: the Utonia
    # hypercolumn projections, the image MLP's first layer, Utonia's sparse-conv kernels (CPE,
    # flattened [out, k^3 * in]), ConvNeXt's pointwise Linears + stage-2 downsampling conv, the
    # full-resolution stem's hidden convs. Stays on AdamW: input layers (Utonia embedding, ConvNeXt
    # patchify stem, the stem's first conv, feature MLP / skip inputs), the GS head outputs,
    # depthwise convs, norms / gains / biases. Pretrained parts keep their lr multipliers.
    muon_extend: bool = False
    # Decoupled weight decay; kept minimal (per-scene fitting, nothing to
    # regularize towards). 0 disables it.
    weight_decay: float = 1e-6
    # Fraction of `trainer.num_steps` spent warming up.
    warmup_pct: float = 0.05
    # LR at the start of warmup and at the last step, as fractions of `lr`.
    warmup_start_ratio: float = 0.1
    final_lr_ratio: float = 0.01
    # (2026-12-05) LR schedule. "onecycle" (default, as before): warmup over `warmup_pct`, then cosine to
    # `final_lr_ratio` over `trainer.num_steps`. "wsd" (warmup-stable-decay): linear warmup from
    # `warmup_start_ratio` over `warmup_steps` (0 = warmup_pct x num_steps), the peak LR held constant, then
    # a decay over the last `decay_frac` of num_steps down to `final_lr_ratio` at the last step, shaped by
    # `decay_shape`: "1-sqrt" (Hagele et al. 2024) | "linear" | "cos". Same factor for every group.
    schedule: str = "onecycle"
    warmup_steps: int = 0
    decay_frac: float = 0.325
    decay_shape: str = "1-sqrt"
    # wsd + Muon only: the Utonia encoder's groups (tags encoder_*) ramp linearly from 0 to their LR over
    # this many steps after `backbone.freeze_steps` instead of starting at full LR. 0 = off.
    encoder_ramp_steps: int = 0
    # Max global grad norm of the model's weights; 0 disables clipping.
    grad_clip: float = 1.0
    # (036, Muon only) `grad_clip` applied to each optimizer group on its own instead of
    # globally: a spike in one group does not shrink every group's step.
    grad_clip_per_group: bool = False
    # (036, Muon only, needs `head.split`) LR multipliers of the GS head's output groups:
    # keys scales, quats, opacities, sh0, shN, offsets (the offset head); missing = 1.
    head_lr_mult: Dict[str, float] = field(default_factory=dict)
    # (036, Muon only) Decoupled weight decay of the fusion MLPs' weight matrices
    # (`head_mlp`, `image_mlp`); None = `weight_decay`.
    fusion_weight_decay: Optional[float] = None


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    # Point backbone: LitePT (`model`, default) or a pretrained Utonia encoder (033).
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    head: HeadConfig = field(default_factory=HeadConfig)
    data: DataConfig = field(default_factory=DataConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)
    # Train-time scene augmentation; disabled by default (single-scene overfit).
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    # (037) Image-level augmentation (point RGB / reference views / targets); off by default.
    # Its own section, so it is not part of the DL3DV scene-cache key.
    augment_image: ImageAugmentConfig = field(default_factory=ImageAugmentConfig)
    # Input points / per-point features; defaults = MCMC reference means + rgb.
    input: InputConfig = field(default_factory=InputConfig)
