"""VGG-19 perceptual loss, as ReSplat / Long-LRM train with (ported from
cvg/resplat `src/loss/perceptual_loss.py`, itself from Crowdsampling-the-Plenoptic-Function).

L1 between the two images (0..255, ImageNet mean removed) and between their VGG-19 features after
conv1_2, conv2_2, conv3_2, conv4_2 and conv5_2, each divided by a fixed constant, summed and divided
by 255. VGG-19 with average instead of max pooling, MatConvNet's ImageNet weights (not torchvision's:
they expect a different input range). This is not LPIPS.

Weights: `imagenet-vgg-verydeep-19.mat` (needs scipy to read) or a `.pt` made from it by
`python -m models.perceptual_loss <in.mat> <out.pt>` (any environment with scipy + torch).
A `.pt` next to the `.mat` (same stem) is used when present.
"""
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vgg19

# Indices of the 16 conv layers in torchvision's `vgg19().features` (= MatConvNet's layer indices).
CONV_LAYERS = (0, 2, 5, 7, 10, 12, 14, 16, 19, 21, 23, 25, 28, 30, 32, 34)
# `features[a:b]` blocks; their outputs are compared (after conv1_2, conv2_2, conv3_2, conv4_2, conv5_2).
BLOCK_BOUNDS = (0, 4, 9, 14, 23, 32)
# Per-block factor on the mean absolute feature difference (ReSplat's constants).
BLOCK_SCALES = (1 / 2.6, 1 / 4.8, 1 / 3.7, 1 / 5.6, 10 / 1.5)
IMAGENET_MEAN_255 = (123.6800, 116.7790, 103.9390)


def load_mat_weights(path):
    """{features index: (weight [out, in, kh, kw], bias [out])} from MatConvNet's VGG-19 `.mat`."""
    try:
        import scipy.io
    except ImportError as e:
        raise ImportError(
            f"reading {path} needs scipy; convert it once where scipy is installed: "
            "python -m models.perceptual_loss <in.mat> <out.pt>, and point "
            "trainer.perceptual_weights at the .pt"
        ) from e
    layers = scipy.io.loadmat(str(path))["layers"][0]
    out = {}
    for idx in CONV_LAYERS:
        weight, bias = layers[idx][0][0][2][0]
        out[idx] = (torch.from_numpy(weight).permute(3, 2, 0, 1).contiguous(),
                    torch.from_numpy(bias).reshape(-1).contiguous())
    return out


def load_weights(path):
    path = Path(path)
    if path.suffix == ".mat" and path.with_suffix(".pt").exists():
        path = path.with_suffix(".pt")
    if not path.exists():
        raise FileNotFoundError(f"perceptual loss weights not found: {path}")
    if path.suffix == ".mat":
        return load_mat_weights(path)
    return torch.load(path, map_location="cpu")


class PerceptualLoss(nn.Module):
    def __init__(self, weights):
        super().__init__()
        features = vgg19().features
        for i, layer in enumerate(features):
            if isinstance(layer, nn.MaxPool2d):
                features[i] = nn.AvgPool2d(kernel_size=2, stride=2)
        loaded = load_weights(weights)
        with torch.no_grad():
            for idx in CONV_LAYERS:
                weight, bias = loaded[idx]
                assert features[idx].weight.shape == weight.shape, (idx, weight.shape)
                features[idx].weight.copy_(weight)
                features[idx].bias.copy_(bias)
        self.blocks = nn.ModuleList(
            nn.Sequential(*features[a:b]) for a, b in zip(BLOCK_BOUNDS[:-1], BLOCK_BOUNDS[1:])
        )
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN_255).reshape(1, 3, 1, 1), persistent=False)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)  # frozen, always eval

    def forward(self, pred, target, half_res=False, bf16=False):
        """`pred`, `target`: [B, 3, H, W] in 0..1. Scalar loss; gradients flow to `pred` only.
        `bf16`: the VGG blocks run under bf16 autocast; the differences and the loss stay fp32."""
        pred, target = pred.float(), target.float()
        if half_res:
            pred = F.interpolate(pred, scale_factor=0.5, mode="bilinear", align_corners=True)
            target = F.interpolate(target, scale_factor=0.5, mode="bilinear", align_corners=True)
        x = pred * 255.0 - self.mean
        with torch.no_grad():
            y = target * 255.0 - self.mean
        loss = (x - y).abs().mean()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            for block, scale in zip(self.blocks, BLOCK_SCALES):
                x = block(x)
                with torch.no_grad():
                    y = block(y)
                loss = loss + scale * (x.float() - y.float()).abs().mean()
        return loss / 255.0


if __name__ == "__main__":
    import sys

    src, dst = sys.argv[1], sys.argv[2]
    torch.save(load_mat_weights(src), dst)
    print(f"wrote {dst}")
