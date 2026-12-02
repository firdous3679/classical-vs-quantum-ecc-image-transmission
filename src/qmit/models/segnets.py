"""Segmentation networks for Experiment A (moving-region work package, D53).

Sender: small U-Net from scratch (4 down-sampling levels, 16-32-64-128-256 channels, BatchNorm + ReLU).
Evaluator: FPN decoder on an ImageNet EfficientNet-B0 encoder (first layer summed to 1 channel, as the classifiers).
Both take (N, 1, H, W) in [0, 1] and return one logit per pixel (N, 1, H, W).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from .nets import Normalise, _grey_conv


def _block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, base: int = 16, levels: int = 4):
        super().__init__()
        ch = [base * 2 ** k for k in range(levels + 1)]          # 16, 32, 64, 128, 256
        self.norm = Normalise()
        self.down = nn.ModuleList([_block(1, ch[0])] + [_block(ch[k - 1], ch[k]) for k in range(1, levels + 1)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[k], ch[k - 1], 2, stride=2) for k in range(levels, 0, -1)])
        self.dec = nn.ModuleList([_block(2 * ch[k - 1], ch[k - 1]) for k in range(levels, 0, -1)])
        self.head = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        x = self.norm(x)
        skips = []
        for k, d in enumerate(self.down):
            x = d(x if k == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([up(x), skips.pop()], 1))
        return self.head(x)


class FPNEfficientNetB0(nn.Module):
    """FPN on EfficientNet-B0 features at strides 4, 8, 16, 32; fused at stride 4, upsampled to the input size."""
    TAPS = (2, 3, 5, 7)                 # features[i] outputs: 24 ch /4, 40 ch /8, 112 ch /16, 320 ch /32

    def __init__(self, pretrained: bool = True, width: int = 64):
        super().__init__()
        m = models.efficientnet_b0(weights="IMAGENET1K_V1" if pretrained else None)
        m.features[0][0] = _grey_conv(m.features[0][0], pretrained=pretrained)
        self.norm = Normalise()
        self.features = m.features[:8]
        chans = [24, 40, 112, 320]
        self.lat = nn.ModuleList([nn.Conv2d(c, width, 1) for c in chans])
        self.smooth = nn.ModuleList([nn.Sequential(nn.Conv2d(width, width, 3, padding=1, bias=False),
                                                   nn.BatchNorm2d(width), nn.ReLU(inplace=True)) for _ in chans])
        self.head = nn.Sequential(nn.Conv2d(4 * width, width, 3, padding=1, bias=False), nn.BatchNorm2d(width),
                                  nn.ReLU(inplace=True), nn.Conv2d(width, 1, 1))

    def forward(self, x):
        size = x.shape[-2:]
        h = self.norm(x)
        feats = []
        for i, f in enumerate(self.features):
            h = f(h)
            if i in self.TAPS:
                feats.append(h)
        lat = [l(f) for l, f in zip(self.lat, feats)]
        for k in range(len(lat) - 2, -1, -1):                     # top-down pathway
            lat[k] = lat[k] + F.interpolate(lat[k + 1], size=lat[k].shape[-2:], mode="nearest")
        p = [s(l) for s, l in zip(self.smooth, lat)]
        s4 = p[0].shape[-2:]
        fused = torch.cat([p[0]] + [F.interpolate(q, size=s4, mode="bilinear", align_corners=False) for q in p[1:]], 1)
        return F.interpolate(self.head(fused), size=size, mode="bilinear", align_corners=False)


def build_segmenter(arch: str, pretrained: bool = True) -> nn.Module:
    if arch == "unet_small":
        return UNet()
    if arch == "fpn_efficientnet_b0":
        return FPNEfficientNetB0(pretrained)
    raise ValueError(arch)
