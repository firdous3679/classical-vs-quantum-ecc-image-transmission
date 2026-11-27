"""Sender (ResNet-18) and evaluator (DenseNet-121) networks for greyscale input.

Sender: torchvision ResNet-18 with a block-aligned stem. The first conv keeps
its pretrained 7x7 weights but uses stride 1, and the max-pool is removed.
The remaining network halves the grid three times (stride 8 in total), so the
last feature map has exactly one cell per 8x8 image block:
64 px -> 8x8 grid, 128 px -> 16x16 grid. Grad-CAM is read from `layer4`.

Evaluator: standard torchvision DenseNet-121 (unchanged strides).
Second evaluator (Stage 7b): standard torchvision EfficientNet-B0 (unchanged strides).

Both take 1-channel input. The pretrained RGB first-layer filters are summed
over the colour channels, which gives the same response to a grey image
copied into R, G and B.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

# ImageNet mean/std averaged over RGB, used for the single grey channel.
GREY_MEAN, GREY_STD = 0.449, 0.226


def _grey_conv(conv: nn.Conv2d, stride=None, pretrained=True) -> nn.Conv2d:
    new = nn.Conv2d(1, conv.out_channels, conv.kernel_size,
                    stride=conv.stride if stride is None else stride,
                    padding=conv.padding, bias=conv.bias is not None)
    if pretrained:
        with torch.no_grad():
            new.weight.copy_(conv.weight.sum(dim=1, keepdim=True))
    return new


class Normalise(nn.Module):
    """uint8-scaled input in [0,1] -> standardised."""
    def forward(self, x):
        return (x - GREY_MEAN) / GREY_STD


def resnet18_block_aligned(num_classes: int, pretrained: bool = True) -> nn.Module:
    m = models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
    m.conv1 = _grey_conv(m.conv1, stride=1, pretrained=pretrained)
    m.maxpool = nn.Identity()
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return nn.Sequential(Normalise(), m)


def densenet121(num_classes: int, pretrained: bool = True) -> nn.Module:
    m = models.densenet121(weights="IMAGENET1K_V1" if pretrained else None)
    m.features.conv0 = _grey_conv(m.features.conv0, pretrained=pretrained)
    m.classifier = nn.Linear(m.classifier.in_features, num_classes)
    return nn.Sequential(Normalise(), m)


def efficientnet_b0(num_classes: int, pretrained: bool = True) -> nn.Module:
    m = models.efficientnet_b0(weights="IMAGENET1K_V1" if pretrained else None)
    m.features[0][0] = _grey_conv(m.features[0][0], pretrained=pretrained)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    return nn.Sequential(Normalise(), m)


def build_model(arch: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if arch == "resnet18_block_aligned":
        return resnet18_block_aligned(num_classes, pretrained)
    if arch == "densenet121":
        return densenet121(num_classes, pretrained)
    if arch == "efficientnet_b0":
        return efficientnet_b0(num_classes, pretrained)
    raise ValueError(arch)


def sender_cam_layer(model: nn.Module) -> nn.Module:
    """Layer whose activations Grad-CAM uses (sender only)."""
    return model[1].layer4
