"""Pretrained CNN / ViT backbones adapted to 28x28 grayscale input."""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as tvm


def _freeze(module, freeze: bool):
    for p in module.parameters():
        p.requires_grad = not freeze
    if freeze:
        module.eval()


def build_backbone(name: str, pretrained: bool = True, small_stem: bool = False):
    """Returns (backbone, feature_dim, input_kind).

    input_kind is 'rgb224' (upscale + replicate channels) or 'rgb28'
    (small stem that accepts 28x28 directly, ResNet only).
    """
    weights = "DEFAULT" if pretrained else None
    name = name.lower()

    if name == "resnet50":
        m = tvm.resnet50(weights=weights)
        m.fc = nn.Identity()
        if small_stem:
            m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            m.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
            return m, 2048, "rgb28"
        return m, 2048, "rgb224"

    if name == "convnext_tiny":
        m = tvm.convnext_tiny(weights=weights)
        m.classifier[2] = nn.Identity()
        m.features[0][0] = nn.Conv2d(3, 96, kernel_size=4, stride=4)
        return m, 768, "rgb224"

    if name == "vit_b_16":
        m = tvm.vit_b_16(weights=weights)
        m.heads = nn.Identity()
        return m, 768, "rgb224"

    raise ValueError(f"Unknown backbone: {name}")


class BackboneClassifier(nn.Module):
    def __init__(self, name: str, num_classes: int = 24, pretrained: bool = True,
                 freeze_backbone: bool = True, small_stem: bool = False):
        super().__init__()
        self.backbone, self.feature_dim, self.input_kind = build_backbone(
            name, pretrained=pretrained, small_stem=small_stem
        )
        self.head = nn.Linear(self.feature_dim, num_classes)
        _freeze(self.backbone, freeze_backbone)

    def forward_features(self, x):
        if self.input_kind == "rgb224":
            x = nn.functional.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            x = x.repeat(1, 3, 1, 1)
        else:
            x = x.repeat(1, 3, 1, 1)
        # ViT needs a 3-channel 224 input; handled by input_kind=='rgb224'
        return self.backbone(x)

    def forward(self, x):
        return self.head(self.forward_features(x))

    def set_frozen(self, freeze: bool):
        _freeze(self.backbone, freeze)
