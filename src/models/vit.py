"""Compact Vision Transformer trained from scratch on 28x28 images."""

from __future__ import annotations

import torch
import torch.nn as nn


class CompactViT(nn.Module):
    def __init__(self, num_classes: int = 24, patch_size: int = 4, dim: int = 128,
                 depth: int = 6, heads: int = 4, mlp_ratio: int = 2, dropout: float = 0.1):
        super().__init__()
        n_patches = (28 // patch_size) ** 2
        self.patch = nn.Conv2d(1, dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.randn(1, n_patches + 1, dim) * 0.02)
        self.dropout = nn.Dropout(dropout)

        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim * mlp_ratio,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, num_classes))
        self.feature_dim = dim

    def forward_features(self, x):
        x = self.patch(x).flatten(2).transpose(1, 2)  # B, N, D
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        x = self.encoder(self.dropout(x))
        return self.norm(x[:, 0])

    def forward(self, x):
        return self.head(self.forward_features(x))
