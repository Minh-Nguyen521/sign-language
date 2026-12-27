"""Concept-based models: CBM, Concept Embedding Model, DCR-lite.

All variants share a SmallCNN feature extractor and predict C binary concepts
from the image; the task head differs:
  - cbm: linear classifier on concept probabilities (classic bottleneck)
  - cem: concept embeddings + MLP task head (Concept Embedding Model)
  - dcr: learnable differentiable rules over concept truth degrees
         (simplified Deep Concept Reasoner)
"""

from __future__ import annotations

import torch
import torch.nn as nn

from concepts.spec import NUM_CONCEPTS
from models.cnn import SmallCNN


class ConceptModel(nn.Module):
    def __init__(self, variant: str = "cbm", num_classes: int = 24,
                 concept_dim: int = 32, num_rules: int = 64):
        super().__init__()
        self.variant = variant
        self.encoder = SmallCNN(num_classes=num_classes)
        self.encoder.classifier = nn.Identity()
        fd = self.encoder.feature_dim
        self.concept_head = nn.Linear(fd, NUM_CONCEPTS)
        self.num_concepts = NUM_CONCEPTS

        if variant == "cbm":
            self.task_head = nn.Linear(NUM_CONCEPTS, num_classes)
        elif variant == "cem":
            self.concept_dim = concept_dim
            self.pos_emb = nn.Parameter(torch.randn(NUM_CONCEPTS, concept_dim) * 0.1)
            self.neg_emb = nn.Parameter(torch.randn(NUM_CONCEPTS, concept_dim) * 0.1)
            self.task_head = nn.Sequential(
                nn.Linear(NUM_CONCEPTS * concept_dim, 128), nn.ReLU(),
                nn.Dropout(0.2), nn.Linear(128, num_classes)
            )
        elif variant == "dcr":
            self.num_rules = num_rules
            # Each rule selects literals (concept or its negation) via softmax attention;
            # rule firing = differentiable conjunction (weighted geometric mean of literals).
            self.rule_attn = nn.Parameter(torch.randn(num_rules, 2 * NUM_CONCEPTS) * 0.02)
            self.rule_to_class = nn.Linear(num_rules, num_classes)
            self.temperature = 4.0
        else:
            raise ValueError(f"Unknown variant: {variant}")

    def forward(self, x):
        feats = self.encoder(x)
        concept_logits = self.concept_head(feats)
        concept_probs = torch.sigmoid(concept_logits)

        if self.variant == "cbm":
            logits = self.task_head(concept_probs)
        elif self.variant == "cem":
            emb = (concept_probs.unsqueeze(-1) * self.pos_emb
                   + (1 - concept_probs.unsqueeze(-1)) * self.neg_emb)
            logits = self.task_head(emb.flatten(1))
        else:
            # rule firing: soft AND = geometric mean of selected literals
            vals = torch.cat([concept_probs, 1 - concept_probs], dim=1)  # (B, 2C)
            log_vals = torch.log(vals.clamp(1e-4, 1 - 1e-4))
            attn = torch.softmax(self.rule_attn * self.temperature, dim=1)  # (R, 2C)
            rule_truth = torch.exp((log_vals.unsqueeze(1) * attn.unsqueeze(0)).sum(-1))
            logits = self.rule_to_class(rule_truth)

        return logits, concept_logits
