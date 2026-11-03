"""Encoder + classification head."""
from __future__ import annotations

import torch
from torch import nn

from .base import BaseEncoder


class ImageClassifier(nn.Module):
    def __init__(self, encoder: BaseEncoder, num_classes: int, dropout: float = 0.0):
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(encoder.out_channels, num_classes)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)
        self._encoder_frozen = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.dropout(self.encoder(x)))

    @property
    def gradcam_layer(self) -> nn.Module:
        return self.encoder.gradcam_layer

    def set_encoder_trainable(self, trainable: bool) -> None:
        """Freeze / unfreeze the encoder. A frozen encoder also keeps its BatchNorm statistics fixed."""
        for p in self.encoder.parameters():
            p.requires_grad = trainable
        self._encoder_frozen = not trainable
        if self._encoder_frozen:
            self.encoder.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self._encoder_frozen:
            self.encoder.eval()
        return self

    def num_parameters(self, trainable_only: bool = False) -> int:
        return sum(p.numel() for p in self.parameters() if (p.requires_grad or not trainable_only))
