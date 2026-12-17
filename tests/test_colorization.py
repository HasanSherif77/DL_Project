"""Colourisation U-Net on every encoder (offline, CPU)."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.colorization import ColorizationModel  # noqa: E402
from src.models.registry import available_encoders, build_encoder  # noqa: E402


@pytest.mark.parametrize("name", available_encoders())
def test_unet_output_shape_for_every_encoder(name):
    enc = build_encoder({"name": name, "pretrained": False, "scratch": {"widths": [8, 16, 32, 64], "blocks": [1, 1, 1, 1],
                                                                       "stem_channels": 8}})
    pyr = enc.forward_pyramid(torch.zeros(1, 3, 64, 64))
    assert pyr[-1].shape[1] == enc.out_channels                      # last level = the classification features
    model = ColorizationModel(enc, (16, 16, 8, 8))
    out = model(torch.rand(2, 1, 72, 96) * 100)                      # odd size: not a multiple of 32
    assert out.shape == (2, 2, 72, 96) and out.abs().max() <= 1.0
