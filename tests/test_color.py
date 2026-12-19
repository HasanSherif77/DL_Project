"""Lab colour space and colourisation metrics (offline, CPU)."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.color import lab_to_rgb, merge_lab, rgb_to_lab, split_lab  # noqa: E402
from src.evaluation.colorization_metrics import batch_colorization_metrics  # noqa: E402


def test_lab_known_values_and_roundtrip():
    red = rgb_to_lab(torch.tensor([1.0, 0, 0]).view(1, 3, 1, 1)).flatten()
    assert red.tolist() == pytest.approx([53.24, 80.09, 67.20], abs=0.05)   # reference sRGB red in Lab (D65)
    white = rgb_to_lab(torch.ones(1, 3, 1, 1)).flatten()
    assert white.tolist() == pytest.approx([100.0, 0.0, 0.0], abs=0.01)
    x = torch.rand(2, 3, 8, 8)
    assert torch.allclose(lab_to_rgb(rgb_to_lab(x)), x, atol=1e-4)
    L, ab = split_lab(x)
    assert L.shape == (2, 1, 8, 8) and ab.abs().max() <= 1.0 and torch.allclose(merge_lab(L, ab), x, atol=1e-4)


def test_colorization_metrics_perfect_and_gray():
    x = torch.rand(2, 3, 16, 16)
    L, ab = split_lab(x)
    perfect = batch_colorization_metrics(x, x, ab, ab)
    assert perfect["mae"].max() < 1e-4 and perfect["ssim"].min() > 0.999 and perfect["psnr"].min() > 60
    gray = batch_colorization_metrics(merge_lab(L, torch.zeros_like(ab)), x, torch.zeros_like(ab), ab)
    assert gray["psnr"].max() < perfect["psnr"].min()
