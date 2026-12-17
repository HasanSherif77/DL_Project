"""Open-source colouriser adapter (offline: a fake network replaces the real one)."""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation import open_source_colorizer as OSC  # noqa: E402


class FakeNet(torch.nn.Module):
    """Same interface as the real model: L in 0..100 at 256 x 256 -> ab in Lab units."""

    def forward(self, L):
        assert L.shape[1:] == (1, 256, 256) and L.max() > 1
        return torch.cat([torch.full_like(L, 55.0), torch.full_like(L, -220.0)], dim=1)


def test_adapter_scale_and_size():
    out = OSC.OpenSourceColorizer(FakeNet())(torch.rand(2, 1, 64, 96) * 100)
    assert out.shape == (2, 2, 64, 96)
    assert torch.allclose(out[:, 0], torch.tensor(0.5)) and torch.allclose(out[:, 1], torch.tensor(-1.0))


def test_missing_package_is_skipped(monkeypatch):
    monkeypatch.setitem(sys.modules, "colorizers", None)                 # makes the import fail
    assert OSC.load_open_source_colorizer(torch.device("cpu")) is None
