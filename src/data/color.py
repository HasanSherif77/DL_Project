"""sRGB <-> CIE Lab conversion in PyTorch (differentiable, runs on the GPU, batched).

Why Lab for colourisation?
  * L (lightness, 0..100) IS the grayscale image, so the model never has to reproduce it: the input
    is L and the model only predicts the two colour channels a and b. This removes one third of the
    output and guarantees the colourised image keeps exactly the input's structure and brightness.
  * a (green <-> red) and b (blue <-> yellow) are roughly perceptually uniform, so an L1 loss on ab
    is closer to "how different do the colours look" than an L1 loss on RGB.

Formulas: sRGB (D65 white) -> linear RGB -> XYZ -> Lab, and the exact inverse.
"""
from __future__ import annotations

import torch

AB_SCALE = 110.0  # |a|, |b| of real images stay below ~110 -> ab / 110 lies in [-1, 1]

_RGB2XYZ = torch.tensor([[0.412453, 0.357580, 0.180423],
                         [0.212671, 0.715160, 0.072169],
                         [0.019334, 0.119193, 0.950227]])
_XYZ2RGB = torch.linalg.inv(_RGB2XYZ)
_WHITE = torch.tensor([0.950456, 1.0, 1.088754])
_EPS = 0.008856
_KAPPA = 7.787


def _mix(m: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Apply a 3x3 matrix to the channel dimension of ``x`` [B,3,H,W] (always in float32: the cube
    roots and powers below lose too much precision in float16 under mixed precision)."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        return torch.einsum("ij,bjhw->bihw", m.to(x.device, torch.float32), x.float())


def rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """``rgb`` in [0,1], shape [B,3,H,W] -> Lab [B,3,H,W] (L in 0..100, a/b roughly -110..110)."""
    rgb = rgb.float().clamp(0, 1)
    lin = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = _mix(_RGB2XYZ, lin) / _WHITE.to(rgb.device).view(1, 3, 1, 1)
    f = torch.where(xyz > _EPS, xyz.clamp(min=1e-8) ** (1 / 3), _KAPPA * xyz + 16 / 116)
    fx, fy, fz = f[:, 0:1], f[:, 1:2], f[:, 2:3]
    L = 116 * fy - 16
    a = 500 * (fx - fy)
    b = 200 * (fy - fz)
    return torch.cat([L, a, b], dim=1)


def lab_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    """Lab [B,3,H,W] -> sRGB in [0,1] (values outside the sRGB gamut are clipped)."""
    lab = lab.float()
    L, a, b = lab[:, 0:1], lab[:, 1:2], lab[:, 2:3]
    fy = (L + 16) / 116
    fx = fy + a / 500
    fz = fy - b / 200
    f = torch.cat([fx, fy, fz], dim=1)
    xyz = torch.where(f > 0.206893, f ** 3, (f - 16 / 116) / _KAPPA)
    xyz = xyz * _WHITE.to(lab.device).view(1, 3, 1, 1)
    lin = _mix(_XYZ2RGB, xyz).clamp(min=0)
    rgb = torch.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin.clamp(min=1e-8) ** (1 / 2.4) - 0.055)
    return rgb.clamp(0, 1)


def split_lab(rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """RGB batch -> (L in [0,100] [B,1,H,W], ab normalised to [-1,1] [B,2,H,W])."""
    lab = rgb_to_lab(rgb)
    return lab[:, :1], lab[:, 1:] / AB_SCALE


def merge_lab(L: torch.Tensor, ab_norm: torch.Tensor) -> torch.Tensor:
    """(L [0,100], normalised ab) -> RGB in [0,1]."""
    return lab_to_rgb(torch.cat([L, ab_norm * AB_SCALE], dim=1))


def to_grayscale_rgb(L: torch.Tensor) -> torch.Tensor:
    """The grayscale INPUT the user sees: L as a 3-channel image in [0,1]."""
    return lab_to_rgb(torch.cat([L, torch.zeros_like(L), torch.zeros_like(L)], dim=1))
