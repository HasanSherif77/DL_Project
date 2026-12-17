"""Colourisation metrics (all computed per image, then averaged over the dataset).

* PSNR (dB)   - Peak Signal-to-Noise Ratio of the colourised RGB image vs the original:
                10*log10(1 / MSE) for pixels in [0,1]. Higher is better. A pure grayscale output
                already scores ~20-25 dB on natural photos, because L (most of the signal) is given;
                so always compare against the grayscale baseline, not against 0.
* MAE         - mean absolute error per RGB pixel, in 0..255 units. Lower is better.
* MAE_ab      - mean absolute error of the a/b colour channels in Lab units: the error of the
                part the model actually predicts, without the (given) lightness.
* SSIM        - structural similarity (luminance, contrast, structure in 11x11 Gaussian windows),
                1 = identical. Mostly measures structure, which L already fixes, so it is high for
                every method; small differences still matter.
* colorfulness ratio - mean chroma sqrt(a^2+b^2) of the prediction / of the ground truth.
                Regression losses (L1/L2) are known to give desaturated "sepia" images (they predict
                the average of the possible colours); a ratio well below 1 shows exactly that.

Pixel metrics reward "safe" brownish colours and punish a plausible-but-different colour (a blue
car predicted red), so the visual examples matter as much as the numbers. Explain this in the report.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ..data.color import AB_SCALE

METRIC_EXPLANATIONS = {
    "psnr": "Peak signal-to-noise ratio (dB) of colourised vs original RGB; higher is better.",
    "mae": "Mean absolute RGB error per pixel in 0..255 units; lower is better.",
    "mae_ab": "Mean absolute error of the predicted a/b colour channels (Lab units); lower is better.",
    "ssim": "Structural similarity in [0,1]; 1 means identical structure.",
    "colorfulness_ratio": "Mean chroma of prediction / ground truth; < 1 means washed-out colours.",
}


def _gaussian_window(size: int = 11, sigma: float = 1.5, channels: int = 3, device=None) -> torch.Tensor:
    x = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).unsqueeze(0)
    w = (g.t() @ g).expand(channels, 1, size, size).contiguous()
    return w


def ssim_per_image(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """SSIM of each image in a [B,3,H,W] batch with values in [0,1] (Wang et al., 2004)."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    w = _gaussian_window(device=pred.device)
    pad = w.shape[-1] // 2

    def blur(t):
        return F.conv2d(t, w, padding=pad, groups=3)

    mu_x, mu_y = blur(pred), blur(target)
    sxx = blur(pred * pred) - mu_x ** 2
    syy = blur(target * target) - mu_y ** 2
    sxy = blur(pred * target) - mu_x * mu_y
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return s.flatten(1).mean(1)


@torch.no_grad()
def batch_colorization_metrics(pred_rgb: torch.Tensor, true_rgb: torch.Tensor,
                               pred_ab: torch.Tensor, true_ab: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-image metrics of one batch. RGB in [0,1]; ab normalised (x AB_SCALE = Lab units)."""
    pred_rgb, true_rgb = pred_rgb.float(), true_rgb.float()
    mse = ((pred_rgb - true_rgb) ** 2).flatten(1).mean(1).clamp(min=1e-10)
    chroma_p = (pred_ab.float() * AB_SCALE).pow(2).sum(1).sqrt().flatten(1).mean(1)
    chroma_t = (true_ab.float() * AB_SCALE).pow(2).sum(1).sqrt().flatten(1).mean(1)
    return {
        "psnr": 10 * torch.log10(1.0 / mse),
        "mae": (pred_rgb - true_rgb).abs().flatten(1).mean(1) * 255.0,
        "mae_ab": ((pred_ab.float() - true_ab.float()).abs() * AB_SCALE).flatten(1).mean(1),
        "ssim": ssim_per_image(pred_rgb, true_rgb),
        "_chroma_pred": chroma_p,
        "_chroma_true": chroma_t,
    }


class MetricAccumulator:
    """Collects per-image metric tensors over many batches and reports dataset means."""

    def __init__(self):
        self.values: dict[str, list[torch.Tensor]] = {}

    def update(self, metrics: dict[str, torch.Tensor]) -> None:
        for k, v in metrics.items():
            self.values.setdefault(k, []).append(v.detach().float().cpu())

    def per_image(self) -> dict[str, torch.Tensor]:
        return {k: torch.cat(v) for k, v in self.values.items()}

    def summary(self) -> dict[str, float]:
        pi = self.per_image()
        out = {k: float(v.mean()) for k, v in pi.items() if not k.startswith("_")}
        if "_chroma_pred" in pi:
            out["colorfulness_ratio"] = float(pi["_chroma_pred"].mean() / pi["_chroma_true"].mean().clamp(min=1e-6))
        out = {k: (v if math.isfinite(v) else float("nan")) for k, v in out.items()}
        return out
