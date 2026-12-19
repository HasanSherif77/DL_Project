"""Open-source colouriser used as a benchmark: Zhang et al., "Real-Time User-Guided Image Colorization
with Learned Deep Priors" (SIGGRAPH 2017), in its fully automatic mode (no user hints).

The original code and weights are used unchanged (https://github.com/richzhang/colorization). It is not
a pip package, so clone it and put the folder on the Python path:

    git clone https://github.com/richzhang/colorization
    pip install scikit-image ipython
    export PYTHONPATH=/path/to/colorization          # Windows: set PYTHONPATH=C:\\path\\to\\colorization

When it is missing, the benchmark skips it with a warning.

Fairness: same test images, same L input and same metric code as our model. It runs at 256 x 256, the size
of the authors' demo, and its ab output is resized to our resolution (L always stays the original).
It was trained on ImageNet, which may share photos with CUB, and was never tuned on birds only.
"""
from __future__ import annotations

import logging

import torch
import torch.nn.functional as F
from torch import nn

from ..data.color import AB_SCALE

log = logging.getLogger(__name__)
NAME = "Zhang et al. 2017 (siggraph17, open-source)"


class OpenSourceColorizer(nn.Module):
    """Adapter: gives an external colouriser the interface of our ``ColorizationModel``.

    ``net`` maps L in 0..100 to ab in Lab units; our models return ab / 110 in [-1, 1].
    """

    def __init__(self, net: nn.Module, input_size: int = 256):
        super().__init__()
        self.net = net
        self.input_size = input_size

    def forward(self, L: torch.Tensor) -> torch.Tensor:
        small = F.interpolate(L, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)
        ab = self.net(small)
        ab = F.interpolate(ab, size=L.shape[-2:], mode="bilinear", align_corners=False)
        return (ab / AB_SCALE).clamp(-1, 1)


def load_open_source_colorizer(device) -> OpenSourceColorizer | None:
    """The pretrained model, or ``None`` (with a warning) when the code or weights are unavailable."""
    try:
        from colorizers import siggraph17
    except ImportError as exc:
        log.warning("open-source colouriser skipped (%s). See src/evaluation/open_source_colorizer.py", exc)
        return None
    try:
        net = siggraph17(pretrained=True)
    except Exception as exc:  # noqa: BLE001 - offline, blocked host, ...
        log.warning("could not download the open-source colouriser (%s) -> skipped", exc)
        return None
    return OpenSourceColorizer(net).to(device).eval()
