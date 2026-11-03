"""Grad-CAM (Selvaraju et al., 2017), implemented from scratch with PyTorch hooks.

Idea: take the feature maps A^k of the last convolutional block, weight each one by how much the
class score y^c grows when that map grows (alpha_k = global average of dy^c/dA^k), sum, and keep
only the positive part:   CAM = ReLU( sum_k alpha_k * A^k ).
The result is a coarse heatmap of the image regions that voted FOR the class.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..data.transforms import denormalize
from ..utils.io import ensure_dir


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None):
        self.model = model
        self.target_layer = target_layer if target_layer is not None else model.gradcam_layer
        self._act: torch.Tensor | None = None
        self._grad: torch.Tensor | None = None
        self._handle = self.target_layer.register_forward_hook(self._on_forward)

    def _on_forward(self, module, inputs, output):
        self._act = output
        if output.requires_grad:
            output.register_hook(self._on_grad)

    def _on_grad(self, grad):
        self._grad = grad

    def remove(self) -> None:
        self._handle.remove()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()

    def __call__(self, x: torch.Tensor, class_idx=None):
        """Returns (cam [B,H,W] float32 in [0,1], logits [B,C], class indices used [B])."""
        self.model.eval()
        # the input must require grad, otherwise a fully frozen encoder builds no graph at all
        x = x.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            logits = self.model(x)
            if class_idx is None:
                idx = logits.argmax(dim=1)
            elif isinstance(class_idx, int):
                idx = torch.full((x.size(0),), class_idx, dtype=torch.long, device=x.device)
            else:
                idx = torch.as_tensor(class_idx, dtype=torch.long, device=x.device)
            score = logits.gather(1, idx[:, None]).sum()
            self.model.zero_grad(set_to_none=True)
            score.backward()
        act, grad = self._act.detach(), self._grad.detach()
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * act).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        flat = cam.flatten(1)
        mn, mx = flat.min(1)[0][:, None, None], flat.max(1)[0][:, None, None]
        cam = (cam - mn) / (mx - mn + 1e-8)
        return cam.cpu().numpy().astype(np.float32), logits.detach().cpu(), idx.cpu()


def overlay_cam(image: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a [0,1] heatmap (jet colormap) over an HWC float image in [0,1]."""
    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    return np.clip((1 - alpha) * image + alpha * heat, 0, 1)


def select_examples(targets, preds, confidences, num_correct: int, num_wrong: int, seed: int = 0):
    """Random correct predictions + the MOST CONFIDENT wrong ones (the most instructive errors)."""
    rng = np.random.RandomState(seed)
    t, p, c = np.asarray(targets), np.asarray(preds), np.asarray(confidences)
    correct = np.where(t == p)[0]
    wrong = np.where(t != p)[0]
    pick_correct = rng.choice(correct, size=min(num_correct, len(correct)), replace=False) if len(correct) else []
    pick_wrong = wrong[np.argsort(-c[wrong])][:num_wrong]
    return [int(i) for i in pick_correct], [int(i) for i in pick_wrong]


def gradcam_figure(model, dataset, indices, class_names, cfg, path, device, title: str = "",
                   per_row: int = 2) -> str | None:
    """Per example three panels: image | CAM for the predicted class | CAM for the true class."""
    if len(indices) == 0:
        return None
    mean, std = cfg["data"]["mean"], cfg["data"]["std"]
    rows = int(np.ceil(len(indices) / per_row))
    fig, axes = plt.subplots(rows, per_row * 3, figsize=(3.3 * per_row * 3 / 1.5, 3.3 * rows))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")
    with GradCAM(model) as cam_fn:
        for k, ds_idx in enumerate(indices):
            x, y = dataset[ds_idx]
            xb = x.unsqueeze(0).to(device)
            cam_pred, logits, pred = cam_fn(xb)
            cam_true, _, _ = cam_fn(xb, class_idx=int(y))
            probs = torch.softmax(logits, dim=1)[0]
            img = denormalize(x, mean, std)
            r, c0 = divmod(k, per_row)
            c0 *= 3
            p = int(pred[0])
            ok = p == int(y)
            axes[r, c0].imshow(img)
            axes[r, c0].set_title(textwrap.fill(f"true: {class_names[int(y)]}", 30), fontsize=7)
            axes[r, c0 + 1].imshow(overlay_cam(img, cam_pred[0]))
            axes[r, c0 + 1].set_title(textwrap.fill(f"CAM pred: {class_names[p]} ({probs[p]:.2f})", 30),
                                      fontsize=7, color="green" if ok else "red")
            axes[r, c0 + 2].imshow(overlay_cam(img, cam_true[0]))
            axes[r, c0 + 2].set_title(f"CAM true class ({probs[int(y)]:.2f})", fontsize=7)
    if title:
        fig.suptitle(title)
    ensure_dir(Path(path).parent)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return str(path)
