"""Where does the captioner look for each word? (explainability for Task 2.2)

At every step the LSTM decoder computes one weight per visual token (a cell of the encoder's h x w
feature map); the weights sum to 1. Upsampled to the image they show which region was used to predict
that word, e.g. the head for "crown" (Xu et al., 2015, "Show, Attend and Tell").

Unlike Grad-CAM nothing has to be back-propagated: the weights are part of the forward pass. Read them
with care: the map is coarse (7 x 7 for a 224 px input) and it shows where the decoder looked, not
proof of why it chose the word. Function words ("this", "has") need no image, so their maps are diffuse.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from ..data.task_datasets import plain_eval_transform
from ..models.captioning import CaptionModel, LSTMAttentionDecoder, generate
from .gradcam import overlay_cam
from .results_plots import _save


@torch.no_grad()
def caption_with_attention(model: CaptionModel, vocab, image, cfg, device,
                           beam_size: int | None = None) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Caption one PIL image. Returns (words, attention [T,h,w] summing to 1 per word, shown image [H,W,3])."""
    if not isinstance(model.decoder, LSTMAttentionDecoder):
        raise ValueError("attention maps are available for the LSTM decoder only (caption.decoder: lstm)")
    ccfg = cfg["caption"]
    x = plain_eval_transform(cfg)(image.convert("RGB")).unsqueeze(0).to(device)
    beam = int(beam_size if beam_size is not None else ccfg.get("beam_size", 3))
    seq = generate(model, x, vocab.bos_idx, vocab.eos_idx, int(ccfg.get("max_len", 30)), beam,
                   float(ccfg.get("length_penalty", 0.7)), (vocab.pad_idx,))[0]
    h, w = model.encoder.forward_features(x).shape[-2:]
    shown = x[0].permute(1, 2, 0).cpu().numpy()
    if not seq:
        return [], np.zeros((0, h, w), dtype=np.float32), shown
    # run the finished caption through the decoder once more: step t (input word t-1) predicts word t
    tokens = torch.tensor([[vocab.bos_idx] + seq[:-1]], device=device)
    model.decoder(model.encode(x), tokens)
    attention = model.decoder.last_attention[0].reshape(len(seq), h, w).float().cpu().numpy()
    return [vocab.itos[i] for i in seq], attention, shown


def plot_attention(words: list[str], attention: np.ndarray, image: np.ndarray, path, cols: int = 6) -> str:
    """The image followed by one heatmap per generated word (each map scaled to its own maximum)."""
    n = len(words) + 1
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.3 * cols, 2.6 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    axes.flat[0].imshow(image)
    axes.flat[0].set_title("input", fontsize=9)
    for ax, word, att in zip(axes.flat[1:], words, attention):
        big = F.interpolate(torch.as_tensor(att)[None, None], size=image.shape[:2], mode="bilinear",
                            align_corners=False)[0, 0].numpy()
        ax.imshow(overlay_cam(image, (big - big.min()) / (big.max() - big.min() + 1e-8)))
        ax.set_title(word, fontsize=9)
    fig.suptitle(" ".join(words), fontsize=10)
    return _save(fig, path)
