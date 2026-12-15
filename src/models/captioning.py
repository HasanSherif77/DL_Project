"""Task 2.2 - image captioning: FROZEN encoder -> projection -> autoregressive decoder.

    image ─► ENCODER (frozen, Milestone 1) ─► feature map [C, h, w]
                                                │ flatten to h*w "visual tokens", Linear C -> d
                                                ▼
                         memory [h*w, d]  ──►  DECODER  ──► p(word_t | words_<t, image)

The decoder never sees a single pooled vector only: it gets the whole grid of visual tokens and
learns WHERE to look for each word (attention), e.g. the head region for "crown".

Two decoders (Strategy pattern, same interface, chosen with ``caption.decoder``):
  * ``lstm``        - LSTM with additive (Bahdanau) attention, "Show, Attend and Tell"
                      (Xu et al., 2015). One step per word; the hidden state carries the sentence.
  * ``transformer`` - Transformer decoder (Vaswani et al., 2017): masked self-attention over the
                      words so far + cross-attention to the visual tokens.

Training uses teacher forcing (the ground-truth previous word is the input). Generation is
autoregressive: start from <bos>, feed every predicted word back in, stop at <eos>
(greedy or beam search, see :func:`generate`).
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod

import torch
import torch.nn.functional as F
from torch import nn

from .base import BaseEncoder


def sinusoidal_positions(n: int, d: int, device=None) -> torch.Tensor:
    pos = torch.arange(n, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d))
    pe = torch.zeros(n, d, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
    return pe


class CaptionDecoder(nn.Module, ABC):
    @abstractmethod
    def forward(self, memory: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """memory [B,M,d], tokens [B,T] -> logits [B,T,V] (position t predicts token t+1)."""


class LSTMAttentionDecoder(CaptionDecoder):
    def __init__(self, vocab_size: int, d_model: int, embed_dim: int = 256, hidden: int = 512,
                 attn_dim: int = 256, dropout: float = 0.3, pad_idx: int = 0):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.init_h = nn.Linear(d_model, hidden)
        self.init_c = nn.Linear(d_model, hidden)
        self.att_mem = nn.Linear(d_model, attn_dim)
        self.att_hid = nn.Linear(hidden, attn_dim)
        self.att_v = nn.Linear(attn_dim, 1)
        self.gate = nn.Linear(hidden, d_model)         # how much visual context to let in (Xu et al.)
        self.cell = nn.LSTMCell(embed_dim + d_model, hidden)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden + d_model, vocab_size)
        self.last_attention: torch.Tensor | None = None   # [B,T,M], for visualising where it looked

    def forward(self, memory, tokens):
        B, T = tokens.shape
        mean_mem = memory.mean(1)
        h, c = torch.tanh(self.init_h(mean_mem)), torch.tanh(self.init_c(mean_mem))
        keys = self.att_mem(memory)                     # [B,M,a], computed once
        emb = self.drop(self.embed(tokens))
        logits, alphas = [], []
        for t in range(T):
            score = self.att_v(torch.tanh(keys + self.att_hid(h).unsqueeze(1))).squeeze(-1)  # [B,M]
            alpha = score.softmax(-1)
            context = (alpha.unsqueeze(-1) * memory).sum(1) * torch.sigmoid(self.gate(h))
            h, c = self.cell(torch.cat([emb[:, t], context], dim=-1), (h, c))
            logits.append(self.out(self.drop(torch.cat([h, context], dim=-1))))
            alphas.append(alpha)
        self.last_attention = torch.stack(alphas, 1).detach()
        return torch.stack(logits, 1)


class TransformerCaptionDecoder(CaptionDecoder):
    def __init__(self, vocab_size: int, d_model: int, nhead: int = 8, num_layers: int = 3,
                 ff_dim: int = 1024, dropout: float = 0.1, max_len: int = 64, pad_idx: int = 0):
        super().__init__()
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.register_buffer("pos", sinusoidal_positions(max_len + 2, d_model), persistent=False)
        self.mem_pos = nn.Parameter(torch.zeros(1, 1024, d_model))   # learned position of each visual token
        nn.init.normal_(self.mem_pos, std=0.02)
        layer = nn.TransformerDecoderLayer(d_model, nhead, ff_dim, dropout, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        # Separate (untied) output layer. With tied input/output weights the residual stream starts
        # dominated by the CURRENT word's embedding, so the untrained model confidently predicts
        # "the same word again" (initial loss ~11 instead of ~log V). Untied + small output init
        # starts at a near-uniform prediction (loss ~ log V), which trains faster and more stably.
        nn.init.normal_(self.embed.weight, std=d_model ** -0.5)   # x sqrt(d) in forward -> unit scale
        with torch.no_grad():
            self.embed.weight[pad_idx].zero_()
        self.out = nn.Linear(d_model, vocab_size)
        nn.init.normal_(self.out.weight, std=0.02)
        nn.init.zeros_(self.out.bias)

    def forward(self, memory, tokens):
        B, T = tokens.shape
        x = self.drop(self.embed(tokens) * math.sqrt(self.d_model) + self.pos[:T])
        mem = memory + self.mem_pos[:, : memory.shape[1]]
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=tokens.device), diagonal=1)
        y = self.decoder(x, mem, tgt_mask=causal)
        return self.out(self.norm(y))


class CaptionModel(nn.Module):
    def __init__(self, encoder: BaseEncoder, decoder: CaptionDecoder, d_model: int,
                 mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), proj_dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        self.proj = nn.Sequential(nn.Linear(encoder.out_channels, d_model), nn.LayerNorm(d_model),
                                  nn.Dropout(proj_dropout))
        self.decoder = decoder
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)
        self.set_encoder_trainable(False)                # the brief: "freeze the visual encoder"

    def set_encoder_trainable(self, trainable: bool) -> None:
        for p in self.encoder.parameters():
            p.requires_grad = trainable
        self._encoder_frozen = not trainable
        if self._encoder_frozen:
            self.encoder.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and getattr(self, "_encoder_frozen", False):
            self.encoder.eval()                          # frozen BatchNorm statistics too
        return self

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """RGB in [0,1] [B,3,H,W] -> visual tokens [B, h*w, d]."""
        x = (images - self.mean) / self.std
        with torch.set_grad_enabled(not self._encoder_frozen and torch.is_grad_enabled()):
            fmap = self.encoder.forward_features(x)
        tokens = fmap.flatten(2).transpose(1, 2)         # [B, h*w, C]
        return self.proj(tokens)

    def forward(self, images: torch.Tensor, tokens_in: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encode(images), tokens_in)

    def num_parameters(self, trainable_only: bool = False) -> int:
        return sum(p.numel() for p in self.parameters() if (p.requires_grad or not trainable_only))


def build_caption_decoder(ccfg, vocab_size: int, pad_idx: int) -> tuple[CaptionDecoder, int]:
    kind = str(ccfg.get("decoder", "transformer")).lower()
    d_model = int(ccfg.get("d_model", 512))
    if kind == "lstm":
        dec = LSTMAttentionDecoder(vocab_size, d_model, int(ccfg.get("embed_dim", 256)), int(ccfg.get("hidden", 512)),
                                   int(ccfg.get("attn_dim", 256)), float(ccfg.get("dropout", 0.3)), pad_idx)
    elif kind == "transformer":
        dec = TransformerCaptionDecoder(vocab_size, d_model, int(ccfg.get("nhead", 8)), int(ccfg.get("num_layers", 3)),
                                        int(ccfg.get("ff_dim", 4 * d_model)), float(ccfg.get("dropout", 0.1)),
                                        int(ccfg.get("max_len", 30)), pad_idx)
    else:
        raise ValueError(f"Unknown caption.decoder '{kind}' (use lstm | transformer)")
    return dec, d_model


# -----------------------------------------------------------------------------------------------
# autoregressive generation
# -----------------------------------------------------------------------------------------------
@torch.no_grad()
def generate(model: CaptionModel, images: torch.Tensor, bos: int, eos: int, max_len: int = 30,
             beam_size: int = 1, length_penalty: float = 0.7, banned: tuple[int, ...] = (0,)) -> list[list[int]]:
    """Generate one token sequence per image (without <bos>, ending before <eos>).

    beam_size = 1 -> greedy: always take the most likely next word.
    beam_size = k -> beam search: keep the k best partial captions, ranked by total log-probability
                     divided by length**length_penalty (otherwise short captions always win).
    """
    model.eval()
    memory = model.encode(images)
    B, device = images.shape[0], images.device
    k = max(1, int(beam_size))
    mem = memory.repeat_interleave(k, 0)                              # [B*k, M, d]
    seqs = torch.full((B * k, 1), bos, dtype=torch.long, device=device)
    scores = torch.zeros(B, k, device=device)
    scores[:, 1:] = -1e9                                              # all beams start identical
    finished = torch.zeros(B * k, dtype=torch.bool, device=device)
    lengths = torch.zeros(B * k, device=device)
    for _ in range(max_len + 1):
        logp = model.decoder(mem, seqs)[:, -1].float().log_softmax(-1)   # [B*k, V]
        V = logp.shape[-1]
        logp[:, [bos, *banned]] = -1e9                                # never generate <bos> / <pad>
        if finished.any():                                            # finished beams only extend with <eos>, cost 0
            logp[finished] = -1e9
            logp[finished, eos] = 0.0
        total = (scores.view(-1, 1) + logp).view(B, k * V)
        top_scores, top_idx = total.topk(k, dim=1)
        beam = top_idx // V
        token = top_idx % V
        base = (torch.arange(B, device=device) * k).unsqueeze(1)
        order = (base + beam).view(-1)
        seqs = torch.cat([seqs[order], token.view(-1, 1)], dim=1)
        was_finished = finished[order]
        lengths = lengths[order] + (~was_finished).float()
        finished = was_finished | (token.view(-1) == eos)
        scores = top_scores
        if bool(finished.all()):
            break
    norm = scores.view(-1) / lengths.clamp(min=1).pow(length_penalty)
    best = norm.view(B, k).argmax(1) + torch.arange(B, device=device) * k
    out = []
    for row in seqs[best].tolist():
        row = row[1:]
        out.append(row[: row.index(eos)] if eos in row else row)
    return out
