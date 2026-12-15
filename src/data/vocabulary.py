"""Word-level vocabulary for captioning.

Captions are already cleaned by :class:`src.data.captions.CaptionCleaner` (lowercase, no
punctuation, typos fixed), so a whitespace split is a correct tokenizer here. Words seen fewer
than ``min_freq`` times in the TRAINING captions become <unk>: they are mostly leftover typos and
very rare words the decoder could never learn from 1-2 examples, and dropping them makes the
softmax smaller and training faster.
"""
from __future__ import annotations

from collections import Counter
from typing import Iterable, Sequence

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
SPECIALS = (PAD, BOS, EOS, UNK)


class Vocabulary:
    def __init__(self, itos: Sequence[str]):
        if list(itos[: len(SPECIALS)]) != list(SPECIALS):
            raise ValueError(f"the first tokens must be {SPECIALS}")
        self.itos = list(itos)
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.pad_idx, self.bos_idx, self.eos_idx, self.unk_idx = (self.stoi[t] for t in SPECIALS)

    @classmethod
    def build(cls, captions: Iterable[str], min_freq: int = 3, max_size: int | None = None) -> "Vocabulary":
        counts = Counter(w for c in captions for w in c.split())
        words = [w for w, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])) if n >= min_freq]
        if max_size:
            words = words[: max(0, max_size - len(SPECIALS))]
        return cls(list(SPECIALS) + words)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, caption: str, max_len: int | None = None) -> list[int]:
        """'a red bird' -> [<bos>, a, red, bird, <eos>] (words truncated to ``max_len``)."""
        words = caption.split()
        if max_len:
            words = words[:max_len]
        return [self.bos_idx] + [self.stoi.get(w, self.unk_idx) for w in words] + [self.eos_idx]

    def decode(self, ids: Iterable[int]) -> str:
        """Stops at <eos>, skips <bos>/<pad>."""
        out = []
        for i in ids:
            i = int(i)
            if i == self.eos_idx:
                break
            if i in (self.bos_idx, self.pad_idx):
                continue
            out.append(self.itos[i])
        return " ".join(out)

    def to_list(self) -> list[str]:
        return list(self.itos)
