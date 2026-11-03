"""Caption parsing, analysis and cleaning.

The ``description`` column holds ONE string with ten captions separated by newlines. Steps:

1. split      - one caption per line, empty lines dropped
2. normalise  - unicode NFKC, lowercase, punctuation removed (apostrophes kept), whitespace
                collapsed, spelling variants unified (grey -> gray)
3. typo fix   - a word that is RARE in the corpus (<= typo_rare_max_count) and exactly one edit
                away from a COMMON word (>= typo_known_min_count) is replaced by that word.
                Conservative on purpose: a wrongly "fixed" rare bird term is worse than a typo.
4. filter     - captions shorter than min_words or longer than max_words are dropped
5. de-duplicate - identical captions of the same image are kept once
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

_PUNCT_RE = re.compile(r"[^a-z0-9' ]+")
_WS_RE = re.compile(r"\s+")
_LETTERS = "abcdefghijklmnopqrstuvwxyz"


def split_description(text) -> list[str]:
    """One description string (ten captions separated by newlines) -> list of captions."""
    if text is None:
        return []
    if isinstance(text, (list, tuple)):
        parts = [str(t) for t in text]
    else:
        text = str(text)
        if "\n" not in text and "\\n" in text:  # newlines stored as the two characters \ and n
            parts = text.split("\\n")
        else:
            parts = text.replace("\r", "\n").split("\n")
    return [p.strip() for p in parts if p.strip()]


@dataclass
class CaptionCleaningConfig:
    lowercase: bool = True
    strip_punctuation: bool = True
    min_words: int = 3
    max_words: int = 60
    dedupe: bool = True
    typo_correction: bool = True
    typo_rare_max_count: int = 2
    typo_known_min_count: int = 5
    typo_min_len: int = 4
    variant_map: dict = field(default_factory=lambda: {"grey": "gray", "greyish": "grayish"})

    @classmethod
    def from_dict(cls, d: dict | None) -> "CaptionCleaningConfig":
        d = dict(d or {})
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def _edits1(word: str) -> set[str]:
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    deletes = {a + b[1:] for a, b in splits if b}
    transposes = {a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1}
    replaces = {a + c + b[1:] for a, b in splits if b for c in _LETTERS}
    inserts = {a + c + b for a, b in splits for c in _LETTERS}
    return deletes | transposes | replaces | inserts


class CaptionCleaner:
    """Fit on the TRAIN descriptions only (vocabulary statistics), then apply anywhere."""

    def __init__(self, config: CaptionCleaningConfig | None = None):
        self.config = config or CaptionCleaningConfig()
        self.vocab_counts: Counter = Counter()
        self.corrections: Counter = Counter()   # (wrong, right) -> times applied
        self.stats: Counter = Counter()          # dropped_length, duplicates, corrected_words, ...

    # -- step 2 -------------------------------------------------------------------------
    def normalize(self, caption: str) -> str:
        c = unicodedata.normalize("NFKC", str(caption))
        if self.config.lowercase:
            c = c.lower()
        if self.config.strip_punctuation:
            c = _PUNCT_RE.sub(" ", c)
        words = [w.strip("'") for w in _WS_RE.sub(" ", c).strip().split(" ")]
        vm = self.config.variant_map or {}
        return " ".join(vm.get(w, w) for w in words if w)

    def fit(self, descriptions: Iterable) -> "CaptionCleaner":
        counts: Counter = Counter()
        for text in descriptions:
            for cap in split_description(text):
                counts.update(self.normalize(cap).split())
        self.vocab_counts = counts
        return self

    # -- step 3 -------------------------------------------------------------------------
    def suggest_correction(self, word: str) -> str | None:
        cfg = self.config
        if len(word) < cfg.typo_min_len or any(ch.isdigit() for ch in word) or "'" in word:
            return None
        if self.vocab_counts.get(word, 0) > cfg.typo_rare_max_count:
            return None
        best, best_count = None, 0
        for cand in _edits1(word):
            count = self.vocab_counts.get(cand, 0)
            if count >= cfg.typo_known_min_count and count > best_count:
                best, best_count = cand, count
        return best

    def likely_typos(self, limit: int = 50) -> list[dict]:
        """Rare words with a common one-edit neighbour (for the EDA report)."""
        found = []
        for word, count in self.vocab_counts.items():
            if count <= self.config.typo_rare_max_count:
                fix = self.suggest_correction(word)
                if fix:
                    found.append({"word": word, "count": count, "suggestion": fix,
                                  "suggestion_count": self.vocab_counts[fix]})
        found.sort(key=lambda r: (-r["suggestion_count"], r["word"]))
        return found[:limit]

    def _fix_typos(self, caption: str) -> str:
        fixed = []
        for word in caption.split():
            repl = self.suggest_correction(word) if self.vocab_counts else None
            if repl:
                self.corrections[(word, repl)] += 1
                self.stats["corrected_words"] += 1
                fixed.append(repl)
            else:
                fixed.append(word)
        return " ".join(fixed)

    # -- steps 2-4 for one caption --------------------------------------------------------
    def clean_caption(self, caption: str) -> str | None:
        c = self.normalize(caption)
        if self.config.typo_correction:
            c = self._fix_typos(c)
        n_words = len(c.split())
        if n_words < self.config.min_words or n_words > self.config.max_words:
            return None
        return c

    # -- whole description (steps 1-5) ----------------------------------------------------
    def clean_description(self, text) -> list[str]:
        raw = split_description(text)
        out: list[str] = []
        seen: set[str] = set()
        for cap in raw:
            cleaned = self.clean_caption(cap)
            if cleaned is None:
                self.stats["dropped_length"] += 1
                continue
            if self.config.dedupe and cleaned in seen:
                self.stats["duplicates"] += 1
                continue
            seen.add(cleaned)
            out.append(cleaned)
        if not out and raw:  # never leave an image without any caption
            self.stats["images_fallback"] += 1
            out = [max((self.normalize(c) for c in raw), key=lambda s: len(s.split()))]
        return out


def caption_stats(caption_lists: Sequence[Sequence[str]], top_k: int = 30) -> dict:
    """Summary numbers for a list (one entry per image) of caption lists."""
    per_image = np.array([len(c) for c in caption_lists]) if caption_lists else np.array([0])
    flat = [cap for caps in caption_lists for cap in caps]
    lengths = np.array([len(c.split()) for c in flat]) if flat else np.array([0])
    words: Counter = Counter()
    for cap in flat:
        words.update(re.sub(r"[^a-z0-9' ]+", " ", cap.lower()).split())
    n_chars_non_ascii = sum(1 for cap in flat for ch in cap if ord(ch) > 127)
    return {
        "n_images": int(len(caption_lists)),
        "n_captions": int(len(flat)),
        "captions_per_image_mean": float(per_image.mean()),
        "captions_per_image_min": int(per_image.min()),
        "captions_per_image_max": int(per_image.max()),
        "images_without_10_captions": int((per_image != 10).sum()),
        "length_mean": float(lengths.mean()),
        "length_std": float(lengths.std()),
        "length_min": int(lengths.min()),
        "length_max": int(lengths.max()),
        "length_p5": float(np.percentile(lengths, 5)),
        "length_p95": float(np.percentile(lengths, 95)),
        "vocab_size": int(len(words)),
        "hapax_words": int(sum(1 for c in words.values() if c == 1)),
        "words_le2": int(sum(1 for c in words.values() if c <= 2)),
        "non_ascii_chars": int(n_chars_non_ascii),
        "top_words": words.most_common(top_k),
        "lengths": lengths.tolist(),
        "word_counts": dict(words),
    }
