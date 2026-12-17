"""Captioning metrics, implemented from their definitions (no extra dependency).

* BLEU-n (Papineni et al., 2002) - n-gram PRECISION of the generated caption against ALL reference
  captions of the image (each n-gram counted at most as often as it appears in one reference),
  combined over n = 1..N by a geometric mean, times a brevity penalty for captions shorter than
  the references. Corpus-level (counts summed over all images first), as in the original paper and
  the COCO caption toolkit. BLEU-1 ~ "right words", BLEU-4 ~ "right phrases / word order".
* ROUGE-L (Lin, 2004) - F-measure of the Longest Common Subsequence between the caption and a
  reference (beta = 1.2 as in the COCO toolkit), best reference per image, averaged over images.
  Rewards getting the words in the right order without requiring them to be contiguous.
* CIDEr-D (Vedantam et al., 2015) - similarity of the caption to the references where every n-gram
  (n = 1..4) is weighted by TF-IDF: an n-gram that appears in the references of nearly every image
  ("this bird has") is worth almost nothing, one that is specific to few images ("a bright red crest")
  is worth a lot. It therefore does not reward the generic sentences that BLEU rewards on CUB.
* Diversity - number of distinct captions, share of distinct generated captions and distinct-1/2 (distinct uni/bigrams / total).
  Not a quality score: models trained with cross-entropy tend to repeat one "safe" caption for many
  images; this makes that visible.

All texts are compared in the CLEANED form (lowercase, no punctuation), the same for model,
references and benchmarks, so the comparison is fair.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Sequence

METRIC_EXPLANATIONS = {
    "bleu1": "Corpus BLEU-1: unigram precision vs all references with brevity penalty (0-1, higher is better).",
    "bleu2": "Corpus BLEU-2: geometric mean of 1- and 2-gram precision (0-1).",
    "bleu3": "Corpus BLEU-3 (0-1).",
    "bleu4": "Corpus BLEU-4: the standard captioning BLEU; rewards correct 4-word phrases (0-1).",
    "rouge_l": "ROUGE-L F-score of the longest common subsequence with the best reference (0-1).",
    "cider": "CIDEr-D: TF-IDF weighted n-gram similarity to the references (0-10, higher is better). "
             "IDF comes from the evaluated split, so only compare values computed on the same split.",
    "distinct_captions": "Number of different captions generated for the whole split.",
    "unique_ratio": "Fraction of images whose generated caption is not shared with another image.",
    "distinct1": "Distinct unigrams / generated unigrams (lexical diversity).",
    "distinct2": "Distinct bigrams / generated bigrams.",
    "mean_length": "Average number of words of the generated captions.",
}


def _ngrams(words: Sequence[str], n: int) -> Counter:
    return Counter(tuple(words[i : i + n]) for i in range(len(words) - n + 1))


def corpus_bleu(hypotheses: Sequence[str], references: Sequence[Sequence[str]], max_n: int = 4) -> dict[str, float]:
    """Returns {'bleu1': ..., ..., 'bleu{max_n}': ...}."""
    if len(hypotheses) != len(references):
        raise ValueError("one list of references per hypothesis is required")
    matches, totals = [0] * max_n, [0] * max_n
    hyp_len = ref_len = 0
    for hyp, refs in zip(hypotheses, references):
        h = hyp.split()
        rs = [r.split() for r in refs if r.strip()]
        if not rs:
            continue
        hyp_len += len(h)
        # closest reference length (ties -> the shorter one), as in the original BLEU
        ref_len += min((abs(len(r) - len(h)), len(r)) for r in rs)[1]
        for n in range(1, max_n + 1):
            h_ng = _ngrams(h, n)
            max_ref: Counter = Counter()
            for r in rs:
                for g, c in _ngrams(r, n).items():
                    max_ref[g] = max(max_ref[g], c)
            matches[n - 1] += sum(min(c, max_ref[g]) for g, c in h_ng.items())
            totals[n - 1] += max(0, len(h) - n + 1)
    bp = 1.0 if hyp_len > ref_len else (math.exp(1 - ref_len / hyp_len) if hyp_len > 0 else 0.0)
    out = {}
    for n in range(1, max_n + 1):
        precisions = [matches[i] / totals[i] if totals[i] else 0.0 for i in range(n)]
        if min(precisions) <= 0:
            out[f"bleu{n}"] = 0.0
        else:
            out[f"bleu{n}"] = bp * math.exp(sum(math.log(p) for p in precisions) / n)
    return out


def _lcs(a: Sequence[str], b: Sequence[str]) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(hypothesis: str, references: Sequence[str], beta: float = 1.2) -> float:
    h = hypothesis.split()
    best = 0.0
    for ref in references:
        r = ref.split()
        if not h or not r:
            continue
        lcs = _lcs(h, r)
        if lcs == 0:
            continue
        p, rec = lcs / len(h), lcs / len(r)
        best = max(best, ((1 + beta ** 2) * p * rec) / (rec + beta ** 2 * p))
    return best


def _tfidf(words: Sequence[str], df: Sequence[Counter], log_n: float) -> tuple[list[dict], list[float]]:
    """TF-IDF vector and its norm for every n-gram order (one entry of ``df`` per order)."""
    vecs = [{g: c * (log_n - math.log(max(1, df_n[g]))) for g, c in _ngrams(words, n).items()}
            for n, df_n in enumerate(df, start=1)]
    return vecs, [math.sqrt(sum(v * v for v in vec.values())) for vec in vecs]


def cider_d(hypotheses: Sequence[str], references: Sequence[Sequence[str]], max_n: int = 4,
            sigma: float = 6.0) -> list[float]:
    """CIDEr-D of every caption (0-10). The corpus score is the mean.

    The document frequency of an n-gram is the number of IMAGES with at least one reference that
    contains it, counted on the given references. The "-D" variant clips the hypothesis weight at
    the reference weight (repeating a word does not help) and applies a Gaussian length penalty.
    With a single image every IDF is 0, so the score is only meaningful for a whole split.
    """
    if len(hypotheses) != len(references):
        raise ValueError("one list of references per hypothesis is required")
    refs = [[r.split() for r in rs if r.strip()] for rs in references]
    df = [Counter() for _ in range(max_n)]
    for rs in refs:
        for n in range(1, max_n + 1):
            df[n - 1].update({g for r in rs for g in _ngrams(r, n)})
    log_n = math.log(max(1, len(refs)))

    scores = []
    for hyp, rs in zip(hypotheses, refs):
        h = hyp.split()
        h_vecs, h_norms = _tfidf(h, df, log_n)
        total = 0.0
        for r in rs:
            r_vecs, r_norms = _tfidf(r, df, log_n)
            penalty = math.exp(-((len(h) - len(r)) ** 2) / (2 * sigma ** 2))
            for hv, hn, rv, rn in zip(h_vecs, h_norms, r_vecs, r_norms):
                if hn > 0 and rn > 0:
                    dot = sum(min(w, rv[g]) * rv[g] for g, w in hv.items() if g in rv)
                    total += penalty * dot / (hn * rn)
        scores.append(10.0 * total / (max_n * len(rs)) if rs else 0.0)
    return scores


def diversity(hypotheses: Sequence[str]) -> dict[str, float]:
    counts = Counter(hypotheses)
    uni, bi = Counter(), Counter()
    for h in hypotheses:
        w = h.split()
        uni.update(w)
        bi.update(_ngrams(w, 2))
    n = max(1, len(hypotheses))
    return {
        "distinct_captions": float(len(counts)),
        "unique_ratio": sum(1 for h in hypotheses if counts[h] == 1) / n,
        "distinct1": len(uni) / max(1, sum(uni.values())),
        "distinct2": len(bi) / max(1, sum(bi.values())),
        "mean_length": sum(len(h.split()) for h in hypotheses) / n,
    }


def caption_metrics(hypotheses: Sequence[str], references: Sequence[Sequence[str]]) -> dict[str, float]:
    out = corpus_bleu(hypotheses, references)
    scores = [rouge_l(h, r) for h, r in zip(hypotheses, references)]
    out["rouge_l"] = sum(scores) / max(1, len(scores))
    cider = cider_d(hypotheses, references)
    out["cider"] = sum(cider) / max(1, len(cider))
    out.update(diversity(hypotheses))
    return out
