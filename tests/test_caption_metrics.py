"""Caption metrics: BLEU, ROUGE-L and CIDEr-D (offline, CPU)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.caption_metrics import caption_metrics, cider_d, corpus_bleu, rouge_l  # noqa: E402

REFS = [["this bird has a bright red crest"], ["this bird has a long curved bill"],
        ["this bird has black and white wings"]]


def test_bleu_and_rouge_known_values():
    refs = [["the bird has a red crown", "a small bird with a red head"]]
    assert corpus_bleu(["the bird has a red crown"], refs)["bleu4"] == pytest.approx(1.0)
    assert corpus_bleu(["blue water"], refs)["bleu1"] == 0.0
    assert rouge_l("the bird has a red crown", refs[0]) == pytest.approx(1.0)
    assert 0 < rouge_l("a bird red", refs[0]) < 1
    m = caption_metrics(["a b", "a b", "c d"], [["a b"], ["a b"], ["c d"]])
    assert m["unique_ratio"] == pytest.approx(1 / 3)


def test_cider_range():
    assert cider_d([r[0] for r in REFS], REFS) == pytest.approx([10.0, 10.0, 10.0])   # identical captions
    assert cider_d(["xx yy zz ww"] * 3, REFS) == [0.0, 0.0, 0.0]                      # nothing in common
    assert cider_d(["", "", ""], REFS) == [0.0, 0.0, 0.0]


def test_cider_hand_computed_value():
    # unigrams only; "a" is in both images (IDF 0), "b" and "c" in one each (IDF log 2)
    # image 1: the vectors of "b" and of "a b" are both (b: log 2) -> cosine 1, length penalty exp(-1/72)
    scores = cider_d(["b", "a"], [["a b"], ["a c"]], max_n=1)
    assert scores[0] == pytest.approx(10 * 2.718281828 ** (-1 / 72))
    assert scores[1] == 0.0


def test_cider_prefers_specific_over_generic_captions():
    generic = ["this bird has a"] * 3
    specific = ["a red crest", "a curved bill", "black and white wings"]
    g, s = caption_metrics(generic, REFS), caption_metrics(specific, REFS)
    assert g["bleu1"] > s["bleu1"]                      # BLEU prefers the generic sentence
    assert g["cider"] < 0.5 * s["cider"]                # CIDEr does not
    assert g["distinct_captions"] == 1 and s["distinct_captions"] == 3


def test_cider_repeating_a_word_does_not_help():
    once, repeated = (cider_d([h, "x", "x"], REFS)[0] for h in ("red crest", "red red red crest"))
    assert repeated < once
