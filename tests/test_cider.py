"""CIDEr-D, and model selection with it (offline, CPU)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.caption_metrics import caption_metrics, cider_d  # noqa: E402
from src.training.task_runs import compare_task_runs  # noqa: E402
from src.utils.config import load_config  # noqa: E402

REFS = [["this bird has a bright red crest"], ["this bird has a long curved bill"],
        ["this bird has black and white wings"]]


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


def _write_run(root, name, val, evaluated=None):
    d = root / "runs" / name
    d.mkdir(parents=True)
    (d / "metrics.json").write_text(json.dumps({"run_name": name, "task": "caption", "val": val}))
    if evaluated:
        (d / "eval_val").mkdir()
        (d / "eval_val" / "metrics.json").write_text(json.dumps(evaluated))


def test_compare_selects_on_cider_and_reads_later_evaluations(tmp_path):
    cfg = load_config(ROOT / "configs" / "smoke.yaml", [f"paths.outputs={tmp_path}"])
    _write_run(tmp_path, "old", {"bleu4": 0.7, "beam_size": 3})
    _write_run(tmp_path, "new", {"bleu4": 0.6, "cider": 0.9, "beam_size": 3})
    assert compare_task_runs(cfg, "caption").iloc[0]["run_name"] == "old"        # CIDEr missing: BLEU-4 decides
    (tmp_path / "runs" / "old" / "eval_val").mkdir()
    path = tmp_path / "runs" / "old" / "eval_val" / "metrics.json"
    path.write_text(json.dumps({"bleu4": 0.1, "cider": 0.5, "beam_size": 1}))
    assert compare_task_runs(cfg, "caption").iloc[0]["run_name"] == "old"        # other beam size: not comparable
    path.write_text(json.dumps({"bleu4": 0.1, "cider": 0.5, "beam_size": 3}))
    df = compare_task_runs(cfg, "caption")
    assert df.iloc[0]["run_name"] == "new"
    old = df[df["run_name"] == "old"].iloc[0]
    assert old["val_cider"] == 0.5 and old["val_bleu4"] == 0.7                   # original values are kept


def test_caption_training_can_monitor_cider(tmp_path):
    from src.training.captioning import run_captioning

    cfg = load_config(ROOT / "configs" / "smoke_caption.yaml", [f"paths.outputs={tmp_path}", "train.monitor=cider"])
    m = run_captioning(cfg)
    assert m["monitor"] == "cider" and "cider" in m["test"] and Path(m["checkpoint"]).exists()
