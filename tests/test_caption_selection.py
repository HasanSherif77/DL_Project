"""Caption model selection with CIDEr-D (offline, CPU)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training.task_runs import compare_task_runs  # noqa: E402
from src.utils.config import load_config  # noqa: E402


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
