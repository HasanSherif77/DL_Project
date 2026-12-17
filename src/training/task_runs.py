"""Compare finished colourisation / captioning runs and select the final model (on VALIDATION)."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from ..utils.io import ensure_dir
from ..visualization import task_plots as TP

log = logging.getLogger(__name__)

# metrics shown per task, and the validation metrics used to select the final model: the first one
# that EVERY run has is used. Captioning selects on CIDEr because BLEU-4 rewards generic sentences
# (see src/evaluation/caption_metrics.py).
TASK_COLUMNS = {
    "colorization": (("psnr", "ssim", "mae", "mae_ab", "colorfulness_ratio"), ("psnr",)),
    "caption": (("bleu1", "bleu4", "rouge_l", "cider", "distinct_captions", "unique_ratio"), ("cider", "bleu4")),
}


def _split_metrics(run_dir: Path, metrics: dict, split: str) -> dict:
    """Metrics of one split. Metrics that did not exist when the run was trained are taken from a
    later ``evaluate --split <split>`` of the same checkpoint (with the same beam size)."""
    m = dict(metrics.get(split) or {})
    path = run_dir / f"eval_{split}" / "metrics.json"
    if path.exists():
        with open(path, encoding="utf-8") as fh:
            later = json.load(fh)
        if later.get("beam_size") == m.get("beam_size", later.get("beam_size")):
            m = {**later, **m}
    return m


def collect_task_runs(runs_dir, task: str) -> pd.DataFrame:
    cols, _ = TASK_COLUMNS[task]
    rows = []
    for path in sorted(Path(runs_dir).glob("*/metrics.json")):
        with open(path, encoding="utf-8") as fh:
            m = json.load(fh)
        if m.get("task") != task:
            continue
        row = {"run_name": m["run_name"], "encoder": m.get("encoder_name"), "encoder_source": m.get("encoder_source"),
               "decoder": m.get("decoder", "unet"), "params_M": m.get("num_params", 0) / 1e6,
               "best_epoch": m.get("best_epoch"), "train_time_min": m.get("train_time_s", 0) / 60}
        for split in ("val", "test"):
            if split in m:
                scores = _split_metrics(path.parent, m, split)
                row.update({f"{split}_{k}": scores.get(k) for k in cols})
        rows.append(row)
    return pd.DataFrame(rows)


def compare_task_runs(cfg, task: str) -> pd.DataFrame:
    out = Path(cfg["paths"]["outputs"])
    df = collect_task_runs(out / "runs", task)
    if df.empty:
        raise FileNotFoundError(f"No finished '{task}' runs in {out / 'runs'}. Train one first.")
    _, candidates = TASK_COLUMNS[task]
    select = next((c for c in candidates if df[f"val_{c}"].notna().all()), candidates[-1])
    if select != candidates[0]:
        missing = df.loc[df[f"val_{candidates[0]}"].isna(), "run_name"].tolist()
        log.warning("selecting on val_%s: no val_%s for %s. Run `evaluate --task %s --split val` on them first.",
                    select, candidates[0], missing, task)
    df = df.sort_values(f"val_{select}", ascending=False).reset_index(drop=True)
    d = ensure_dir(out / "comparison")
    df.to_csv(d / f"{task}_comparison.csv", index=False)
    TP.plot_bar_comparison(df.rename(columns={"run_name": "name"}), f"val_{select}", d / f"{task}_comparison.png",
                           f"{task}: validation {select} (selection metric)")
    return df
