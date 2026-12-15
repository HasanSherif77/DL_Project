"""Compare finished colourisation / captioning runs and select the final model (on VALIDATION)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..utils.io import ensure_dir
from ..visualization import task_plots as TP

# metric shown per task, and the validation metric used to select the final model
TASK_COLUMNS = {
    "colorization": (("psnr", "ssim", "mae", "mae_ab", "colorfulness_ratio"), "psnr", False),
    "caption": (("bleu1", "bleu4", "rouge_l", "unique_ratio"), "bleu4", False),
}


def collect_task_runs(runs_dir, task: str) -> pd.DataFrame:
    cols, _, _ = TASK_COLUMNS[task]
    rows = []
    for path in sorted(Path(runs_dir).glob("*/metrics.json")):
        with open(path, encoding="utf-8") as fh:
            m = json.load(fh)
        if m.get("task") != task:
            continue
        row = {"run_name": m["run_name"], "encoder": m.get("encoder_name"), "encoder_source": m.get("encoder_source"),
               "decoder": m.get("decoder", "unet"), "params_M": m.get("num_params", 0) / 1e6,
               "best_epoch": m.get("best_epoch"), "train_time_min": m.get("train_time_s", 0) / 60}
        row.update({f"val_{k}": m["val"].get(k) for k in cols})
        if "test" in m:
            row.update({f"test_{k}": m["test"].get(k) for k in cols})
        rows.append(row)
    return pd.DataFrame(rows)


def compare_task_runs(cfg, task: str) -> pd.DataFrame:
    out = Path(cfg["paths"]["outputs"])
    df = collect_task_runs(out / "runs", task)
    if df.empty:
        raise FileNotFoundError(f"No finished '{task}' runs in {out / 'runs'}. Train one first.")
    _, select, ascending = TASK_COLUMNS[task]
    df = df.sort_values(f"val_{select}", ascending=ascending).reset_index(drop=True)
    d = ensure_dir(out / "comparison")
    df.to_csv(d / f"{task}_comparison.csv", index=False)
    TP.plot_bar_comparison(df.rename(columns={"run_name": "name"}), f"val_{select}", d / f"{task}_comparison.png",
                           f"{task}: validation {select} (selection metric)")
    return df
