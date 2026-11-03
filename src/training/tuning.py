"""Hyperparameter tuning: Grid Search and Random Search behind one interface, plus their comparison.

Each trial = a short training run with some config keys overridden. The score is the VALIDATION
accuracy of the best epoch; the test set is never touched. Trials are logged to the experiment
tracker as nested runs under one parent run per method.
"""
from __future__ import annotations

import copy
import itertools
import logging
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from ..utils.config import AttrDict, deep_merge, flatten_dict, save_config, set_path, to_plain
from ..utils.io import ensure_dir, save_json
from ..utils.tracking import Tracker
from ..visualization import results_plots as R
from .pipeline import run_training

log = logging.getLogger(__name__)


# -------------------------------------------------------------------------------------
# searchers
# -------------------------------------------------------------------------------------
class Searcher(ABC):
    name: str

    @abstractmethod
    def trials(self) -> Iterator[dict]:
        """Yield dicts {dotted.config.key: value}."""

    @abstractmethod
    def __len__(self) -> int: ...


class GridSearcher(Searcher):
    """Every combination of the listed values."""

    name = "grid"

    def __init__(self, space: dict[str, list]):
        self.space = {k: list(v) for k, v in space.items()}

    def __len__(self) -> int:
        n = 1
        for v in self.space.values():
            n *= len(v)
        return n

    def trials(self) -> Iterator[dict]:
        keys = list(self.space)
        for combo in itertools.product(*(self.space[k] for k in keys)):
            yield dict(zip(keys, combo))


class RandomSearcher(Searcher):
    """``n_trials`` independent random draws from distributions."""

    name = "random"

    def __init__(self, space: dict[str, dict], n_trials: int, seed: int = 0):
        self.space, self.n_trials, self.seed = space, int(n_trials), int(seed)

    def __len__(self) -> int:
        return self.n_trials

    @staticmethod
    def _sample(spec: dict, rng: np.random.RandomState):
        kind = spec["type"]
        if kind == "loguniform":
            return float(np.exp(rng.uniform(np.log(spec["low"]), np.log(spec["high"]))))
        if kind == "uniform":
            return float(rng.uniform(spec["low"], spec["high"]))
        if kind == "int":
            return int(rng.randint(spec["low"], spec["high"] + 1))
        if kind == "choice":
            return spec["values"][int(rng.randint(len(spec["values"])))]
        raise ValueError(f"Unknown distribution type '{kind}' (loguniform | uniform | int | choice)")

    def trials(self) -> Iterator[dict]:
        rng = np.random.RandomState(self.seed)
        for _ in range(self.n_trials):
            yield {k: self._sample(spec, rng) for k, spec in self.space.items()}


def build_searcher(method: str, tuning_cfg) -> Searcher:
    if method == "grid":
        return GridSearcher(tuning_cfg["grid"])
    if method == "random":
        r = tuning_cfg["random"]
        return RandomSearcher(r["space"], r["n_trials"], int(tuning_cfg.get("seed", 0)))
    raise ValueError(f"Unknown tuning method '{method}' (grid | random)")


# -------------------------------------------------------------------------------------
# running a search
# -------------------------------------------------------------------------------------
def _trial_cfg(cfg, params: dict, tuning_cfg) -> AttrDict:
    trial = copy.deepcopy(cfg)
    for key, value in params.items():
        set_path(trial, key, value)
    trial["train"]["epochs"] = int(tuning_cfg.get("epochs", trial["train"]["epochs"]))
    trial["data"]["train_fraction"] = float(tuning_cfg.get("train_fraction", 1.0))
    trial["train"]["early_stopping_patience"] = 0
    return trial


def run_search(cfg, method: str, sources=None, tracker: Tracker | None = None,
               max_trials: int | None = None) -> pd.DataFrame:
    """Run one search method; writes results.csv, summary.json and best_config.yaml."""
    from ..utils.tracking import build_tracker

    tcfg = cfg["tuning"]
    searcher = build_searcher(method, tcfg)
    out = ensure_dir(Path(cfg["paths"]["outputs"]) / "tuning" / method)
    tracker = tracker or build_tracker(cfg)
    n = len(searcher) if max_trials is None else min(len(searcher), int(max_trials))
    log.info("%s search: %d trials", method, n)

    rows: list[dict] = []
    t_start = time.time()
    with tracker.run(f"tune_{method}", params={"method": method, "n_trials": n, "tuning": tcfg},
                     tags={"kind": "tuning", "method": method}):
        for i, params in enumerate(itertools.islice(searcher.trials(), n)):
            trial = _trial_cfg(cfg, params, tcfg)
            trial["run_name"] = f"{method}_trial_{i:02d}"
            row = {"trial": i, **params}
            t0 = time.time()
            try:
                res = run_training(trial, sources=sources, tracker=tracker, evaluate_test=False,
                                   run_dir=out / "trials" / f"trial_{i:02d}", make_plots=False)
                row.update(score=float(res["best_val_acc"]), best_epoch=int(res["best_epoch"]), status="ok")
            except Exception as exc:  # noqa: BLE001 - a diverged trial must not kill the search
                log.warning("trial %d failed: %s", i, exc)
                row.update(score=np.nan, best_epoch=-1, status=f"failed: {exc}"[:120])
            row["trial_time_s"] = time.time() - t0
            row["elapsed_s"] = time.time() - t_start
            rows.append(row)
            tracker.log_metrics({"best_score_so_far": float(np.nanmax([r["score"] for r in rows]))}, step=i)
            log.info("trial %d/%d  score=%s  params=%s", i + 1, n, row["score"], params)

    df = pd.DataFrame(rows)
    df.to_csv(out / "results.csv", index=False)
    summary = summarize_search(df, method, list(searcher.trials())[0].keys() if len(searcher) else [])
    save_json(summary, out / "summary.json")
    if summary.get("best_params"):
        best_cfg = _trial_cfg(cfg, summary["best_params"], tcfg)
        # restore the full-length training schedule for the final model
        best_cfg["train"]["epochs"] = cfg["train"]["epochs"]
        best_cfg["data"]["train_fraction"] = 1.0
        best_cfg["run_name"] = f"{cfg.get('run_name', 'model')}_tuned_{method}"
        save_config(best_cfg, out / "best_config.yaml")
    return df


def summarize_search(df: pd.DataFrame, method: str, param_keys) -> dict:
    ok = df[df["score"].notna()]
    if ok.empty:
        return {"method": method, "n_trials": len(df), "n_ok": 0}
    best_row = ok.loc[ok["score"].idxmax()]
    return {
        "method": method,
        "n_trials": int(len(df)),
        "n_ok": int(len(ok)),
        "best_score": float(best_row["score"]),
        "best_params": {k: (best_row[k].item() if hasattr(best_row[k], "item") else best_row[k])
                        for k in param_keys},
        "trials_to_best": int(best_row["trial"]) + 1,
        "time_to_best_min": float(best_row["elapsed_s"] / 60.0),
        "total_time_min": float(df["elapsed_s"].max() / 60.0),
        "mean_score": float(ok["score"].mean()),
        "std_score": float(ok["score"].std(ddof=0)),
        "worst_score": float(ok["score"].min()),
    }


def compare_searches(cfg) -> dict:
    """Grid vs random: table (markdown + json) and a 3-panel figure."""
    base = Path(cfg["paths"]["outputs"]) / "tuning"
    results, summaries = {}, {}
    for method in ("grid", "random"):
        path = base / method / "results.csv"
        if path.exists():
            results[method] = pd.read_csv(path)
            summaries[method] = summarize_search(results[method], method,
                                                 [c for c in results[method].columns
                                                  if "." in c])
    if len(results) < 2:
        raise FileNotFoundError("Run both searches first:  tune --method both")
    out = ensure_dir(base / "comparison")
    R.plot_tuning_comparison(results, out / "grid_vs_random.png")
    table = pd.DataFrame(summaries).T[["n_trials", "best_score", "trials_to_best", "time_to_best_min",
                                       "total_time_min", "mean_score", "std_score", "worst_score"]]
    table.to_csv(out / "grid_vs_random.csv")
    save_json(summaries, out / "grid_vs_random.json")
    return summaries
