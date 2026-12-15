"""One complete classification run: data -> model -> train -> evaluate -> save everything."""
from __future__ import annotations

import logging
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..data.datamodule import build_dataloaders
from ..evaluation.metrics import classification_metrics, confusion, most_confused_pairs, per_class_report
from ..evaluation.predict import collect_predictions
from ..models.registry import build_classifier, load_classifier_from_checkpoint
from ..utils.config import AttrDict, save_config
from ..utils.io import ensure_dir, save_json, timestamp
from ..utils.seed import get_device, set_seed
from ..utils.tracking import Tracker, build_tracker
from ..visualization import results_plots as R
from .trainer import Trainer

log = logging.getLogger(__name__)


def make_run_name(cfg) -> str:
    return str(cfg.get("run_name") or f"{cfg['model']['name']}_{timestamp()}")


def evaluate_split(model, loader, device, class_names, out_dir: Path | None, prefix: str,
                   make_plots: bool = True) -> dict:
    """Metrics, per-class report and confusion matrix for one split."""
    preds = collect_predictions(model, loader, device)
    n_cls = len(class_names)
    m = classification_metrics(preds["targets"], preds["preds"], preds["logits"], n_cls)
    if out_dir is not None:
        report = per_class_report(preds["targets"], preds["preds"], class_names)
        report.to_csv(out_dir / f"{prefix}_per_class.csv", index=False)
        cm = confusion(preds["targets"].numpy(), preds["preds"].numpy(), n_cls)
        np.save(out_dir / f"{prefix}_confusion_matrix.npy", cm)
        m["most_confused_pairs"] = most_confused_pairs(cm, class_names)
        if make_plots:
            R.plot_confusion_matrix(cm, out_dir / f"{prefix}_confusion_matrix.png",
                                    f"{prefix}: confusion matrix (row-normalised)")
            R.plot_per_class_f1(report, out_dir / f"{prefix}_hardest_classes.png")
    return m


def run_training(cfg, sources=None, tracker: Tracker | None = None, evaluate_test: bool = True,
                 run_dir: str | Path | None = None, make_plots: bool = True) -> dict:
    """Train according to ``cfg`` and return the metrics dict (also saved as metrics.json)."""
    seed = int(cfg.get("seed", 0))
    set_seed(seed, bool(cfg["train"].get("deterministic", False)))
    device = get_device(cfg.get("device", "auto"))
    run_name = make_run_name(cfg)
    run_dir = ensure_dir(run_dir or Path(cfg["paths"]["outputs"]) / "runs" / run_name)
    save_config(cfg, run_dir / "config.yaml")

    bundle = build_dataloaders(cfg, sources, include_test=evaluate_test)
    model = build_classifier(cfg, num_classes=len(bundle.class_names))
    n_params = model.num_parameters()
    log.info("run '%s' on %s | %s | %.2fM parameters | train/val/test = %d/%d/%s",
             run_name, device, cfg["model"]["name"], n_params / 1e6,
             len(bundle.train_loader.dataset), len(bundle.val_loader.dataset),
             len(bundle.test_loader.dataset) if bundle.test_loader else "-")

    tracker = tracker or build_tracker(cfg)
    tags = {"model": cfg["model"]["name"], "pretrained": cfg["model"].get("pretrained"),
            "freeze_encoder_epochs": cfg["train"].get("freeze_encoder_epochs", 0)}
    with tracker.run(run_name, params=cfg, tags=tags):
        trainer = Trainer(model, cfg, device, bundle.class_names, run_dir, tracker)
        result = trainer.fit(bundle.train_loader, bundle.val_loader)

        # evaluate the BEST checkpoint (by validation accuracy), not the last epoch
        if result.best_ckpt and result.best_ckpt.exists():
            best_model, _ = load_classifier_from_checkpoint(result.best_ckpt, device)
        else:
            best_model = model
        val_metrics = evaluate_split(best_model, bundle.val_loader, device, bundle.class_names,
                                     run_dir if make_plots else None, "val", make_plots)
        metrics = {
            "run_name": run_name,
            "model": cfg["model"]["name"],
            "pretrained": bool(cfg["model"].get("pretrained", False)),
            "freeze_encoder_epochs": cfg["train"].get("freeze_encoder_epochs", 0),
            "num_params": n_params,
            "best_epoch": result.best_epoch,
            "epochs_run": result.epochs_run,
            "train_time_s": result.train_time_s,
            "val": val_metrics,
            "checkpoint": str(result.best_ckpt) if result.best_ckpt else None,
            "seed": seed,
            "device": str(device),
            "torch": torch.__version__,
            "python": platform.python_version(),
        }
        final = {f"final_val_{k}": v for k, v in val_metrics.items() if isinstance(v, float)}
        if evaluate_test and bundle.test_loader is not None:
            test_metrics = evaluate_split(best_model, bundle.test_loader, device, bundle.class_names,
                                          run_dir if make_plots else None, "test", make_plots)
            metrics["test"] = test_metrics
            final.update({f"final_test_{k}": v for k, v in test_metrics.items() if isinstance(v, float)})

        save_json(metrics, run_dir / "metrics.json")
        if make_plots:
            R.plot_training_curves(result.history, run_dir / "curves.png", run_name)
        tracker.log_metrics(final)
        tracker.set_tags({"checkpoint": str(result.best_ckpt)})
        for name in ("metrics.json", "history.csv", "curves.png", "config.yaml", "test_confusion_matrix.png"):
            tracker.log_artifact(run_dir / name)
        if cfg.get("tracking", {}).get("log_checkpoints") and result.best_ckpt:
            tracker.log_artifact(result.best_ckpt)

    metrics["run_dir"] = str(run_dir)
    metrics["best_val_acc"] = result.best_val_acc
    return metrics


def collect_runs(runs_dir: str | Path) -> pd.DataFrame:
    """Read every ``metrics.json`` below ``runs_dir`` into one table (for comparison / selection)."""
    import json

    rows = []
    for path in sorted(Path(runs_dir).glob("*/metrics.json")):
        with open(path, encoding="utf-8") as handle:
            m = json.load(handle)
        if m.get("task", "classification") != "classification":
            continue                      # colourisation / captioning runs live in the same folder
        row = {
            "run_name": m["run_name"], "model": m["model"], "pretrained": m["pretrained"],
            "freeze_encoder_epochs": m.get("freeze_encoder_epochs", 0),
            "params_M": m["num_params"] / 1e6, "best_epoch": m["best_epoch"],
            "train_time_min": m["train_time_s"] / 60.0,
            "val_acc": m["val"]["accuracy"], "val_f1_macro": m["val"]["f1_macro"],
        }
        if "test" in m:
            row.update(test_acc=m["test"]["accuracy"], test_top5=m["test"].get("top5_accuracy"),
                       test_precision_macro=m["test"]["precision_macro"],
                       test_recall_macro=m["test"]["recall_macro"], test_f1_macro=m["test"]["f1_macro"])
        rows.append(row)
    return pd.DataFrame(rows)


def compare_runs(cfg, runs_dir: str | Path | None = None) -> pd.DataFrame:
    """Model comparison table + figure. The final model is selected on VALIDATION accuracy."""
    out = Path(cfg["paths"]["outputs"])
    df = collect_runs(runs_dir or out / "runs")
    if df.empty:
        raise FileNotFoundError("No finished runs found. Train at least one model first.")
    best = df.sort_values("val_acc", ascending=False).iloc[0]["run_name"]
    df = df.sort_values("val_acc", ascending=False).reset_index(drop=True)
    ensure_dir(out / "comparison")
    df.to_csv(out / "comparison" / "model_comparison.csv", index=False)
    (out / "comparison" / "model_comparison.md").write_text(df.round(4).to_markdown(index=False)
                                                           if _has_tabulate() else df.round(4).to_string(index=False),
                                                           encoding="utf-8")
    R.plot_model_comparison(df, out / "comparison" / "model_comparison.png", best)
    log.info("selected model (highest validation accuracy): %s", best)
    return df


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False
