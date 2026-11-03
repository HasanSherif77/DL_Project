"""Experiment tracking behind a small interface (Strategy pattern).

Training code only talks to :class:`Tracker`; swapping MLflow for Weights & Biases means
writing one more subclass, not touching the trainer.
"""
from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Mapping

from .config import flatten_dict

log = logging.getLogger(__name__)


class Tracker(ABC):
    @abstractmethod
    def start_run(self, name: str, params: Mapping | None = None, tags: Mapping | None = None) -> None: ...

    @abstractmethod
    def log_params(self, params: Mapping) -> None: ...

    @abstractmethod
    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None: ...

    @abstractmethod
    def log_artifact(self, path: str | Path) -> None: ...

    @abstractmethod
    def set_tags(self, tags: Mapping) -> None: ...

    @abstractmethod
    def end_run(self, status: str = "FINISHED") -> None: ...

    @contextmanager
    def run(self, name: str, params: Mapping | None = None, tags: Mapping | None = None):
        """``with tracker.run("name", params): ...`` - ends the run as FAILED on exceptions."""
        self.start_run(name, params, tags)
        try:
            yield self
        except BaseException:
            self.end_run("FAILED")
            raise
        else:
            self.end_run("FINISHED")


class NullTracker(Tracker):
    """Does nothing. Used for tests, smoke runs and when tracking is disabled."""

    def start_run(self, name, params=None, tags=None):
        pass

    def log_params(self, params):
        pass

    def log_metrics(self, metrics, step=None):
        pass

    def log_artifact(self, path):
        pass

    def set_tags(self, tags):
        pass

    def end_run(self, status="FINISHED"):
        pass


def _clean_params(params: Mapping) -> dict[str, str]:
    return {str(k): str(v)[:500] for k, v in flatten_dict(params).items()}


class MLflowTracker(Tracker):
    """MLflow backend. Tracking failures never crash a long training run (they only warn)."""

    def __init__(self, tracking_uri: str, experiment: str, artifact_root: str | Path | None = None):
        import mlflow

        self._mlflow = mlflow
        mlflow.set_tracking_uri(tracking_uri)
        if mlflow.get_experiment_by_name(experiment) is None:
            kwargs = {}
            if artifact_root is not None:
                kwargs["artifact_location"] = Path(artifact_root).resolve().as_uri()
            mlflow.create_experiment(experiment, **kwargs)
        mlflow.set_experiment(experiment)

    def _safe(self, fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - tracking must never kill training
            log.warning("MLflow call failed (%s): %s", getattr(fn, "__name__", fn), exc)

    def start_run(self, name, params=None, tags=None):
        nested = self._mlflow.active_run() is not None
        self._safe(self._mlflow.start_run, run_name=name, nested=nested)
        if params:
            self.log_params(params)
        if tags:
            self.set_tags(tags)

    def log_params(self, params):
        cleaned = _clean_params(params)
        items = list(cleaned.items())
        for i in range(0, len(items), 90):  # MLflow limits params per batch
            self._safe(self._mlflow.log_params, dict(items[i : i + 90]))

    def log_metrics(self, metrics, step=None):
        clean = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float)) and math.isfinite(v)}
        if clean:
            self._safe(self._mlflow.log_metrics, clean, step=step)

    def log_artifact(self, path):
        if Path(path).exists():
            self._safe(self._mlflow.log_artifact, str(path))

    def set_tags(self, tags):
        self._safe(self._mlflow.set_tags, {str(k): str(v) for k, v in tags.items()})

    def end_run(self, status="FINISHED"):
        self._safe(self._mlflow.end_run, status)


def build_tracker(cfg: Mapping[str, Any]) -> Tracker:
    """Create the tracker described by ``cfg.tracking`` (backend: mlflow | none)."""
    tcfg = cfg.get("tracking", {}) or {}
    backend = str(tcfg.get("backend", "mlflow")).lower()
    if backend in ("none", "null", "off"):
        return NullTracker()
    outputs = Path(cfg.get("paths", {}).get("outputs", "outputs")).resolve()
    outputs.mkdir(parents=True, exist_ok=True)
    uri = tcfg.get("uri") or f"sqlite:///{outputs / 'mlflow.db'}"
    try:
        return MLflowTracker(uri, tcfg.get("experiment", "cub-milestone1"), outputs / "mlartifacts")
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not start MLflow (%s). Continuing WITHOUT experiment tracking.", exc)
        return NullTracker()
