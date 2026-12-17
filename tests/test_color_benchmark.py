"""Colourisation benchmark, with and without the open-source model (offline)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation import open_source_colorizer as OSC  # noqa: E402
from src.evaluation import task_benchmark as TB  # noqa: E402
from tests.test_open_source_colorizer import FakeNet  # noqa: E402


@pytest.mark.parametrize("installed", [True, False])
def test_benchmark_rows(tmp_path, monkeypatch, installed):
    from src.training.colorization import run_colorization
    from src.utils.config import load_config

    m = run_colorization(load_config(ROOT / "configs" / "smoke_color.yaml", [f"paths.outputs={tmp_path}", "train.epochs=1"]))
    other = OSC.OpenSourceColorizer(FakeNet()) if installed else None
    monkeypatch.setattr(TB, "load_open_source_colorizer", lambda device: other)
    df = TB.benchmark_colorization(m["checkpoint"], overrides=[f"paths.outputs={tmp_path}"])
    assert df["kind"].tolist() == ["ours", "baseline"] + (["open-source"] if installed else [])
    assert df["psnr"].notna().all()
    assert (tmp_path / "benchmark" / "colorization" / "examples_open_source.png").exists() == installed
