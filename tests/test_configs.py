"""Every experiment config must load and refer to runs that another config produces."""
import sys
from pathlib import Path

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.registry import available_encoders  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.visualization import results_plots, task_plots  # noqa: E402

CONFIGS = {p.stem: load_config(p) for p in sorted((ROOT / "configs").glob("*.yaml")) if not p.stem.startswith("benchmarks")}


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_config_is_complete(name):
    cfg = CONFIGS[name]
    assert cfg["model"]["name"] in available_encoders()
    assert int(cfg["train"]["epochs"]) > 0 and float(cfg["train"]["lr"]) > 0


def test_run_names_are_unique():
    names = [c["run_name"] for k, c in CONFIGS.items() if k != "base" and c.get("run_name")]
    assert len(names) == len(set(names))                # two configs would overwrite each other's results


def test_encoder_checkpoints_come_from_a_classifier_config():
    classifiers = {c["run_name"]: c["model"]["name"] for k, c in CONFIGS.items() if k.startswith("cls_")}
    checked = 0
    for name, cfg in CONFIGS.items():
        ckpt = (cfg.get("encoder") or {}).get("checkpoint")
        if ckpt:
            run = Path(ckpt).parent.name
            assert run in classifiers, f"{name}: no cls_*.yaml trains '{run}'"
            assert classifiers[run] == cfg["model"]["name"], f"{name}: model.name differs from the checkpoint's encoder"
            checked += 1
    assert checked >= 6


def test_caption_figure_texts_do_not_overlap(tmp_path, monkeypatch):
    figures = []
    monkeypatch.setattr(task_plots, "_save", lambda fig, path: (figures.append(fig), results_plots._save(fig, path))[1])
    long_text = "this is a small bird with a very long description " * 3
    task_plots.plot_caption_examples(np.random.rand(8, 32, 32, 3), [long_text] * 8, [[long_text] * 2] * 8,
                                     tmp_path / "captions.png", "examples")
    fig = figures[0]
    renderer = FigureCanvasAgg(fig).get_renderer()
    cols = 4
    for c in range(cols):                               # references of row 1 end above the title of row 2
        refs = fig.axes[cols + c].texts[0].get_window_extent(renderer)
        next_title = fig.axes[2 * cols + c]._left_title.get_window_extent(renderer)
        assert refs.y0 >= next_title.y1
