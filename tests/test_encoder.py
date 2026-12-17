"""The phase 2 encoder comes from a classification checkpoint (offline, CPU)."""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.registry import build_classifier, build_task_encoder  # noqa: E402
from src.utils.config import load_config  # noqa: E402


def test_encoder_is_reused_from_classification_checkpoint(tmp_path):
    cfg = load_config(ROOT / "configs" / "smoke.yaml")
    clf = build_classifier(cfg, num_classes=3)
    path = tmp_path / "best.pt"
    torch.save({"model_state": clf.state_dict(), "config": cfg.to_dict(), "class_names": ["a", "b", "c"],
                "val_acc": 0.5}, path)
    task_cfg = load_config(ROOT / "configs" / "smoke_color.yaml", [f"encoder.checkpoint={path}"])
    enc, info = build_task_encoder(task_cfg)
    assert info["encoder_source"] == "classification_checkpoint"
    for (k, v), (k2, v2) in zip(enc.state_dict().items(), clf.encoder.state_dict().items()):
        assert k == k2 and torch.equal(v, v2)
