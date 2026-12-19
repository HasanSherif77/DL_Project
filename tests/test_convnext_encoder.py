"""The Milestone 1 winner (ConvNeXt-Tiny) as the shared encoder of both Milestone 2 tasks (offline, CPU)."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.vocabulary import Vocabulary  # noqa: E402
from src.models.registry import build_classifier, build_task_encoder  # noqa: E402
from src.training.captioning import build_caption_model  # noqa: E402
from src.training.colorization import build_colorizer  # noqa: E402
from src.utils.config import load_config  # noqa: E402


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    cfg = load_config(ROOT / "configs" / "cls_convnext_tiny.yaml", ["model.pretrained=false"])
    path = tmp_path_factory.mktemp("convnext") / "best.pt"
    torch.save({"model_state": build_classifier(cfg, num_classes=4).state_dict(), "config": cfg.to_dict(),
                "class_names": list("abcd"), "val_acc": 0.5}, path)
    return path


def test_colorizer_on_convnext(checkpoint):
    cfg = load_config(ROOT / "configs" / "color_convnext.yaml", [f"encoder.checkpoint={checkpoint}"])
    encoder, info = build_task_encoder(cfg)
    assert info["encoder_name"] == "convnext_tiny"
    out = build_colorizer(cfg, encoder).eval()(torch.rand(1, 1, 224, 224) * 100)
    assert out.shape == (1, 2, 224, 224)


def test_captioner_on_convnext(checkpoint):
    cfg = load_config(ROOT / "configs" / "cap_lstm_convnext.yaml", [f"encoder.checkpoint={checkpoint}"])
    assert cfg["train"]["monitor"] == "cider" and cfg["caption"]["decoder"] == "lstm"
    encoder, _ = build_task_encoder(cfg)
    vocab = Vocabulary.build(["a red bird"])
    model = build_caption_model(cfg, encoder, vocab)
    assert model.encode(torch.rand(1, 3, 224, 224)).shape == (1, 49, cfg["caption"]["d_model"])
    assert not any(p.requires_grad for p in model.encoder.parameters())
