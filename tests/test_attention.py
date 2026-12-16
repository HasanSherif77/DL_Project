"""Caption attention maps (offline, CPU)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.sources import SyntheticSource  # noqa: E402
from src.data.vocabulary import Vocabulary  # noqa: E402
from src.models.registry import build_encoder  # noqa: E402
from src.training.captioning import build_caption_model, caption_image  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.visualization.attention import caption_with_attention, plot_attention  # noqa: E402

VOCAB = Vocabulary.build(["a small red bird with a black bill"])


def _model(decoder):
    cfg = load_config(ROOT / "configs" / "smoke_caption.yaml", [f"caption.decoder={decoder}"])
    torch.manual_seed(0)
    model = build_caption_model(cfg, build_encoder(cfg["model"]), VOCAB).eval()
    with torch.no_grad():
        model.decoder.out.bias[VOCAB.eos_idx] = -100.0       # an untrained model must not stop at the first word
    return model, cfg


def test_attention_matches_the_generated_caption(tmp_path):
    model, cfg = _model("lstm")
    image, device = SyntheticSource(3, 2, 80).get_image(0), torch.device("cpu")
    words, att, shown = caption_with_attention(model, VOCAB, image, cfg, device)
    assert " ".join(words) == caption_image(model, VOCAB, image, cfg, device)
    assert len(words) > 0 and att.shape[0] == len(words)
    assert np.allclose(att.sum(axis=(1, 2)), 1, atol=1e-4) and (att >= 0).all()   # one distribution per word
    assert Path(plot_attention(words, att, shown, tmp_path / "attention.png")).exists()


def test_transformer_decoder_is_rejected_with_a_clear_message():
    model, cfg = _model("transformer")
    with pytest.raises(ValueError, match="LSTM"):
        caption_with_attention(model, VOCAB, SyntheticSource(3, 2, 80).get_image(0), cfg, torch.device("cpu"))


def test_cli_predict_attention(tmp_path):
    from src.cli import main

    img = tmp_path / "bird.png"
    SyntheticSource(3, 2, 80).get_image(1).save(img)
    assert main(["train", "--task", "caption", "--config", str(ROOT / "configs" / "smoke_caption.yaml"),
                 "--override", f"paths.outputs={tmp_path}", "caption.decoder=lstm"]) == 0
    assert main(["predict", "--task", "caption", "--image", str(img), "--attention", "--output", str(tmp_path / "c.png"),
                 "--checkpoint", str(tmp_path / "runs" / "smoke_caption" / "best.pt")]) == 0
    assert (tmp_path / "c.png").exists() and (tmp_path / "c_attention.png").exists()
