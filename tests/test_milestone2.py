"""Milestone 2 tests: colourisation + captioning (offline, CPU, ~1 min):  python -m pytest -q"""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.color import AB_SCALE, lab_to_rgb, merge_lab, rgb_to_lab, split_lab  # noqa: E402
from src.data.vocabulary import Vocabulary  # noqa: E402
from src.evaluation.caption_metrics import caption_metrics, corpus_bleu, rouge_l  # noqa: E402
from src.evaluation.colorization_metrics import batch_colorization_metrics  # noqa: E402
from src.models.captioning import CaptionModel, build_caption_decoder, generate  # noqa: E402
from src.models.colorization import ColorizationModel  # noqa: E402
from src.models.registry import available_encoders, build_classifier, build_encoder, build_task_encoder  # noqa: E402
from src.utils.config import load_config  # noqa: E402


# ---- Lab colour space ----------------------------------------------------------------------------------
def test_lab_known_values_and_roundtrip():
    red = rgb_to_lab(torch.tensor([1.0, 0, 0]).view(1, 3, 1, 1)).flatten()
    assert red.tolist() == pytest.approx([53.24, 80.09, 67.20], abs=0.05)   # reference sRGB red in Lab (D65)
    white = rgb_to_lab(torch.ones(1, 3, 1, 1)).flatten()
    assert white.tolist() == pytest.approx([100.0, 0.0, 0.0], abs=0.01)
    x = torch.rand(2, 3, 8, 8)
    assert torch.allclose(lab_to_rgb(rgb_to_lab(x)), x, atol=1e-4)
    L, ab = split_lab(x)
    assert L.shape == (2, 1, 8, 8) and ab.abs().max() <= 1.0 and torch.allclose(merge_lab(L, ab), x, atol=1e-4)


def test_colorization_metrics_perfect_and_gray():
    x = torch.rand(2, 3, 16, 16)
    L, ab = split_lab(x)
    perfect = batch_colorization_metrics(x, x, ab, ab)
    assert perfect["mae"].max() < 1e-4 and perfect["ssim"].min() > 0.999 and perfect["psnr"].min() > 60
    gray = batch_colorization_metrics(merge_lab(L, torch.zeros_like(ab)), x, torch.zeros_like(ab), ab)
    assert gray["psnr"].max() < perfect["psnr"].min()


# ---- U-Net on every encoder --------------------------------------------------------------------------------
@pytest.mark.parametrize("name", available_encoders())
def test_unet_output_shape_for_every_encoder(name):
    enc = build_encoder({"name": name, "pretrained": False, "scratch": {"widths": [8, 16, 32, 64], "blocks": [1, 1, 1, 1],
                                                                       "stem_channels": 8}})
    pyr = enc.forward_pyramid(torch.zeros(1, 3, 64, 64))
    assert pyr[-1].shape[1] == enc.out_channels                      # last level = the classification features
    model = ColorizationModel(enc, (16, 16, 8, 8))
    out = model(torch.rand(2, 1, 72, 96) * 100)                      # odd size: not a multiple of 32
    assert out.shape == (2, 2, 72, 96) and out.abs().max() <= 1.0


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


# ---- vocabulary + metrics -------------------------------------------------------------------------------
def test_vocabulary_encode_decode():
    v = Vocabulary.build(["a red bird", "a red bird", "a blue bird", "rare"], min_freq=2)
    assert v.itos[:4] == ["<pad>", "<bos>", "<eos>", "<unk>"] and "rare" not in v.stoi and "blue" not in v.stoi
    ids = v.encode("a red bird flies", max_len=3)
    assert ids[0] == v.bos_idx and ids[-1] == v.eos_idx and len(ids) == 5
    assert v.decode(ids + [v.stoi["red"]]) == "a red bird"           # stops at <eos>
    assert v.decode(v.encode("a blue bird")) == "a <unk> bird"


def test_bleu_and_rouge_known_values():
    refs = [["the bird has a red crown", "a small bird with a red head"]]
    assert corpus_bleu(["the bird has a red crown"], refs)["bleu4"] == pytest.approx(1.0)
    assert corpus_bleu(["blue water"], refs)["bleu1"] == 0.0
    assert rouge_l("the bird has a red crown", refs[0]) == pytest.approx(1.0)
    assert 0 < rouge_l("a bird red", refs[0]) < 1
    m = caption_metrics(["a b", "a b", "c d"], [["a b"], ["a b"], ["c d"]])
    assert m["unique_ratio"] == pytest.approx(1 / 3)


# ---- caption model + generation -------------------------------------------------------------------------
@pytest.mark.parametrize("decoder", ["lstm", "transformer"])
def test_caption_model_forward_and_generation(decoder):
    enc = build_encoder({"name": "scratch_resnet", "pretrained": False,
                         "scratch": {"widths": [8, 16], "blocks": [1, 1], "stem_channels": 8}})
    ccfg = {"decoder": decoder, "d_model": 16, "nhead": 2, "num_layers": 1, "ff_dim": 32, "embed_dim": 8,
            "hidden": 16, "attn_dim": 8, "max_len": 10}
    dec, d = build_caption_decoder(ccfg, vocab_size=12, pad_idx=0)
    model = CaptionModel(enc, dec, d)
    assert all(not p.requires_grad for p in model.encoder.parameters())   # encoder frozen
    model.train()
    assert not model.encoder.training                                     # frozen BatchNorm too
    x, tokens = torch.rand(3, 3, 32, 32), torch.randint(1, 12, (3, 7))
    assert model(x, tokens).shape == (3, 7, 12)
    for beam in (1, 3):
        seqs = generate(model, x, bos=1, eos=2, max_len=6, beam_size=beam)
        assert len(seqs) == 3 and all(len(s) <= 7 and 1 not in s and 0 not in s and 2 not in s for s in seqs)


def test_beam_search_finds_better_sequence_than_greedy():
    """Toy decoder where the greedy first word leads to a bad continuation."""
    class Toy(torch.nn.Module):
        def forward(self, memory, tokens):
            B, T = tokens.shape
            logits = torch.full((B, T, 5), -10.0)
            last = tokens[:, -1]
            for b in range(B):
                if T == 1:
                    logits[b, -1, 3], logits[b, -1, 4] = 0.0, -0.2           # 3 slightly better than 4
                elif last[b] == 3:
                    logits[b, -1, :] = 0.0                                    # after 3: everything uncertain
                elif last[b] == 4:
                    logits[b, -1, 2] = 5.0                                    # after 4: <eos> is certain
                else:
                    logits[b, -1, 2] = 5.0
            return logits

    class M(torch.nn.Module):
        decoder = Toy()

        def encode(self, x):
            return torch.zeros(x.shape[0], 1, 1)

    greedy = generate(M(), torch.zeros(1, 3, 4, 4), bos=1, eos=2, max_len=3, beam_size=1, banned=(0,))
    beam = generate(M(), torch.zeros(1, 3, 4, 4), bos=1, eos=2, max_len=3, beam_size=2, banned=(0,))
    assert greedy[0][0] == 3 and beam[0] == [4]


# ---- CLI end to end ----------------------------------------------------------------------------------------
def test_cli_colorization_and_caption(tmp_path):
    from src.cli import main
    from src.data.sources import SyntheticSource

    ov = ["--override", f"paths.outputs={tmp_path}"]
    img = tmp_path / "bird.png"
    SyntheticSource(3, 2, 80).get_image(1).save(img)
    for task, cfg, run in (("colorization", "smoke_color.yaml", "smoke_color"), ("caption", "smoke_caption.yaml", "smoke_caption")):
        assert main(["train", "--task", task, "--config", str(ROOT / "configs" / cfg), *ov]) == 0
        ckpt = tmp_path / "runs" / run / "best.pt"
        assert ckpt.exists() and (tmp_path / "runs" / run / "metrics.json").exists()
        assert main(["evaluate", "--task", task, "--checkpoint", str(ckpt), "--split", "val"]) == 0
        assert main(["predict", "--task", task, "--image", str(img), "--checkpoint", str(ckpt),
                     "--output", str(tmp_path / f"{task}.png")]) == 0
        assert main(["compare", "--task", task, "--config", str(ROOT / "configs" / "smoke.yaml"), *ov]) == 0
    assert (tmp_path / "colorization.png").exists()
    assert main(["benchmark", "--task", "colorization", "--checkpoint", str(tmp_path / "runs" / "smoke_color" / "best.pt"),
                 *ov]) == 0
    assert main(["benchmark", "--task", "caption", "--no-blip",
                 "--checkpoint", str(tmp_path / "runs" / "smoke_caption" / "best.pt"), *ov]) == 0
