"""Fast unit tests (no internet, no GPU):  python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.captions import CaptionCleaner, CaptionCleaningConfig, caption_stats, split_description  # noqa: E402
from src.data.datamodule import build_dataloaders  # noqa: E402
from src.data.eda import find_duplicate_groups, scan_images  # noqa: E402
from src.data.sources import SyntheticSource  # noqa: E402
from src.data.splits import stratified_split, subsample_stratified  # noqa: E402
from src.data.transforms import PRESETS, build_eval_transform, build_train_transform  # noqa: E402
from src.evaluation.metrics import classification_metrics, confusion  # noqa: E402
from src.models.registry import available_encoders, build_classifier  # noqa: E402
from src.training.trainer import Trainer, build_optimizer, build_scheduler  # noqa: E402
from src.training.tuning import GridSearcher, RandomSearcher  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.visualization.gradcam import GradCAM, select_examples  # noqa: E402


@pytest.fixture()
def cfg(tmp_path):
    c = load_config(ROOT / "configs" / "smoke.yaml")
    c["paths"]["outputs"] = str(tmp_path)
    return c


# ---- config -----------------------------------------------------------------------------
def test_config_inheritance_and_overrides():
    c = load_config(ROOT / "configs" / "cls_resnet18.yaml", ["train.lr=1e-4", "data.batch_size=8"])
    assert c.model.name == "resnet18" and c.data.image_size == 224  # inherited from base.yaml
    assert c.train.lr == pytest.approx(1e-4) and c.data.batch_size == 8


def test_scientific_notation_strings_become_floats(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("train:\n  lr: 1e-3\n")
    assert load_config(p).train.lr == pytest.approx(1e-3)


# ---- splits ---------------------------------------------------------------------------------
def test_stratified_split_covers_every_class_and_has_no_overlap():
    labels = [i % 7 for i in range(70)]
    tr, va = stratified_split(labels, 0.2, seed=1)
    assert not set(tr) & set(va) and len(tr) + len(va) == 70
    assert {labels[i] for i in va} == set(range(7))
    assert tr == stratified_split(labels, 0.2, seed=1)[0]  # reproducible


def test_subsample_keeps_one_per_class():
    labels = [i % 5 for i in range(50)]
    kept = subsample_stratified(list(range(50)), labels, 0.05, seed=0)
    assert {labels[i] for i in kept} == set(range(5))


# ---- captions -----------------------------------------------------------------------------
def test_split_description():
    assert split_description("a b c\n\n d e f \n") == ["a b c", "d e f"]
    assert split_description("a b c\\nd e f") == ["a b c", "d e f"]
    assert split_description(None) == []


def test_caption_cleaning_steps():
    cl = CaptionCleaner(CaptionCleaningConfig(typo_correction=False))
    assert cl.normalize("This Bird, is GREY!!") == "this bird is gray"
    out = cl.clean_description("This bird is red.\nthis bird is RED\nbird\n\nA small blue bird.")
    assert out == ["this bird is red", "a small blue bird"]  # duplicate + too short removed


def test_typo_correction_is_conservative():
    good = ["the bird has a yellow beak"] * 10 + ["the bird has a yelow beak"]
    cl = CaptionCleaner().fit(["\n".join(good)])
    assert cl.suggest_correction("yelow") == "yellow"
    assert cl.suggest_correction("yellow") is None  # frequent words are never changed
    assert "yellow" in cl.clean_caption("the bird has a yelow beak")


def test_caption_stats():
    s = caption_stats([["a b c", "a b"], ["a b c d"]])
    assert s["n_captions"] == 3 and s["vocab_size"] == 4 and s["length_max"] == 4


# ---- images / eda -----------------------------------------------------------------------------
def test_scan_and_duplicates():
    src = SyntheticSource(3, 4, 32)
    df = scan_images(src)
    assert len(df) == 12 and not df["corrupted"].any()
    df["split"] = "train"
    df.loc[1, "dhash"] = df.loc[0, "dhash"]
    assert any(len(g) >= 2 for g in find_duplicate_groups(df))


def test_transforms_output_shape(cfg):
    img = SyntheticSource(2, 2, 64).get_image(0)
    for preset in PRESETS:
        cfg["data"]["augmentation"] = {"preset": preset}
        assert build_train_transform(cfg)(img).shape == (3, 64, 64)
    assert build_eval_transform(cfg)(img).shape == (3, 64, 64)


def test_dataloaders_have_disjoint_splits(cfg):
    b = build_dataloaders(cfg)
    assert not set(b.splits["train"]) & set(b.splits["val"])
    x, y = next(iter(b.train_loader))
    assert x.shape[1:] == (3, 64, 64) and y.dtype == torch.long


# ---- models --------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["scratch_resnet", "resnet18", "efficientnet_b0", "convnext_tiny", "resnet50"])
def test_every_encoder_builds_and_runs(cfg, name):
    cfg["model"].update(name=name, pretrained=False)
    m = build_classifier(cfg, 5).eval()
    with torch.no_grad():
        assert m(torch.randn(2, 3, 64, 64)).shape == (2, 5)
        assert m.encoder.forward_features(torch.randn(1, 3, 64, 64)).shape[1] == m.encoder.out_channels


def test_registry_lists_all_encoders():
    assert {"scratch_resnet", "resnet18", "resnet50", "efficientnet_b0", "convnext_tiny"} <= set(available_encoders())


def test_frozen_encoder_stays_fixed(cfg):
    m = build_classifier(cfg, 5)
    m.set_encoder_trainable(False)
    m.train()
    assert not m.encoder.training and all(not p.requires_grad for p in m.encoder.parameters())
    m.set_encoder_trainable(True)
    m.train()
    assert m.encoder.training


# ---- training ----------------------------------------------------------------------------------------
def test_optimizer_groups_and_scheduler(cfg):
    cfg["train"]["encoder_lr_mult"] = 0.1
    m = build_classifier(cfg, 5)
    opt = build_optimizer(m, cfg["train"])
    lrs = {g["name"]: g["lr"] for g in opt.param_groups}
    assert lrs["encoder_decay"] == pytest.approx(lrs["head_decay"] * 0.1)
    assert all(g["weight_decay"] == 0 for g in opt.param_groups if g["name"].endswith("nodecay"))
    cfg["train"].update(epochs=4, warmup_epochs=1)
    sch = build_scheduler(opt, cfg["train"], steps_per_epoch=10)
    seen = []
    for _ in range(40):
        seen.append(opt.param_groups[-1]["lr"])
        opt.step()
        sch.step()
    assert seen[0] < seen[9] and seen[-1] < seen[10]  # warm-up then decay


def test_training_learns_and_freeze_schedule(cfg, tmp_path):
    cfg["train"].update(epochs=6, freeze_encoder_epochs=2, lr=0.01)
    b = build_dataloaders(cfg)
    m = build_classifier(cfg, len(b.class_names))
    res = Trainer(m, cfg, torch.device("cpu"), b.class_names, tmp_path / "run").fit(b.train_loader, b.val_loader)
    assert res.best_val_acc > 1 / len(b.class_names)  # better than chance
    assert (tmp_path / "run" / "best.pt").exists() and len(res.history) == 6


# ---- metrics / explainability -----------------------------------------------------------------------
def test_metrics():
    t, p = np.array([0, 1, 2, 2]), np.array([0, 1, 1, 2])
    logits = torch.eye(3)[p]
    m = classification_metrics(t, p, logits, 3)
    assert m["accuracy"] == 0.75 and m["top5_accuracy"] == 1.0 and 0 < m["f1_macro"] < 1
    assert confusion(t, p, 3).sum() == 4


def test_gradcam_works_even_with_frozen_encoder(cfg):
    m = build_classifier(cfg, 5).eval()
    m.set_encoder_trainable(False)
    with GradCAM(m) as cam_fn:
        cam, logits, idx = cam_fn(torch.randn(2, 3, 64, 64))
    assert cam.shape == (2, 64, 64) and cam.min() >= 0 and cam.max() <= 1.0 + 1e-6
    assert logits.shape == (2, 5) and idx.shape == (2,)


def test_select_examples_prefers_confident_errors():
    t = np.array([0, 0, 0, 1, 1])
    p = np.array([0, 1, 1, 1, 0])
    conf = np.array([0.9, 0.6, 0.95, 0.8, 0.7])
    ok, bad = select_examples(t, p, conf, 2, 2)
    assert set(ok) <= {0, 3} and bad == [2, 4]


# ---- tuning ----------------------------------------------------------------------------------------------
def test_searchers():
    g = GridSearcher({"a": [1, 2], "b": [3, 4, 5]})
    assert len(g) == 6 and len(list(g.trials())) == 6
    space = {"lr": {"type": "loguniform", "low": 1e-4, "high": 1e-2}, "bs": {"type": "choice", "values": [32, 64]}}
    r1, r2 = list(RandomSearcher(space, 5, seed=3).trials()), list(RandomSearcher(space, 5, seed=3).trials())
    assert r1 == r2 and all(1e-4 <= t["lr"] <= 1e-2 and t["bs"] in (32, 64) for t in r1)


# ---- CLI end to end ---------------------------------------------------------------------------------------
def test_cli_eda_train_gradcam(tmp_path):
    from src.cli import main

    ov = ["--override", f"paths.outputs={tmp_path}"]
    cfg = str(ROOT / "configs" / "smoke.yaml")
    assert main(["eda", "--config", cfg, *ov]) == 0
    assert (tmp_path / "eda" / "eda_summary.json").exists() and (tmp_path / "data" / "captions_clean.json").exists()
    assert main(["train", "--task", "classification", "--config", cfg, *ov]) == 0
    ckpt = tmp_path / "runs" / "smoke_test" / "best.pt"
    assert ckpt.exists()
    assert main(["gradcam", "--checkpoint", str(ckpt), "--num-correct", "2", "--num-wrong", "2",
                 "--override", f"paths.outputs={tmp_path}"]) == 0
    assert main(["compare", "--config", cfg, *ov]) == 0
    assert main(["train", "--task", "caption", "--config", cfg]) == 2  # Milestone 2 task


# ---- Hugging Face loader (mocked in the exact CUB format: image, label, description, file_name, id) -------
def _fake_cub(n_per_class, names, label_as_string=False, seed=0):
    from datasets import ClassLabel, Dataset, Features, Image as HFImage, Value

    src = SyntheticSource(len(names), n_per_class, 48, seed=seed)
    labels = src.labels
    feats = {
        "image": HFImage(),
        "label": Value("string") if label_as_string else ClassLabel(names=names),
        "description": Value("string"),
        "file_name": Value("string"),
        "id": Value("int64"),
    }
    data = {
        "image": [src.get_image(i) for i in range(len(src))],
        "label": [names[l] for l in labels] if label_as_string else labels,
        "description": [src.get_description(i) for i in range(len(src))],
        "file_name": [f"Bird_{i:04d}.jpg" for i in range(len(src))],
        "id": list(range(len(src))),
    }
    return Dataset.from_dict(data, features=Features(feats))


@pytest.mark.parametrize("as_string", [False, True])
def test_hf_source_matches_cub_format(monkeypatch, cfg, as_string):
    import datasets

    names = ["001.Black_footed_Albatross", "002.Laysan_Albatross", "003.Sooty_Albatross"]
    train = _fake_cub(6, names, as_string, seed=1)
    test = _fake_cub(3, names, as_string, seed=2)
    monkeypatch.setattr(datasets, "load_dataset", lambda name, split=None, cache_dir=None: train if "train" in name else test)
    cfg["data"]["source"] = "hf"
    from src.data.sources import build_sources

    tr, te = build_sources(cfg)
    assert tr.class_names == ["Black footed Albatross", "Laysan Albatross", "Sooty Albatross"]
    assert len(tr) == 18 and len(te) == 9 and set(te.labels) == {0, 1, 2}
    assert tr.get_image(0).mode == "RGB" and tr.get_file_name(2) == "Bird_0002.jpg"
    assert len(split_description(tr.get_description(0))) == 5  # blank line is dropped
    assert len(tr.descriptions()) == 18
    b = build_dataloaders(cfg, (tr, te))
    x, y = next(iter(b.train_loader))
    assert x.shape[1:] == (3, 64, 64)
