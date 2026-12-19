"""Benchmarking for Milestone 2 (Section 5.11 of the brief).

Everything is evaluated on the SAME test images, with the SAME preprocessing and the SAME metric
code, so the numbers are directly comparable.

Colourisation
  * our model (checkpoint)
  * grayscale baseline - output = input (a = b = 0). The "do nothing" reference every colouriser
    must beat; PSNR is high for it because lightness is already correct.
  * an open-source pretrained colouriser (Zhang et al., 2017) run by us, see
    ``open_source_colorizer.py``; skipped when it is not installed.
  * published numbers you add to ``configs/benchmarks_m2.yaml`` (read them from the papers
    yourselves; note the dataset and resolution differ, which is why they are only context).

Captioning
  * our model (checkpoint, beam search)
  * nearest-neighbour retrieval baseline - for each test image, copy a caption of the most similar
    TRAINING image (cosine similarity of the same frozen encoder features). A strong, simple
    baseline: if the decoder does not beat it, it is not really "generating".
  * BLIP (Li et al., 2022, Salesforce/blip-image-captioning-base), an open-source captioner run
    zero-shot on our images. Its output is cleaned with the same caption cleaner. Needs
    ``pip install transformers`` and internet for the first download; skipped otherwise.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

from ..utils.io import ensure_dir, save_json
from ..utils.seed import get_device
from ..visualization import task_plots as TP
from .caption_metrics import caption_metrics
from .open_source_colorizer import NAME as OPEN_SOURCE_NAME, load_open_source_colorizer

log = logging.getLogger(__name__)


def _published(path, task: str) -> list[dict]:
    if not path or not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return [r for r in (data.get(task) or []) if r]


# ------------------------------------------------------------------------------------------------
def benchmark_colorization(checkpoint, bench_path=None, overrides=None, out_dir=None) -> pd.DataFrame:
    from ..data.task_datasets import build_task_splits, colorization_loaders
    from ..training.colorization import _save_examples, evaluate_colorizer, load_colorizer_from_checkpoint
    from ..utils.config import _wrap, apply_overrides

    device = get_device("auto")
    model, ckpt = load_colorizer_from_checkpoint(checkpoint, device)
    cfg = _wrap(ckpt["config"])
    apply_overrides(cfg, overrides)
    out = ensure_dir(out_dir or Path(cfg["paths"]["outputs"]) / "benchmark" / "colorization")
    _, _, test_loader = colorization_loaders(cfg, build_task_splits(cfg))
    ccfg = cfg.get("colorization", {}) or {}
    m = evaluate_colorizer(model, test_loader, device, ccfg, keep=6)
    _save_examples(m["_examples"], out / "examples_ours.png", "Our model")
    keys = ("psnr", "ssim", "mae", "mae_ab", "colorfulness_ratio")
    rows = [{"name": f"ours: {ckpt['config'].get('run_name')}", "kind": "ours", **{k: m[k] for k in keys}},
            {"name": "grayscale baseline (a=b=0)", "kind": "baseline", **{k: m["baseline_gray"][k] for k in keys}}]
    other = load_open_source_colorizer(device)
    if other is not None:
        om = evaluate_colorizer(other, test_loader, device, ccfg, keep=6)
        _save_examples(om["_examples"], out / "examples_open_source.png", OPEN_SOURCE_NAME)
        rows.append({"name": OPEN_SOURCE_NAME, "kind": "open-source", **{k: om[k] for k in keys}})
    for r in _published(bench_path, "colorization"):
        rows.append({"name": r["name"], "kind": "published", **{k: r.get(k) for k in keys},
                     "notes": r.get("notes", ""), "source": r.get("source", "")})
    df = pd.DataFrame(rows)
    df.to_csv(out / "colorization_benchmark.csv", index=False)
    save_json({"test_images": len(test_loader.dataset), "rows": rows}, out / "colorization_benchmark.json")
    TP.plot_bar_comparison(df, "psnr", out / "colorization_benchmark_psnr.png", "Colourisation: test PSNR (dB)")
    return df


# ------------------------------------------------------------------------------------------------
@torch.no_grad()
def _pooled_features(model, loader, device) -> torch.Tensor:
    feats = []
    for images, _ in loader:
        mem = model.encode(images.to(device))         # same frozen encoder (+ projection) as the captioner
        feats.append(F.normalize(mem.mean(1).float(), dim=1).cpu())
    return torch.cat(feats)


def _nearest_neighbour_captions(model, cfg, splits, train_caps, test_loader, device) -> list[str]:
    from ..data.datamodule import _loader
    from ..data.task_datasets import CaptionEvalDataset, plain_eval_transform

    train_ds = CaptionEvalDataset(splits.train_src, splits.train_idx, train_caps, plain_eval_transform(cfg))
    train_loader = _loader(train_ds, int(cfg["data"].get("eval_batch_size", 128)), False, cfg)
    tr, te = _pooled_features(model, train_loader, device), _pooled_features(model, test_loader, device)
    nn_idx = (te @ tr.t()).argmax(1).tolist()
    # the first caption of the most similar training image
    return [train_caps[train_ds.indices[j]][0] for j in nn_idx]


def _blip_captions(loader, cleaner, device, model_name: str) -> list[str] | None:
    try:
        from transformers import BlipForConditionalGeneration, BlipProcessor
    except ImportError:
        log.warning("transformers is not installed -> BLIP benchmark skipped (pip install transformers)")
        return None
    try:
        processor = BlipProcessor.from_pretrained(model_name)
        blip = BlipForConditionalGeneration.from_pretrained(model_name).to(device).eval()
    except Exception as exc:  # noqa: BLE001 - offline, blocked host, ...
        log.warning("could not load %s (%s) -> BLIP benchmark skipped", model_name, exc)
        return None
    out = []
    ds = loader.dataset
    for pos in range(len(ds)):
        img = ds.source.get_image(ds.indices[pos])
        inputs = processor(images=img, text="a photography of a bird", return_tensors="pt").to(device)
        ids = blip.generate(**inputs, max_new_tokens=30, num_beams=3)
        text = processor.decode(ids[0], skip_special_tokens=True)
        out.append(cleaner.normalize(text.replace("a photography of", "")))
    return out


def benchmark_captioning(checkpoint, bench_path=None, overrides=None, out_dir=None, run_blip: bool = True,
                         blip_model: str = "Salesforce/blip-image-captioning-base") -> pd.DataFrame:
    from ..data.task_datasets import build_task_splits
    from ..training.captioning import (caption_loaders, generate_for_loader, load_captioner_from_checkpoint,
                                       prepare_captions)
    from ..utils.config import _wrap, apply_overrides

    device = get_device("auto")
    model, vocab, ckpt = load_captioner_from_checkpoint(checkpoint, device)
    cfg = _wrap(ckpt["config"])
    apply_overrides(cfg, overrides)
    out = ensure_dir(out_dir or Path(cfg["paths"]["outputs"]) / "benchmark" / "caption")
    splits = build_task_splits(cfg)
    train_caps, test_caps, cleaner = prepare_captions(cfg, splits)
    _, _, test_loader = caption_loaders(cfg, splits, train_caps, test_caps, vocab)
    refs = test_loader.dataset.references(range(len(test_loader.dataset)))

    systems: dict[str, tuple[str, list[str]]] = {}
    hyps, _, _ = generate_for_loader(model, test_loader, vocab, device, cfg["caption"])
    systems[f"ours: {ckpt['config'].get('run_name')}"] = ("ours", hyps)
    systems["nearest-neighbour retrieval (same encoder)"] = (
        "baseline", _nearest_neighbour_captions(model, cfg, splits, train_caps, test_loader, device))
    if run_blip:
        blip = _blip_captions(test_loader, cleaner, device, blip_model)
        if blip is not None:
            systems[f"BLIP zero-shot ({blip_model.split('/')[-1]})"] = ("open-source", blip)

    keys = ("bleu1", "bleu4", "rouge_l", "cider", "distinct_captions", "unique_ratio", "mean_length")
    rows = []
    samples = pd.DataFrame({"reference_1": [r[0] for r in refs]})
    for name, (kind, h) in systems.items():
        m = caption_metrics(h, refs)
        rows.append({"name": name, "kind": kind, **{k: m.get(k) for k in keys}})
        samples[name] = h
    for r in _published(bench_path, "caption"):
        rows.append({"name": r["name"], "kind": "published", **{k: r.get(k) for k in keys},
                     "notes": r.get("notes", ""), "source": r.get("source", "")})
    df = pd.DataFrame(rows)
    df.to_csv(out / "caption_benchmark.csv", index=False)
    samples.head(200).to_csv(out / "caption_benchmark_samples.csv", index=False)
    save_json({"test_images": len(refs), "rows": rows}, out / "caption_benchmark.json")
    TP.plot_bar_comparison(df, "bleu4", out / "caption_benchmark_bleu4.png", "Captioning: test BLEU-4")
    TP.plot_bar_comparison(df, "rouge_l", out / "caption_benchmark_rougeL.png", "Captioning: test ROUGE-L")
    TP.plot_bar_comparison(df, "cider", out / "caption_benchmark_cider.png", "Captioning: test CIDEr-D")
    return df
