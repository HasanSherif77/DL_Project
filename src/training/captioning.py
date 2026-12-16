"""Task 2.2 - train / evaluate / predict for image captioning."""
from __future__ import annotations

import logging
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..data.captions import CaptionCleaner, CaptionCleaningConfig
from ..data.datamodule import _loader
from ..data.task_datasets import (CaptionEvalDataset, CaptionTrainDataset, TaskSplits, build_task_splits,
                                  geometric_train_transform, make_caption_collate, plain_eval_transform)
from ..data.vocabulary import Vocabulary
from ..evaluation.caption_metrics import caption_metrics, rouge_l
from ..models.captioning import CaptionModel, build_caption_decoder, generate
from ..models.registry import build_task_encoder, rebuild_encoder
from ..utils.config import save_config
from ..utils.io import ensure_dir, save_json
from ..utils.seed import get_device, set_seed
from ..utils.tracking import Tracker, build_tracker
from ..visualization import task_plots as TP
from .epoch_trainer import EpochTrainer

log = logging.getLogger(__name__)
CURVE_METRICS = ("bleu4", "cider", "rouge_l", "distinct_captions")


# ---------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------
def _descriptions(src) -> list[str]:
    if hasattr(src, "descriptions"):
        return src.descriptions()
    return [src.get_description(i) or "" for i in range(len(src))]


def prepare_captions(cfg, splits: TaskSplits) -> tuple[list[list[str]], list[list[str]], CaptionCleaner]:
    """Split + clean every description with the SAME cleaner as the EDA (Task 1.1).

    The cleaner's vocabulary statistics (used for typo correction) are fitted on the training part
    only, so nothing from validation/test influences the preprocessing.
    """
    cleaner = CaptionCleaner(CaptionCleaningConfig.from_dict(cfg.get("caption_cleaning")))
    train_desc, test_desc = _descriptions(splits.train_src), _descriptions(splits.test_src)
    cleaner.fit([train_desc[i] for i in splits.train_idx])
    return ([cleaner.clean_description(t) for t in train_desc],
            [cleaner.clean_description(t) for t in test_desc], cleaner)


def caption_loaders(cfg, splits: TaskSplits, train_caps, test_caps, vocab: Vocabulary):
    d, ccfg = cfg["data"], cfg["caption"]
    bs, ebs = int(d.get("batch_size", 64)), int(d.get("eval_batch_size", 128))
    max_len = int(ccfg.get("max_len", 30))
    tr = CaptionTrainDataset(splits.train_src, splits.train_idx, train_caps, vocab, geometric_train_transform(cfg), max_len)
    va = CaptionEvalDataset(splits.train_src, splits.val_idx, train_caps, plain_eval_transform(cfg))
    te = CaptionEvalDataset(splits.test_src, splits.test_idx, test_caps, plain_eval_transform(cfg))
    workers = int(d.get("num_workers", 2))
    train_loader = DataLoader(tr, batch_size=bs, shuffle=True, num_workers=workers, drop_last=len(tr) >= bs,
                              collate_fn=make_caption_collate(vocab.pad_idx), pin_memory=torch.cuda.is_available(),
                              persistent_workers=workers > 0)
    return train_loader, _loader(va, ebs, False, cfg), _loader(te, ebs, False, cfg)


# ---------------------------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------------------------
def build_caption_model(cfg, encoder, vocab: Vocabulary) -> CaptionModel:
    ccfg = cfg["caption"]
    decoder, d_model = build_caption_decoder(ccfg, len(vocab), vocab.pad_idx)
    return CaptionModel(encoder, decoder, d_model, cfg["data"]["mean"], cfg["data"]["std"],
                        float(ccfg.get("proj_dropout", 0.1)))


def load_captioner_from_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ckpt.get("task") != "caption":
        raise ValueError(f"{path} is not a captioning checkpoint (task={ckpt.get('task')})")
    vocab = Vocabulary(ckpt["vocab"])
    model = build_caption_model(ckpt["config"], rebuild_encoder(ckpt["encoder_info"]["model_cfg"]), vocab)
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval(), vocab, ckpt


# ---------------------------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------------------------
@torch.no_grad()
def generate_for_loader(model, loader, vocab: Vocabulary, device, ccfg, beam_size: int | None = None,
                        amp: bool = False) -> tuple[list[str], list[list[str]], list[int]]:
    """Generated captions, their references and the source indices, in loader order."""
    beam = int(beam_size if beam_size is not None else ccfg.get("beam_size", 1))
    use_amp = amp and device.type == "cuda"
    hyps, refs, idxs = [], [], []
    ds = loader.dataset
    pos = 0
    for images, idx in loader:
        images = images.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            seqs = generate(model, images, vocab.bos_idx, vocab.eos_idx, int(ccfg.get("max_len", 30)), beam,
                            float(ccfg.get("length_penalty", 0.7)), (vocab.pad_idx,))
        hyps += [vocab.decode(s) for s in seqs]
        refs += ds.references(range(pos, pos + len(seqs)))
        idxs += [int(i) for i in idx]
        pos += len(seqs)
    return hyps, refs, idxs


@torch.no_grad()
def caption_val_loss(model, loader, vocab, device, max_len: int, amp: bool = False) -> float:
    """Teacher-forced cross-entropy against the FIRST reference of each image (cheap, comparable)."""
    model.eval()
    ds = loader.dataset
    total, n, pos = 0.0, 0, 0
    for images, _ in loader:
        refs = ds.references(range(pos, pos + images.size(0)))
        pos += images.size(0)
        tokens = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(vocab.encode(r[0], max_len)) for r in refs], batch_first=True,
            padding_value=vocab.pad_idx).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            logits = model(images.to(device), tokens[:, :-1])
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tokens[:, 1:].reshape(-1),
                               ignore_index=vocab.pad_idx, reduction="sum")
        total += float(loss)
        n += int((tokens[:, 1:] != vocab.pad_idx).sum())
    return total / max(1, n)


class CaptionTrainer(EpochTrainer):
    def __init__(self, model, cfg, device, vocab: Vocabulary, run_dir=None, tracker=None, encoder_info=None):
        super().__init__(model, cfg, device, run_dir, tracker)
        self.vocab = vocab
        self.ccfg = cfg["caption"]
        self.encoder_info = encoder_info or {}
        self.monitor = str(self.tcfg.get("monitor", "bleu4"))
        self.mode = "min" if self.monitor == "loss" else "max"
        self.label_smoothing = float(self.tcfg.get("label_smoothing", 0.0))

    def _apply_freeze_schedule(self, epoch: int) -> None:
        self.model.set_encoder_trainable(False)          # the encoder stays frozen for the whole run

    def training_loss(self, batch):
        images, tokens = (t.to(self.device, non_blocking=True) for t in batch)
        logits = self.model(images, tokens[:, :-1])       # teacher forcing: input w_0..w_{T-1}
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tokens[:, 1:].reshape(-1),
                               ignore_index=self.vocab.pad_idx, label_smoothing=self.label_smoothing)
        return loss, images.size(0)

    def validate(self, loader) -> dict[str, float]:
        loss = caption_val_loss(self.model, loader, self.vocab, self.device, int(self.ccfg.get("max_len", 30)), self.use_amp)
        hyps, refs, _ = generate_for_loader(self.model, loader, self.vocab, self.device, self.ccfg,
                                            beam_size=1, amp=self.use_amp)   # greedy during training: fast
        m = caption_metrics(hyps, refs)
        return {"loss": loss, **{k: m[k] for k in ("bleu1", "bleu4", "rouge_l", "cider", "distinct_captions",
                                                  "unique_ratio")}}

    def checkpoint_extras(self) -> dict:
        return {"task": "caption", "vocab": self.vocab.to_list(), "encoder_info": self.encoder_info}


# ---------------------------------------------------------------------------------------------
def _example_figure(loader, hyps, refs, positions, path, title):
    ds = loader.dataset
    images = np.stack([ds[int(p)][0].permute(1, 2, 0).numpy() for p in positions])
    return TP.plot_caption_examples(images, [hyps[p] for p in positions], [refs[p] for p in positions], path, title)


def evaluate_captioner(model, loader, vocab, device, ccfg, out_dir: Path | None, prefix: str,
                       amp: bool = False, beam_size: int | None = None, n_examples: int = 8) -> dict:
    hyps, refs, idxs = generate_for_loader(model, loader, vocab, device, ccfg, beam_size, amp)
    m = caption_metrics(hyps, refs)
    m["beam_size"] = int(beam_size if beam_size is not None else ccfg.get("beam_size", 1))
    if out_dir is not None:
        src = loader.dataset.source
        pd.DataFrame({"index": idxs, "file_name": [src.get_file_name(i) for i in idxs], "generated": hyps,
                      "reference_1": [r[0] for r in refs], "n_references": [len(r) for r in refs]}
                     ).to_csv(out_dir / f"{prefix}_captions.csv", index=False)
        k = min(n_examples, len(hyps))
        if k:
            rng = np.random.RandomState(0)
            _example_figure(loader, hyps, refs, sorted(rng.choice(len(hyps), k, replace=False)),
                            out_dir / f"{prefix}_examples.png", f"{prefix}: generated (GEN) vs reference captions")
            scores = np.array([rouge_l(h, r) for h, r in zip(hyps, refs)])
            order = np.argsort(scores)
            half = max(1, k // 2)
            _example_figure(loader, hyps, refs, list(order[:half]), out_dir / f"{prefix}_worst_examples.png",
                            f"{prefix}: lowest ROUGE-L")
            _example_figure(loader, hyps, refs, list(order[::-1][:half]), out_dir / f"{prefix}_best_examples.png",
                            f"{prefix}: highest ROUGE-L")
    return m


def run_captioning(cfg, sources=None, tracker: Tracker | None = None, evaluate_test: bool = True) -> dict:
    seed = int(cfg.get("seed", 0))
    set_seed(seed, bool(cfg["train"].get("deterministic", False)))
    device = get_device(cfg.get("device", "auto"))
    run_name = str(cfg.get("run_name") or "caption")
    run_dir = ensure_dir(Path(cfg["paths"]["outputs"]) / "runs" / run_name)
    save_config(cfg, run_dir / "config.yaml")
    ccfg = cfg["caption"]

    splits = build_task_splits(cfg, sources)
    train_caps, test_caps, cleaner = prepare_captions(cfg, splits)
    vocab = Vocabulary.build((c for i in splits.train_idx for c in train_caps[i]),
                             int(ccfg.get("min_freq", 3)), ccfg.get("max_vocab"))
    train_loader, val_loader, test_loader = caption_loaders(cfg, splits, train_caps, test_caps, vocab)
    encoder, enc_info = build_task_encoder(cfg)
    model = build_caption_model(cfg, encoder, vocab)
    unk = sum(w not in vocab.stoi for i in splits.train_idx for c in train_caps[i] for w in c.split())
    total = sum(len(c.split()) for i in splits.train_idx for c in train_caps[i])
    log.info("caption run '%s' on %s | encoder %s (%s, frozen) | decoder %s | vocab %d words (%.2f%% of train "
             "tokens become <unk>) | %.2fM trainable params | train/val/test images = %d/%d/%d",
             run_name, device, enc_info["encoder_name"], enc_info["encoder_source"], ccfg.get("decoder"), len(vocab),
             100 * unk / max(1, total), model.num_parameters(True) / 1e6,
             len(train_loader.dataset), len(val_loader.dataset), len(test_loader.dataset))

    tracker = tracker or build_tracker(cfg)
    tags = {"task": "caption", "encoder": enc_info["encoder_name"], "encoder_source": enc_info["encoder_source"],
            "decoder": ccfg.get("decoder")}
    with tracker.run(run_name, params=cfg, tags=tags):
        trainer = CaptionTrainer(model, cfg, device, vocab, run_dir, tracker, enc_info)
        result = trainer.fit(train_loader, val_loader)
        if result.best_ckpt and result.best_ckpt.exists():
            model, vocab, _ = load_captioner_from_checkpoint(result.best_ckpt, device)

        n_ex = int(ccfg.get("num_examples", 8))
        val_m = evaluate_captioner(model, val_loader, vocab, device, ccfg, run_dir, "val", trainer.use_amp, n_examples=n_ex)
        metrics = {"run_name": run_name, "task": "caption", "decoder": ccfg.get("decoder"),
                   **{k: v for k, v in enc_info.items() if k != "model_cfg"},
                   "vocab_size": len(vocab), "unk_rate_train": unk / max(1, total),
                   "num_params": model.num_parameters(), "trainable_params": model.num_parameters(True),
                   "best_epoch": result.best_epoch, "epochs_run": result.epochs_run,
                   "train_time_s": result.train_time_s, "monitor": trainer.monitor, "val": val_m,
                   "checkpoint": str(result.best_ckpt), "caption_cleaning_stats": dict(cleaner.stats),
                   "seed": seed, "device": str(device), "torch": torch.__version__, "python": platform.python_version()}
        final = {f"final_val_{k}": v for k, v in val_m.items() if isinstance(v, float)}
        if evaluate_test:
            test_m = evaluate_captioner(model, test_loader, vocab, device, ccfg, run_dir, "test", trainer.use_amp,
                                        n_examples=n_ex)
            metrics["test"] = test_m
            final.update({f"final_test_{k}": v for k, v in test_m.items() if isinstance(v, float)})
        save_json(metrics, run_dir / "metrics.json")
        TP.plot_task_curves(result.history, run_dir / "curves.png", CURVE_METRICS, run_name)
        tracker.log_metrics(final)
        tracker.set_tags({"checkpoint": str(result.best_ckpt)})
        for name in ("metrics.json", "history.csv", "curves.png", "config.yaml", "val_examples.png",
                     "test_examples.png", "test_captions.csv", "test_best_examples.png", "test_worst_examples.png"):
            tracker.log_artifact(run_dir / name)
        if cfg.get("tracking", {}).get("log_checkpoints") and result.best_ckpt:
            tracker.log_artifact(result.best_ckpt)
    metrics["run_dir"] = str(run_dir)
    return metrics


@torch.no_grad()
def caption_image(model, vocab: Vocabulary, image, cfg, device, beam_size: int | None = None) -> str:
    x = plain_eval_transform(cfg)(image.convert("RGB")).unsqueeze(0).to(device)
    ccfg = cfg["caption"]
    beam = int(beam_size if beam_size is not None else ccfg.get("beam_size", 3))
    seq = generate(model, x, vocab.bos_idx, vocab.eos_idx, int(ccfg.get("max_len", 30)), beam,
                   float(ccfg.get("length_penalty", 0.7)), (vocab.pad_idx,))[0]
    return vocab.decode(seq)
