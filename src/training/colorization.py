"""Task 2.1 - train / evaluate / predict for colourisation."""
from __future__ import annotations

import logging
import platform
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ..data.color import AB_SCALE, merge_lab, split_lab, to_grayscale_rgb
from ..data.task_datasets import build_task_splits, colorization_loaders
from ..evaluation.colorization_metrics import MetricAccumulator, batch_colorization_metrics
from ..models.colorization import ColorizationModel
from ..models.registry import build_task_encoder, rebuild_encoder
from ..utils.config import save_config
from ..utils.io import ensure_dir, save_json
from ..utils.seed import get_device, set_seed
from ..utils.tracking import Tracker, build_tracker
from ..visualization import task_plots as TP
from .epoch_trainer import EpochTrainer

log = logging.getLogger(__name__)
CURVE_METRICS = ("psnr", "mae", "colorfulness_ratio")


def build_colorizer(cfg, encoder) -> ColorizationModel:
    ccfg = cfg.get("colorization", {}) or {}
    return ColorizationModel(encoder, tuple(ccfg.get("decoder_channels", (256, 128, 64, 32))),
                             cfg["data"]["mean"], cfg["data"]["std"])


def colorization_loss(pred_ab: torch.Tensor, true_ab: torch.Tensor, ccfg) -> torch.Tensor:
    """Smooth-L1 on the ab channels. Images that are (almost) gray in the dataset carry no colour
    information, so they are given weight 0 (EDA found grayscale files in CUB)."""
    per_pixel = F.smooth_l1_loss(pred_ab.float(), true_ab.float(), reduction="none",
                                 beta=float(ccfg.get("huber_beta", 0.05)))
    per_image = per_pixel.flatten(1).mean(1)
    chroma = (true_ab.float() * AB_SCALE).pow(2).sum(1).sqrt().flatten(1).mean(1)
    weight = (chroma > float(ccfg.get("min_chroma", 2.0))).float()
    if weight.sum() == 0:
        return per_image.mean()
    return (per_image * weight).sum() / weight.sum()


@torch.no_grad()
def evaluate_colorizer(model, loader, device, ccfg, amp: bool = False, keep: int = 0) -> dict:
    """Metrics of the model AND of the grayscale baseline (ab = 0) on the same images.

    ``keep`` > 0 also returns that many example images (first ones) plus best/worst PSNR indices.
    """
    model.eval()
    acc, base, loss_sum, n = MetricAccumulator(), MetricAccumulator(), 0.0, 0
    examples = {"gray": [], "pred": [], "true": []}
    use_amp = amp and device.type == "cuda"
    for rgb, _ in loader:
        rgb = rgb.to(device, non_blocking=True)
        L, ab = split_lab(rgb)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            pred = model(L)
        pred = pred.float()
        loss_sum += float(colorization_loss(pred, ab, ccfg)) * rgb.size(0)
        n += rgb.size(0)
        pred_rgb = merge_lab(L, pred)
        acc.update(batch_colorization_metrics(pred_rgb, rgb, pred, ab))
        zero = torch.zeros_like(ab)
        base.update(batch_colorization_metrics(to_grayscale_rgb(L), rgb, zero, ab))
        if len(examples["gray"]) < keep:
            take = keep - len(examples["gray"])
            examples["gray"] += list(to_grayscale_rgb(L[:take]).permute(0, 2, 3, 1).cpu().numpy())
            examples["pred"] += list(pred_rgb[:take].permute(0, 2, 3, 1).cpu().numpy())
            examples["true"] += list(rgb[:take].permute(0, 2, 3, 1).cpu().numpy())
    out = acc.summary()
    out["loss"] = loss_sum / max(1, n)
    out["baseline_gray"] = base.summary()
    out["_per_image_psnr"] = acc.per_image()["psnr"].numpy()
    out["_examples"] = {k: np.stack(v) for k, v in examples.items() if v}
    return out


class ColorizationTrainer(EpochTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ccfg = self.cfg.get("colorization", {}) or {}
        self.monitor = str(self.tcfg.get("monitor", "psnr"))
        self.mode = str(self.tcfg.get("monitor_mode", "min" if self.monitor in ("loss", "mae", "mae_ab") else "max"))

    def training_loss(self, batch):
        rgb = batch[0].to(self.device, non_blocking=True)
        L, ab = split_lab(rgb)
        return colorization_loss(self.model(L), ab, self.ccfg), rgb.size(0)

    def validate(self, loader) -> dict[str, float]:
        m = evaluate_colorizer(self.model, loader, self.device, self.ccfg, self.use_amp)
        return {k: v for k, v in m.items() if not k.startswith("_") and isinstance(v, float)}

    def checkpoint_extras(self) -> dict:
        return {"task": "colorization", "encoder_info": getattr(self, "encoder_info", {})}


# ---------------------------------------------------------------------------------------------
def load_colorizer_from_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ckpt.get("task") != "colorization":
        raise ValueError(f"{path} is not a colourisation checkpoint (task={ckpt.get('task')})")
    encoder = rebuild_encoder(ckpt["encoder_info"]["model_cfg"])
    model = build_colorizer(ckpt["config"], encoder)
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval(), ckpt


def _save_examples(ex: dict, path, title: str, psnr=None) -> str | None:
    if not ex:
        return None
    caps = [f"PSNR {p:.2f} dB" for p in psnr] if psnr is not None else None
    return TP.plot_colorization_grid(ex["gray"], ex["pred"], ex["true"], path, caps, title)


def _best_worst_figures(model, loader, device, per_image_psnr, run_dir, prefix: str, k: int = 4) -> list[str]:
    """Figures of the k best and k worst colourised test images (by PSNR) for the failure analysis."""
    ds = loader.dataset
    order = np.argsort(per_image_psnr)
    figs = []
    for name, idx in (("worst", order[:k]), ("best", order[::-1][:k])):
        rgb = torch.stack([ds[int(i)][0] for i in idx]).to(device)
        L, _ = split_lab(rgb)
        with torch.no_grad():
            pred = merge_lab(L, model(L).float())
        ex = {"gray": to_grayscale_rgb(L).permute(0, 2, 3, 1).cpu().numpy(),
              "pred": pred.permute(0, 2, 3, 1).cpu().numpy(), "true": rgb.permute(0, 2, 3, 1).cpu().numpy()}
        figs.append(_save_examples(ex, run_dir / f"{prefix}_{name}_examples.png",
                                   f"{prefix}: {name} {k} by PSNR", per_image_psnr[idx]))
    return figs


def _public(m: dict) -> dict:
    return {k: v for k, v in m.items() if not k.startswith("_")}


def run_colorization(cfg, sources=None, tracker: Tracker | None = None, evaluate_test: bool = True) -> dict:
    seed = int(cfg.get("seed", 0))
    set_seed(seed, bool(cfg["train"].get("deterministic", False)))
    device = get_device(cfg.get("device", "auto"))
    run_name = str(cfg.get("run_name") or "colorization")
    run_dir = ensure_dir(Path(cfg["paths"]["outputs"]) / "runs" / run_name)
    save_config(cfg, run_dir / "config.yaml")

    splits = build_task_splits(cfg, sources)
    train_loader, val_loader, test_loader = colorization_loaders(cfg, splits)
    encoder, enc_info = build_task_encoder(cfg)
    model = build_colorizer(cfg, encoder)
    log.info("colourisation run '%s' on %s | encoder %s (%s) | %.2fM params | train/val/test = %d/%d/%d",
             run_name, device, enc_info["encoder_name"], enc_info["encoder_source"], model.num_parameters() / 1e6,
             len(train_loader.dataset), len(val_loader.dataset), len(test_loader.dataset))

    tracker = tracker or build_tracker(cfg)
    tags = {"task": "colorization", "encoder": enc_info["encoder_name"], "encoder_source": enc_info["encoder_source"],
            "freeze_encoder_epochs": cfg["train"].get("freeze_encoder_epochs", 0)}
    ccfg = cfg.get("colorization", {}) or {}
    with tracker.run(run_name, params=cfg, tags=tags):
        trainer = ColorizationTrainer(model, cfg, device, run_dir, tracker)
        trainer.encoder_info = enc_info
        result = trainer.fit(train_loader, val_loader)
        if result.best_ckpt and result.best_ckpt.exists():
            model, _ = load_colorizer_from_checkpoint(result.best_ckpt, device)

        n_ex = int(ccfg.get("num_examples", 6))
        val_m = evaluate_colorizer(model, val_loader, device, ccfg, trainer.use_amp, keep=n_ex)
        _save_examples(val_m["_examples"], run_dir / "val_examples.png", f"{run_name}: validation examples")
        metrics = {"run_name": run_name, "task": "colorization", **{k: v for k, v in enc_info.items() if k != "model_cfg"},
                   "num_params": model.num_parameters(), "best_epoch": result.best_epoch,
                   "epochs_run": result.epochs_run, "train_time_s": result.train_time_s,
                   "monitor": trainer.monitor, "val": _public(val_m), "checkpoint": str(result.best_ckpt),
                   "seed": seed, "device": str(device), "torch": torch.__version__,
                   "python": platform.python_version()}
        final = {f"final_val_{k}": v for k, v in val_m.items() if isinstance(v, float)}
        if evaluate_test:
            test_m = evaluate_colorizer(model, test_loader, device, ccfg, trainer.use_amp, keep=n_ex)
            metrics["test"] = _public(test_m)
            final.update({f"final_test_{k}": v for k, v in test_m.items() if isinstance(v, float)})
            _save_examples(test_m["_examples"], run_dir / "test_examples.png", f"{run_name}: test examples")
            _best_worst_figures(model, test_loader, device, test_m["_per_image_psnr"], run_dir, "test")
        save_json(metrics, run_dir / "metrics.json")
        TP.plot_task_curves(result.history, run_dir / "curves.png", CURVE_METRICS, run_name)
        tracker.log_metrics(final)
        tracker.set_tags({"checkpoint": str(result.best_ckpt)})
        for name in ("metrics.json", "history.csv", "curves.png", "config.yaml", "val_examples.png",
                     "test_examples.png", "test_worst_examples.png", "test_best_examples.png"):
            tracker.log_artifact(run_dir / name)
        if cfg.get("tracking", {}).get("log_checkpoints") and result.best_ckpt:
            tracker.log_artifact(result.best_ckpt)
    metrics["run_dir"] = str(run_dir)
    return metrics


@torch.no_grad()
def colorize_image(model, image: Image.Image, cfg, device) -> tuple[np.ndarray, np.ndarray]:
    """Colourise ONE image of any size. The model runs at ~``data.image_size`` (rounded to a
    multiple of 32), the predicted ab is upsampled to the original size and combined with the
    ORIGINAL full-resolution L, so the output keeps every detail of the input.

    Returns (grayscale input, colourised) as HWC float arrays in [0,1].
    """
    import torchvision.transforms.functional as TF

    rgb = TF.to_tensor(image.convert("RGB")).unsqueeze(0).to(device)
    L_full, _ = split_lab(rgb)
    size = int(cfg["data"].get("image_size", 224))
    h, w = rgb.shape[-2:]
    s = size / min(h, w)
    nh, nw = max(32, int(round(h * s / 32)) * 32), max(32, int(round(w * s / 32)) * 32)
    L_small = F.interpolate(L_full, size=(nh, nw), mode="bilinear", align_corners=False)
    ab = F.interpolate(model(L_small).float(), size=(h, w), mode="bilinear", align_corners=False)
    out = merge_lab(L_full, ab)
    return (to_grayscale_rgb(L_full)[0].permute(1, 2, 0).cpu().numpy(),
            out[0].permute(1, 2, 0).cpu().numpy())
