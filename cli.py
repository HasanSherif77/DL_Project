"""Command line interface for every task.

    python -m src.cli eda       --config configs/base.yaml
    python -m src.cli train     --task classification --config configs/cls_scratch.yaml
    python -m src.cli tune      --config configs/tune.yaml --method both
    python -m src.cli evaluate  --task classification --checkpoint outputs/runs/<run>/best.pt --split test
    python -m src.cli gradcam   --checkpoint outputs/runs/<run>/best.pt
    python -m src.cli predict   --task classification --image bird.jpg --checkpoint outputs/runs/<run>/best.pt
    python -m src.cli compare
    python -m src.cli benchmark --backbone resnet50

Any config value can be overridden:  --override train.lr=0.0003 data.batch_size=32
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

TASKS = ("classification", "colorization", "caption")
DEFAULT_CONFIG = "configs/base.yaml"


# -------------------------------------------------------------------------------------
def _setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")


def _load(args, default: str = DEFAULT_CONFIG):
    from .utils.config import load_config

    return load_config(getattr(args, "config", None) or default, getattr(args, "override", None))


def _require_task(task: str) -> int | None:
    if task != "classification":
        print(f"Task '{task}' is part of Milestone 2 and is not implemented yet. "
              "Milestone 1 covers: classification (and the EDA).", file=sys.stderr)
        return 2
    return None


def _print_metrics(title: str, m: dict) -> None:
    keys = ("accuracy", "top5_accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted")
    print(f"\n{title}")
    for k in keys:
        if k in m:
            print(f"  {k:16s} {m[k]:.4f}")


# -------------------------------------------------------------------------------------
# commands
# -------------------------------------------------------------------------------------
def cmd_eda(args) -> int:
    from .data.eda import run_eda

    cfg = _load(args)
    summary = run_eda(cfg)
    out = Path(cfg["paths"]["outputs"]) / "eda"
    print(f"\nEDA done. Figures + EDA_SUMMARY.md + eda_summary.json are in: {out}")
    print(f"Cleaned captions for Milestone 2: {Path(cfg['paths']['outputs']) / 'data' / 'captions_clean.json'}")
    return 0 if summary else 1


def cmd_train(args) -> int:
    if (code := _require_task(args.task)) is not None:
        return code
    from .training.pipeline import run_training

    cfg = _load(args)
    if args.run_name:
        cfg["run_name"] = args.run_name
    metrics = run_training(cfg)
    _print_metrics("Validation (best epoch)", metrics["val"])
    if "test" in metrics:
        _print_metrics("Test", metrics["test"])
    print(f"\nRun folder: {metrics['run_dir']}\nCheckpoint: {metrics['checkpoint']}")
    return 0


def cmd_tune(args) -> int:
    from .training.tuning import compare_searches, run_search

    cfg = _load(args, "configs/tune.yaml")
    methods = ["grid", "random"] if args.method == "both" else [args.method]
    for method in methods:
        df = run_search(cfg, method, max_trials=args.max_trials)
        best = df.loc[df["score"].idxmax()] if df["score"].notna().any() else None
        if best is not None:
            print(f"[{method}] best validation accuracy {best['score']:.4f} (trial {int(best['trial'])})")
    if len(methods) == 2:
        for name, s in compare_searches(cfg).items():
            print(f"{name:7s} best={s['best_score']:.4f} trials_to_best={s['trials_to_best']} "
                  f"time={s['total_time_min']:.1f} min")
    print(f"\nResults in {Path(cfg['paths']['outputs']) / 'tuning'} (best_config.yaml can be passed to `train`).")
    return 0


def cmd_compare_tuning(args) -> int:
    from .training.tuning import compare_searches

    cfg = _load(args, "configs/tune.yaml")
    for name, s in compare_searches(cfg).items():
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items() if k != "best_params"})
    return 0


def cmd_compare(args) -> int:
    from .training.pipeline import compare_runs

    cfg = _load(args)
    df = compare_runs(cfg)
    cols = [c for c in ("run_name", "model", "pretrained", "params_M", "val_acc", "test_acc", "test_f1_macro") if c in df]
    print(df[cols].round(4).to_string(index=False))
    print(f"\nSelected (highest validation accuracy): {df.iloc[0]['run_name']}")
    return 0


def _checkpoint_cfg(args, ckpt):
    """Config stored in the checkpoint, optionally overridden from the command line."""
    from .utils.config import AttrDict, _wrap, apply_overrides

    cfg = _wrap(ckpt["config"])
    if getattr(args, "config", None):
        from .utils.config import load_config
        cfg = load_config(args.config)
    apply_overrides(cfg, getattr(args, "override", None))
    return cfg


def cmd_evaluate(args) -> int:
    if (code := _require_task(args.task)) is not None:
        return code
    from .data.datamodule import build_dataloaders
    from .models.registry import load_classifier_from_checkpoint
    from .training.pipeline import evaluate_split
    from .utils.io import ensure_dir, save_json
    from .utils.seed import get_device

    device = get_device("auto")
    model, ckpt = load_classifier_from_checkpoint(args.checkpoint, device)
    cfg = _checkpoint_cfg(args, ckpt)
    bundle = build_dataloaders(cfg, include_test=(args.split == "test"))
    loader = bundle.test_loader if args.split == "test" else bundle.val_loader
    out_dir = ensure_dir(Path(args.checkpoint).parent / f"eval_{args.split}")
    m = evaluate_split(model, loader, device, bundle.class_names, out_dir, args.split)
    save_json(m, out_dir / "metrics.json")
    _print_metrics(f"{args.split} metrics", m)
    print(f"\nMost confused pairs: {m.get('most_confused_pairs', [])[:5]}\nSaved in {out_dir}")
    return 0


def cmd_gradcam(args) -> int:
    from .data.datamodule import build_dataloaders
    from .evaluation.predict import collect_predictions
    from .models.registry import load_classifier_from_checkpoint
    from .utils.seed import get_device
    from .visualization.gradcam import gradcam_figure, select_examples
    import torch

    device = get_device("auto")
    model, ckpt = load_classifier_from_checkpoint(args.checkpoint, device)
    cfg = _checkpoint_cfg(args, ckpt)
    bundle = build_dataloaders(cfg, include_test=(args.split == "test"))
    loader = bundle.test_loader if args.split == "test" else bundle.val_loader
    preds = collect_predictions(model, loader, device)
    conf = torch.softmax(preds["logits"], 1).max(1).values
    ok, bad = select_examples(preds["targets"].numpy(), preds["preds"].numpy(), conf.numpy(),
                              args.num_correct, args.num_wrong, seed=int(cfg.get("seed", 0)))
    out_dir = Path(args.output or Path(args.checkpoint).parent / "gradcam")
    name = Path(args.checkpoint).parent.name
    f1 = gradcam_figure(model, loader.dataset, ok, bundle.class_names, cfg, out_dir / "correct.png", device,
                        f"Grad-CAM - CORRECT predictions ({name})")
    f2 = gradcam_figure(model, loader.dataset, bad, bundle.class_names, cfg, out_dir / "wrong.png", device,
                        f"Grad-CAM - most confident WRONG predictions ({name})")
    print(f"Accuracy on {args.split}: {float((preds['preds'] == preds['targets']).float().mean()):.4f}")
    print("Saved:", *(p for p in (f1, f2) if p), sep="\n  ")
    return 0


def cmd_predict(args) -> int:
    if (code := _require_task(args.task)) is not None:
        return code
    import matplotlib.pyplot as plt
    import torch
    from PIL import Image

    from .data.transforms import build_eval_transform, denormalize
    from .models.registry import load_classifier_from_checkpoint
    from .utils.seed import get_device
    from .visualization.gradcam import GradCAM, overlay_cam

    device = get_device("auto")
    model, ckpt = load_classifier_from_checkpoint(args.checkpoint, device)
    cfg = _checkpoint_cfg(args, ckpt)
    names = ckpt["class_names"]
    img = Image.open(args.image).convert("RGB")
    x = build_eval_transform(cfg)(img).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].cpu()
    top = probs.topk(min(args.topk, len(names)))
    print(f"\nPredictions for {args.image}")
    for p, i in zip(top.values, top.indices):
        print(f"  {float(p):6.2%}  {names[int(i)]}")
    if args.gradcam:
        with GradCAM(model) as cam_fn:
            cam, _, _ = cam_fn(x)
        shown = denormalize(x[0].cpu(), cfg["data"]["mean"], cfg["data"]["std"])
        fig, ax = plt.subplots(1, 2, figsize=(8, 4))
        ax[0].imshow(shown)
        ax[1].imshow(overlay_cam(shown, cam[0]))
        ax[0].set_title("input")
        ax[1].set_title(f"Grad-CAM: {names[int(top.indices[0])]}", fontsize=9)
        for a in ax:
            a.axis("off")
        out = Path(args.output or "gradcam_prediction.png")
        fig.savefig(out, dpi=130, bbox_inches="tight")
        print(f"Grad-CAM saved to {out}")
    return 0


def cmd_benchmark(args) -> int:
    from .evaluation.benchmark import run_benchmark

    cfg = _load(args)
    df = run_benchmark(cfg, args.benchmarks, args.backbone, skip_probe=args.skip_probe)
    print(df[["name", "accuracy", "kind"]].round(2).to_string(index=False))
    print(f"\nSaved in {Path(cfg['paths']['outputs']) / 'benchmark'}")
    return 0


# -------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src.cli", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p, config=True):
        if config:
            p.add_argument("--config", default=None, help=f"YAML config (default {DEFAULT_CONFIG})")
        p.add_argument("--override", nargs="*", default=[], metavar="KEY=VALUE",
                       help="override config values, e.g. train.lr=0.0003")

    p = sub.add_parser("eda", help="Task 1.1: data understanding, cleaning, splits")
    common(p)
    p.set_defaults(func=cmd_eda)

    p = sub.add_parser("train", help="train a model")
    p.add_argument("--task", choices=TASKS, default="classification")
    p.add_argument("--run-name", default=None)
    common(p)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("tune", help="hyperparameter search (grid / random / both)")
    p.add_argument("--method", choices=("grid", "random", "both"), default="both")
    p.add_argument("--max-trials", type=int, default=None, help="cap the number of trials per method")
    common(p)
    p.set_defaults(func=cmd_tune)

    p = sub.add_parser("tune-compare", help="re-create the grid-vs-random comparison from saved results")
    common(p)
    p.set_defaults(func=cmd_compare_tuning)

    p = sub.add_parser("compare", help="compare all finished runs and select the best on validation accuracy")
    common(p)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("evaluate", help="evaluate a checkpoint on val or test")
    p.add_argument("--task", choices=TASKS, default="classification")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", choices=("val", "test"), default="test")
    common(p)
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("gradcam", help="Grad-CAM figures for correct and wrong predictions")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", choices=("val", "test"), default="test")
    p.add_argument("--num-correct", type=int, default=8)
    p.add_argument("--num-wrong", type=int, default=8)
    p.add_argument("--output", default=None, help="output folder (default: <run folder>/gradcam)")
    common(p)
    p.set_defaults(func=cmd_gradcam)

    p = sub.add_parser("predict", help="classify one image (optionally with a Grad-CAM overlay)")
    p.add_argument("--task", choices=TASKS, default="classification")
    p.add_argument("--image", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--topk", type=int, default=5)
    p.add_argument("--gradcam", action="store_true")
    p.add_argument("--output", default=None)
    common(p)
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("benchmark", help="compare against an open-source baseline and published results")
    p.add_argument("--backbone", default="resnet50", choices=("resnet18", "resnet50", "efficientnet_b0", "convnext_tiny"))
    p.add_argument("--benchmarks", default="configs/benchmarks.yaml")
    p.add_argument("--skip-probe", action="store_true", help="do not run the linear-probe baseline")
    common(p)
    p.set_defaults(func=cmd_benchmark)
    return parser


def main(argv: list[str] | None = None) -> int:
    _setup_logging()
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
