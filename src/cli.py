"""Command line interface for every task.

    python -m src.cli eda       --config configs/base.yaml
    python -m src.cli train     --task classification --config configs/cls_scratch.yaml
    python -m src.cli train     --task colorization   --config configs/color_unet.yaml
    python -m src.cli train     --task caption        --config configs/cap_transformer.yaml
    python -m src.cli predict   --task colorization --image bird.jpg --checkpoint outputs/runs/color_unet_resnet18/best.pt
    python -m src.cli predict   --task caption      --image bird.jpg --checkpoint outputs/runs/cap_transformer_resnet18/best.pt
    python -m src.cli predict   --task caption      --image bird.jpg --checkpoint outputs/runs/cap_lstm_resnet18_cider/best.pt --attention
    python -m src.cli evaluate  --task caption      --checkpoint outputs/runs/<run>/best.pt --split test
    python -m src.cli compare   --task colorization
    python -m src.cli benchmark --task caption      --checkpoint outputs/runs/<run>/best.pt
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
import os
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


def _require_task(task: str, supported=TASKS) -> int | None:
    if task not in supported:
        print(f"This command does not support --task {task}. Supported: {', '.join(supported)}.", file=sys.stderr)
        return 2
    return None


def _print_task_metrics(title: str, m: dict) -> None:
    print(f"\n{title}")
    for k, v in m.items():
        if isinstance(v, float):
            print(f"  {k:20s} {v:.4f}")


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
    cfg = _load(args)
    if args.run_name:
        cfg["run_name"] = args.run_name
    if args.task in ("colorization", "caption"):
        if args.task == "colorization":
            from .training.colorization import run_colorization as run
        else:
            from .training.captioning import run_captioning as run
        metrics = run(cfg)
        _print_task_metrics("Validation (best checkpoint)", metrics["val"])
        if "test" in metrics:
            _print_task_metrics("Test", metrics["test"])
            if "baseline_gray" in metrics["test"]:
                _print_task_metrics("Test - grayscale baseline (a=b=0)", metrics["test"]["baseline_gray"])
        print(f"\nRun folder: {metrics['run_dir']}\nCheckpoint: {metrics['checkpoint']}")
        return 0
    from .training.pipeline import run_training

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
    cfg = _load(args)
    if args.task != "classification":
        from .training.task_runs import compare_task_runs

        df = compare_task_runs(cfg, args.task)
        print(df.round(4).to_string(index=False))
        print(f"\nSelected (best on validation): {df.iloc[0]['run_name']}")
        return 0
    from .training.pipeline import compare_runs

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


def _evaluate_task(args) -> int:
    from .data.task_datasets import build_task_splits
    from .utils.config import _wrap, apply_overrides
    from .utils.io import ensure_dir, save_json
    from .utils.seed import get_device

    device = get_device("auto")
    out_dir = ensure_dir(Path(args.checkpoint).parent / f"eval_{args.split}")
    if args.task == "colorization":
        from .data.task_datasets import colorization_loaders
        from .training.colorization import _public, _save_examples, evaluate_colorizer, load_colorizer_from_checkpoint

        model, ckpt = load_colorizer_from_checkpoint(args.checkpoint, device)
        cfg = apply_overrides(_wrap(ckpt["config"]), args.override)
        _, val_loader, test_loader = colorization_loaders(cfg, build_task_splits(cfg))
        loader = test_loader if args.split == "test" else val_loader
        m = evaluate_colorizer(model, loader, device, cfg.get("colorization", {}) or {}, keep=6)
        _save_examples(m["_examples"], out_dir / "examples.png", f"{args.split} examples")
        m = _public(m)
        save_json(m, out_dir / "metrics.json")
        _print_task_metrics(f"{args.split} metrics", m)
        _print_task_metrics("grayscale baseline (a=b=0)", m["baseline_gray"])
    else:
        from .training.captioning import caption_loaders, evaluate_captioner, load_captioner_from_checkpoint, prepare_captions

        model, vocab, ckpt = load_captioner_from_checkpoint(args.checkpoint, device)
        cfg = apply_overrides(_wrap(ckpt["config"]), args.override)
        splits = build_task_splits(cfg)
        tr_caps, te_caps, _ = prepare_captions(cfg, splits)
        _, val_loader, test_loader = caption_loaders(cfg, splits, tr_caps, te_caps, vocab)
        loader = test_loader if args.split == "test" else val_loader
        m = evaluate_captioner(model, loader, vocab, device, cfg["caption"], out_dir, args.split, beam_size=args.beam)
        save_json(m, out_dir / "metrics.json")
        _print_task_metrics(f"{args.split} metrics (beam {m['beam_size']})", m)
    print(f"\nSaved in {out_dir}")
    return 0


def cmd_evaluate(args) -> int:
    if (code := _require_task(args.task)) is not None:
        return code
    if args.task != "classification":
        return _evaluate_task(args)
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


def _predict_task(args) -> int:
    import matplotlib.pyplot as plt
    from PIL import Image

    from .utils.seed import get_device

    device = get_device("auto")
    img = Image.open(args.image)
    if args.task == "colorization":
        from .training.colorization import colorize_image, load_colorizer_from_checkpoint

        model, ckpt = load_colorizer_from_checkpoint(args.checkpoint, device)
        gray, color = colorize_image(model, img, ckpt["config"], device)
        out = Path(args.output or "colorized.png")
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((color * 255).round().astype("uint8")).save(out)
        fig, ax = plt.subplots(1, 3, figsize=(12, 4))
        for a, im, t in zip(ax, (gray, color, img.convert("RGB")), ("grayscale input", "colourised", "original")):
            a.imshow(im)
            a.set_title(t)
            a.axis("off")
        side = out.with_name(out.stem + "_comparison.png")
        fig.savefig(side, dpi=130, bbox_inches="tight")
        print(f"Colourised image saved to {out}\nSide-by-side comparison saved to {side}")
        return 0
    from .training.captioning import caption_image, load_captioner_from_checkpoint

    model, vocab, ckpt = load_captioner_from_checkpoint(args.checkpoint, device)
    caption = caption_image(model, vocab, img, ckpt["config"], device, args.beam)
    print(f"\nCaption for {args.image}:\n  {caption}")
    if args.output:
        fig, ax = plt.subplots(figsize=(5, 5.4))
        ax.imshow(img.convert("RGB"))
        ax.set_title(caption, fontsize=9, wrap=True)
        ax.axis("off")
        fig.savefig(args.output, dpi=130, bbox_inches="tight")
        print(f"Saved to {args.output}")
    if args.attention:
        from .visualization.attention import caption_with_attention, plot_attention

        try:
            words, attention, shown = caption_with_attention(model, vocab, img, ckpt["config"], device, args.beam)
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 2
        out = Path(args.output or "caption.png")
        print(f"Attention maps saved to {plot_attention(words, attention, shown, out.with_name(out.stem + '_attention.png'))}")
    return 0


def cmd_predict(args) -> int:
    if (code := _require_task(args.task)) is not None:
        return code
    if args.task != "classification":
        return _predict_task(args)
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
    if args.task != "classification":
        if not args.checkpoint:
            print("--checkpoint is required for --task colorization / caption", file=sys.stderr)
            return 2
        from .evaluation import task_benchmark as TB

        bench = args.benchmarks if args.benchmarks != "configs/benchmarks.yaml" else "configs/benchmarks_m2.yaml"
        if args.task == "colorization":
            df = TB.benchmark_colorization(args.checkpoint, bench, args.override)
        else:
            df = TB.benchmark_captioning(args.checkpoint, bench, args.override, run_blip=not args.no_blip)
        print(df.drop(columns=[c for c in ("notes", "source") if c in df]).round(4).to_string(index=False))
        return 0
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

    p = sub.add_parser("compare", help="compare all finished runs of a task and select the best on validation")
    p.add_argument("--task", choices=TASKS, default="classification")
    common(p)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("evaluate", help="evaluate a checkpoint on val or test")
    p.add_argument("--task", choices=TASKS, default="classification")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", choices=("val", "test"), default="test")
    p.add_argument("--beam", type=int, default=None, help="caption: beam size (default from the config)")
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

    p = sub.add_parser("predict", help="one image: classify (+Grad-CAM), colourise, or caption")
    p.add_argument("--task", choices=TASKS, default="classification")
    p.add_argument("--image", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--topk", type=int, default=5)
    p.add_argument("--gradcam", action="store_true", help="classification: also save a Grad-CAM overlay")
    p.add_argument("--attention", action="store_true",
                   help="caption: also save where the LSTM decoder looked for each word")
    p.add_argument("--beam", type=int, default=None, help="caption: beam size (default from the config)")
    p.add_argument("--output", default=None, help="output image path")
    common(p)
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("benchmark", help="compare against baselines, open-source models and published results")
    p.add_argument("--task", choices=TASKS, default="classification")
    p.add_argument("--checkpoint", default=None, help="colorization / caption: the model to benchmark")
    p.add_argument("--no-blip", action="store_true", help="caption: skip the BLIP open-source model")
    p.add_argument("--backbone", default="resnet50", choices=("resnet18", "resnet50", "efficientnet_b0", "convnext_tiny"))
    p.add_argument("--benchmarks", default="configs/benchmarks.yaml")
    p.add_argument("--skip-probe", action="store_true", help="do not run the linear-probe baseline")
    common(p)
    p.set_defaults(func=cmd_benchmark)
    return parser


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("MPLBACKEND", "Agg")   # figures are only saved to files: no window system needed
    _setup_logging()
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
