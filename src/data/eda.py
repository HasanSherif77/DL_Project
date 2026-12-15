"""Task 1.1 - data understanding and EDA.

``run_eda(cfg)`` scans every image (size, mode, corruption, blur, brightness, colourfulness,
near-duplicate hash), analyses and cleans the captions, builds and saves the train/val split,
and writes figures + a JSON/Markdown summary into ``<outputs>/eda``.
"""
from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from ..utils.io import ensure_dir, save_json
from ..visualization import eda_plots as P
from .captions import CaptionCleaner, CaptionCleaningConfig, caption_stats, split_description
from .sources import RecordSource, build_sources
from .splits import class_counts, stratified_split
from .transforms import build_train_transform

log = logging.getLogger(__name__)


# -------------------------------------------------------------------------------------
# image scan
# -------------------------------------------------------------------------------------
def dhash(img, hash_size: int = 8) -> str:
    """64-bit difference hash: identical / near-identical images get the same hex string."""
    small = np.asarray(img.convert("L").resize((hash_size + 1, hash_size)), dtype=np.float32)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"


def laplacian_variance(gray: np.ndarray) -> float:
    lap = -4 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
    return float(lap.var())


def scan_images(source: RecordSource, indices=None, thumb: int = 64, desc: str = "scan") -> pd.DataFrame:
    """One row per image with size/mode/quality statistics. Corrupt files are recorded, not fatal."""
    indices = list(range(len(source))) if indices is None else list(indices)
    labels = source.labels
    rows = []
    for idx in tqdm(indices, desc=desc, leave=False):
        row = {"idx": int(idx), "label": int(labels[idx]), "corrupted": False, "error": ""}
        try:
            img = source.get_image(idx, convert=False)
            width, height, mode = img.width, img.height, img.mode
            img.load()
            rgb = img.convert("RGB")
            small = np.asarray(rgb.resize((thumb, thumb)), dtype=np.float32) / 255.0
            gray = np.asarray(rgb.convert("L").resize((128, 128)), dtype=np.float32)
            row.update(
                width=width, height=height, mode=mode, aspect=width / max(1, height),
                brightness=float(small.mean()),
                blur=laplacian_variance(gray),
                saturation=float((small.max(axis=2) - small.min(axis=2)).mean()),
                dhash=dhash(rgb),
            )
            for c, name in enumerate("rgb"):
                row[f"mean_{name}"] = float(small[..., c].mean())
                row[f"std_{name}"] = float(small[..., c].std())
        except Exception as exc:  # noqa: BLE001 - we want to LIST broken files
            row.update(corrupted=True, error=repr(exc)[:200], width=np.nan, height=np.nan, mode="error",
                       aspect=np.nan, brightness=np.nan, blur=np.nan, saturation=np.nan, dhash="")
        rows.append(row)
    return pd.DataFrame(rows)


def find_duplicate_groups(df: pd.DataFrame) -> list[list[tuple[str, int]]]:
    """Groups of (split, idx) whose dhash is identical (near-)duplicates."""
    ok = df[(~df["corrupted"]) & (df["dhash"] != "")]
    groups = []
    for _, g in ok.groupby("dhash"):
        if len(g) > 1:
            groups.append([(str(r.split), int(r.idx)) for r in g.itertuples()])
    return groups


def dataset_channel_stats(df: pd.DataFrame) -> tuple[list[float], list[float]]:
    ok = df[~df["corrupted"]]
    means = [float(ok[f"mean_{c}"].mean()) for c in "rgb"]
    # pooled std = sqrt(mean within-image variance + variance of the image means)
    stds = [float(np.sqrt((ok[f"std_{c}"] ** 2).mean() + ok[f"mean_{c}"].var())) for c in "rgb"]
    return means, stds


# -------------------------------------------------------------------------------------
# main entry point
# -------------------------------------------------------------------------------------
def run_eda(cfg, sources=None) -> dict:
    out = ensure_dir(Path(cfg["paths"]["outputs"]) / "eda")
    data_dir = ensure_dir(Path(cfg["paths"]["outputs"]) / "data")
    ecfg = cfg.get("eda", {}) or {}
    seed = int(cfg.get("seed", 0))
    rng = np.random.RandomState(seed)

    train_src, test_src = sources if sources is not None else build_sources(cfg)
    class_names = list(train_src.class_names)
    n_cls = len(class_names)
    summary: dict = {"dataset": cfg["data"].get("source"), "num_classes": n_cls,
                     "n_train": len(train_src), "n_test": len(test_src)}
    figures: dict[str, str] = {}

    # 1) class distribution -------------------------------------------------------------
    tr_counts = class_counts(train_src.labels, None, n_cls)
    te_counts = class_counts(test_src.labels, None, n_cls)
    train_idx, val_idx = stratified_split(train_src.labels, float(cfg["data"].get("val_fraction", 0.15)), seed)
    va_counts = class_counts(train_src.labels, val_idx, n_cls)
    tr_part = class_counts(train_src.labels, train_idx, n_cls)
    summary["class_distribution"] = {
        "train_min": int(tr_counts.min()), "train_max": int(tr_counts.max()),
        "train_mean": float(tr_counts.mean()),
        "imbalance_ratio_max_over_min": float(tr_counts.max() / max(1, tr_counts.min())),
        "test_min": int(te_counts.min()), "test_max": int(te_counts.max()),
        "val_fraction": float(cfg["data"].get("val_fraction", 0.15)),
        "n_train_after_split": len(train_idx), "n_val": len(val_idx),
    }
    figures["class_distribution"] = P.plot_class_distribution(
        {"train (full)": tr_counts, "test": te_counts}, class_names, out / "class_distribution.png")
    figures["split_distribution"] = P.plot_class_distribution(
        {"train part": tr_part, "validation": va_counts}, class_names, out / "split_distribution.png")
    save_json({"seed": seed, "val_fraction": cfg["data"].get("val_fraction", 0.15),
               "train": train_idx, "val": val_idx}, data_dir / "splits.json")

    # 2) image scan -----------------------------------------------------------------------
    max_images = ecfg.get("max_images")

    def pick(n: int) -> list[int]:
        idx = np.arange(n)
        if max_images and max_images < n:
            idx = np.sort(rng.choice(n, size=int(max_images), replace=False))
        return idx.tolist()

    df_tr = scan_images(train_src, pick(len(train_src)), desc="scan train")
    df_tr["split"] = "train"
    df_te = scan_images(test_src, pick(len(test_src)), desc="scan test")
    df_te["split"] = "test"
    df = pd.concat([df_tr, df_te], ignore_index=True)
    df.to_csv(out / "image_scan.csv", index=False)
    ok = df[~df["corrupted"]]
    mean, std = dataset_channel_stats(df)
    gray_like = ok["saturation"] < 0.02
    summary["images"] = {
        "scanned": int(len(df)),
        "corrupted": int(df["corrupted"].sum()),
        "corrupted_files": df.loc[df["corrupted"], ["split", "idx", "error"]].to_dict("records")[:20],
        "width_min": int(ok["width"].min()), "width_max": int(ok["width"].max()),
        "height_min": int(ok["height"].min()), "height_max": int(ok["height"].max()),
        "aspect_mean": float(ok["aspect"].mean()),
        "modes": {str(k): int(v) for k, v in ok["mode"].value_counts().items()},
        "grayscale_looking": int(gray_like.sum()),
        "blurriest_10pct_threshold": float(ok["blur"].quantile(0.10)),
        "dataset_mean_rgb": mean, "dataset_std_rgb": std,
    }
    figures["image_statistics"] = P.plot_image_statistics(df, out / "image_statistics.png")
    figures["channel_statistics"] = P.plot_channel_statistics(mean, std, out / "channel_statistics.png")

    # 3) duplicates -------------------------------------------------------------------------
    groups = find_duplicate_groups(df)
    cross = [g for g in groups if {s for s, _ in g} == {"train", "test"}]
    summary["duplicates"] = {
        "groups_total": len(groups), "groups_train_test_leak": len(cross),
        "examples": [[list(map(list, g))] for g in groups[:5]],
    }
    label_clash = 0
    lab_of = {("train", int(r.idx)): int(r.label) for r in df_tr.itertuples()}
    lab_of.update({("test", int(r.idx)): int(r.label) for r in df_te.itertuples()})
    for g in groups:
        if len({lab_of[k] for k in g}) > 1:
            label_clash += 1
    summary["duplicates"]["groups_with_conflicting_labels"] = label_clash

    # 4) sample grid + augmentation --------------------------------------------------------
    n_samples = min(int(ecfg.get("num_sample_images", 12)), len(train_src))
    sample_idx = rng.choice(len(train_src), size=n_samples, replace=False).tolist()
    images, titles = [], []
    for i in sample_idx:
        caption = split_description(train_src.get_description(i))[:1]
        images.append(train_src.get_image(i))
        titles.append(f"{class_names[train_src.labels[i]]}\n" + (f'"{caption[0]}"' if caption else ""))
    figures["samples"] = P.plot_sample_grid(images, titles, out / "samples.png")

    n_aug = min(int(ecfg.get("num_aug_images", 4)), n_samples)
    figures["augmentation_examples"] = P.plot_augmentation_examples(
        train_src, sample_idx[:n_aug], build_train_transform(cfg), cfg, out / "augmentation_examples.png")
    figures["augmentation_presets"] = P.plot_augmentation_presets(
        train_src, sample_idx[0], ["none", "light", "standard", "strong"], cfg, out / "augmentation_presets.png")

    # 5) captions ----------------------------------------------------------------------------
    if train_src.has_captions:
        summary["captions"] = _caption_eda(cfg, train_src, test_src, out, data_dir, figures)
    else:
        summary["captions"] = "dataset has no captions (not needed for Milestone 1)"

    summary["figures"] = figures
    save_json(summary, out / "eda_summary.json")
    (out / "EDA_SUMMARY.md").write_text(_markdown_summary(summary), encoding="utf-8")
    log.info("EDA finished. Figures and summary in %s", out)
    return summary


def _descriptions(src: RecordSource) -> list[str]:
    if hasattr(src, "descriptions"):
        return src.descriptions()
    return [src.get_description(i) or "" for i in range(len(src))]


def _caption_eda(cfg, train_src, test_src, out: Path, data_dir: Path, figures: dict) -> dict:
    train_desc, test_desc = _descriptions(train_src), _descriptions(test_src)
    raw_tr = [split_description(t) for t in train_desc]
    raw_te = [split_description(t) for t in test_desc]
    raw_stats = caption_stats(raw_tr)

    cleaner = CaptionCleaner(CaptionCleaningConfig.from_dict(cfg.get("caption_cleaning")))
    cleaner.fit(train_desc)                     # vocabulary statistics from TRAIN only
    typos = cleaner.likely_typos(100)
    cleaner.stats.clear()
    clean_tr = [cleaner.clean_description(t) for t in train_desc]
    clean_te = [cleaner.clean_description(t) for t in test_desc]
    clean_stats = caption_stats(clean_tr)

    # outputs reused by Milestone 2 (captioning)
    save_json({
        "train": clean_tr, "test": clean_te,
        "train_file_names": train_src.file_names() if hasattr(train_src, "file_names") else None,
        "cleaning_config": cleaner.config.__dict__,
    }, data_dir / "captions_clean.json")
    pd.DataFrame(
        [{"wrong": w, "corrected_to": r, "times": n} for (w, r), n in cleaner.corrections.most_common()]
    ).to_csv(out / "caption_corrections.csv", index=False)
    pd.DataFrame(typos).to_csv(out / "caption_likely_typos.csv", index=False)

    figures["caption_statistics"] = P.plot_caption_statistics(raw_stats, clean_stats, out / "caption_statistics.png")
    n_words_raw = Counter(raw_stats["word_counts"])
    short_lists = [i for i, c in enumerate(raw_tr) if len(c) != 10][:10]
    drop_stats = {k: int(v) for k, v in cleaner.stats.items()}
    trim = lambda s: {k: v for k, v in s.items() if k not in ("lengths", "word_counts")}  # noqa: E731
    return {
        "raw": trim(raw_stats), "clean": trim(clean_stats),
        "test_raw_captions": sum(len(c) for c in raw_te),
        "test_clean_captions": sum(len(c) for c in clean_te),
        "cleaning_actions": drop_stats,
        "likely_typos_found": len(typos),
        "typo_examples": typos[:10],
        "top_corrections": [{"wrong": w, "right": r, "times": n} for (w, r), n in cleaner.corrections.most_common(10)],
        "images_with_non_10_captions_examples": short_lists,
        "rare_word_share_raw": float(raw_stats["words_le2"] / max(1, len(n_words_raw))),
    }


def _markdown_summary(s: dict) -> str:
    img, dist, dup = s["images"], s["class_distribution"], s["duplicates"]
    lines = [
        "# EDA summary (auto-generated - copy the numbers into the report and ADD YOUR OWN INTERPRETATION)",
        "",
        f"- Dataset: `{s['dataset']}`, {s['num_classes']} classes, {s['n_train']} train / {s['n_test']} test images.",
        f"- Class balance (train): {dist['train_min']}-{dist['train_max']} images per class "
        f"(mean {dist['train_mean']:.1f}, max/min = {dist['imbalance_ratio_max_over_min']:.2f}).",
        f"- Validation split: {dist['n_val']} images (stratified, {dist['val_fraction']:.0%} of train); "
        f"{dist['n_train_after_split']} images left for training.",
        f"- Images scanned: {img['scanned']}; corrupted: {img['corrupted']}.",
        f"- Sizes: width {img['width_min']}-{img['width_max']} px, height {img['height_min']}-{img['height_max']} px "
        f"(mean aspect ratio {img['aspect_mean']:.2f}) -> images must be resized/cropped to a fixed size.",
        f"- Stored modes: {img['modes']}; grayscale-looking images: {img['grayscale_looking']} "
        "(they carry no colour information - relevant for the colourisation task in Milestone 2).",
        f"- Pixel mean (RGB): {[round(v, 3) for v in img['dataset_mean_rgb']]}, "
        f"std: {[round(v, 3) for v in img['dataset_std_rgb']]}.",
        f"- Near-duplicate groups: {dup['groups_total']} "
        f"(train/test leakage groups: {dup['groups_train_test_leak']}, conflicting labels: "
        f"{dup['groups_with_conflicting_labels']}).",
    ]
    cap = s.get("captions")
    if isinstance(cap, dict):
        r, c = cap["raw"], cap["clean"]
        lines += [
            "",
            "## Captions",
            f"- Raw: {r['n_captions']} captions for {r['n_images']} train images "
            f"(images without exactly 10 captions: {r['images_without_10_captions']}).",
            f"- Length (words): mean {r['length_mean']:.1f} +- {r['length_std']:.1f}, "
            f"range {r['length_min']}-{r['length_max']}.",
            f"- Vocabulary: raw {r['vocab_size']} words ({r['hapax_words']} appear once) -> "
            f"cleaned {c['vocab_size']} words.",
            f"- Cleaning actions: {cap['cleaning_actions']}.",
            f"- Likely typos found: {cap['likely_typos_found']} (see caption_likely_typos.csv).",
        ]
    lines += ["", "## Figures"] + [f"- {k}: `{Path(v).name}`" for k, v in s["figures"].items()]
    return "\n".join(lines) + "\n"
