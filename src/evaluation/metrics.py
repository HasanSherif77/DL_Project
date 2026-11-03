"""Classification metrics (more than one, as required) and what each of them means."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

# Copy these into the report (Section 7, item 7) and add what YOUR scores mean.
METRIC_EXPLANATIONS = {
    "accuracy": "Share of images whose top-1 predicted species is correct. Easy to read, but it hides "
                "which classes fail and can look good on imbalanced data.",
    "top5_accuracy": "Share of images whose true species is among the 5 highest scored classes. With 200 "
                     "visually similar species (e.g. many warblers) it shows whether the model is 'almost right'.",
    "precision_macro": "For each class: of the images predicted as that class, how many truly are. Averaged "
                       "over classes with equal weight. Low = the model over-predicts some classes.",
    "recall_macro": "For each class: of the images that truly are that class, how many were found. Averaged "
                    "over classes with equal weight. Low = some species are often missed.",
    "f1_macro": "Harmonic mean of precision and recall per class, averaged over classes. The best single "
                "number when you care about every class equally.",
    "f1_weighted": "Like macro F1 but classes are weighted by how many images they have.",
    "confusion_matrix": "Matrix of true class (rows) vs predicted class (columns). Off-diagonal cells show "
                        "which species the model confuses with each other.",
}


def classification_metrics(targets, preds, logits=None, num_classes: int | None = None) -> dict:
    t = np.asarray(targets)
    p = np.asarray(preds)
    num_classes = num_classes or int(max(t.max(), p.max()) + 1)
    out = {"accuracy": float((t == p).mean()), "n_samples": int(len(t))}
    if logits is not None:
        lg = torch.as_tensor(logits)
        k = min(5, lg.shape[1])
        topk = lg.topk(k, dim=1).indices.numpy()
        out["top5_accuracy"] = float((topk == t[:, None]).any(axis=1).mean())
    labels = list(range(num_classes))
    for avg in ("macro", "weighted"):
        pr, rc, f1, _ = precision_recall_fscore_support(t, p, labels=labels, average=avg, zero_division=0)
        if avg == "macro":
            out["precision_macro"], out["recall_macro"] = float(pr), float(rc)
        out[f"f1_{avg}"] = float(f1)
    return out


def per_class_report(targets, preds, class_names) -> pd.DataFrame:
    labels = list(range(len(class_names)))
    pr, rc, f1, support = precision_recall_fscore_support(targets, preds, labels=labels, zero_division=0)
    return pd.DataFrame({"class": class_names, "precision": pr, "recall": rc, "f1": f1, "support": support})


def confusion(targets, preds, num_classes: int) -> np.ndarray:
    return confusion_matrix(targets, preds, labels=list(range(num_classes)))


def most_confused_pairs(cm: np.ndarray, class_names, top: int = 15) -> list[dict]:
    off = cm.copy()
    np.fill_diagonal(off, 0)
    flat = np.dstack(np.unravel_index(np.argsort(-off, axis=None), off.shape))[0][:top]
    return [
        {"true": class_names[i], "predicted": class_names[j], "count": int(off[i, j])}
        for i, j in flat if off[i, j] > 0
    ]
