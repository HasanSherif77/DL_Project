# From Pixels to Language - CSE 485 / CSE 488 Deep Learning Final Project

Milestone 1: **EDA (Task 1.1)** and **image classification + encoder training (Task 1.2)** on
CUB-200-2011. Colourisation and captioning (Milestone 2) will reuse the encoder trained here.

> Team: _fill in names, GitHub accounts and team number_ (see `TEAM_TASKS.md`)

## 1. Setup

```bash
git clone <your-repo-url> && cd <repo>
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

On **Google Colab / Kaggle** the GPU build of PyTorch is already installed, so only run
`pip install datasets mlflow` (see `notebooks/00_colab_quickstart.ipynb`).

Check that everything works (offline, ~15 s, CPU only):

```bash
python -m pytest -q
python -m src.cli train --task classification --config configs/smoke.yaml
```

The dataset (CUB-200-2011 with captions, ~1.1 GB) downloads automatically from Hugging Face on first
use (`Multimodal-Fatima/CUB_train` and `Multimodal-Fatima/CUB_test`). Set `data.cache_dir` to a Drive
folder to avoid re-downloading on Colab.

## 2. Exact commands (Milestone 1)

Every command accepts `--config <yaml>` and `--override key=value ...`
(e.g. `--override train.epochs=30 data.batch_size=32`).

| Step | Command |
|---|---|
| **1. EDA, cleaning, splits** | `python -m src.cli eda --config configs/base.yaml` |
| **2a. Baseline CNN from scratch** | `python -m src.cli train --task classification --config configs/cls_scratch.yaml` |
| **2b. Transfer learning (fine-tune)** | `python -m src.cli train --task classification --config configs/cls_resnet18.yaml` |
| 2c. Frozen backbone | `python -m src.cli train --task classification --config configs/cls_resnet18_frozen.yaml` |
| 2d. Other backbones | `configs/cls_resnet50.yaml`, `configs/cls_efficientnet_b0.yaml`, `configs/cls_convnext_tiny.yaml` |
| **3. Hyperparameter tuning (grid + random + comparison)** | `python -m src.cli tune --config configs/tune.yaml --method both` |
| 3b. Tuning the scratch model | `python -m src.cli tune --config configs/tune_scratch.yaml --method both` |
| 3c. Retrain with the best found params | `python -m src.cli train --task classification --config outputs/tuning/random/best_config.yaml` |
| **4. Compare runs / select final model** | `python -m src.cli compare` |
| **5. Grad-CAM (correct + wrong)** | `python -m src.cli gradcam --checkpoint outputs/runs/<run>/best.pt` |
| 6. Evaluate a checkpoint | `python -m src.cli evaluate --task classification --checkpoint outputs/runs/<run>/best.pt --split test` |
| 7. Predict one image | `python -m src.cli predict --task classification --image bird.jpg --checkpoint outputs/runs/<run>/best.pt --gradcam` |
| **8. Benchmark** | `python -m src.cli benchmark --backbone resnet50` (published numbers already in `configs/benchmarks.yaml`; re-check them in the papers) |
| Experiment tracking UI | `mlflow ui --backend-store-uri sqlite:///outputs/mlflow.db` |

`<run>` is the `run_name` from the config, e.g. `scratch_resnet`, `resnet18_finetune`.

## 3. What each part does

* **EDA** (`src/data/eda.py`): class distribution, image sizes/modes/aspect ratio, corrupted files, blur,
  brightness, grayscale images, near-duplicates (difference hash, incl. train/test leakage), pixel mean/std,
  caption statistics, typo detection, caption cleaning. Outputs figures + `EDA_SUMMARY.md` +
  `eda_summary.json` in `outputs/eda/`, the split in `outputs/data/splits.json` and the cleaned captions in
  `outputs/data/captions_clean.json` (used in Milestone 2).
* **Validation split**: 15 % of the train split, stratified by class. The test set is never used for
  tuning or model selection - the final model is chosen by validation accuracy.
* **Augmentation** (`src/data/transforms.py`): presets `none / light / standard / strong`, justified in the
  module docstring (no vertical flips, mild colour jitter because colour identifies species).
* **Models** (`src/models/`): `scratch_resnet` (our own ResNet-style encoder), and ImageNet-pretrained
  `resnet18`, `resnet50`, `efficientnet_b0`, `convnext_tiny`. All implement `BaseEncoder`, so they are
  swappable and reusable as the backbone of colourisation/captioning.
* **Transfer learning options**: full fine-tune (`encoder_lr_mult: 0.1`), frozen backbone
  (`freeze_encoder_epochs: -1`), two-phase (`freeze_encoder_epochs: 3`).
* **Tuning** (`src/training/tuning.py`): Grid Search and Random Search with identical budgets; produces
  `outputs/tuning/comparison/grid_vs_random.{png,csv,json}` (best score, trials to best, time).
* **Metrics** (`src/evaluation/metrics.py`): accuracy, top-5, macro precision/recall/F1, weighted F1,
  confusion matrix, per-class report, most confused pairs. `METRIC_EXPLANATIONS` has the definitions for the report.
* **Grad-CAM** (`src/visualization/gradcam.py`): implemented from scratch with hooks; figures for correct
  predictions and the most confident wrong ones, showing the CAM for the predicted AND the true class.
* **Tracking**: MLflow logs hyperparameters, per-epoch metrics, final metrics, curves, and the checkpoint path.

## 4. Project structure

```
configs/        YAML hyperparameters / run settings (base.yaml + one file per experiment)
notebooks/      experiments only (final code is pure Python run through the CLI)
src/
  data/         sources (HF / folder / synthetic), splits, transforms, captions, eda, datamodule
  models/       base encoder interface, scratch CNN, torchvision backbones, classifier, registry
  training/     trainer, pipeline (one full run), tuning (grid / random)
  evaluation/   metrics, predictions, benchmark
  visualization/ eda plots, result plots, Grad-CAM
  utils/        config, seed, io, tracking (MLflow)
  cli.py        command line entry point
tests/          pytest unit tests
outputs/        figures, logs, checkpoints (not committed)
```

## 5. Using a different dataset (Section 3.2 of the brief)

Set `data.source: folder` and point `data.folder.train_dir` / `test_dir` to folders laid out as
`root/<class_name>/*.jpg`. Captions (needed for Milestone 2) go in `root/captions.json` as
`{"<class>/<file>.jpg": "caption 1\ncaption 2"}`.

## 6. Reproducibility

Seeds are set for python/numpy/torch/dataloader workers (`seed` in the config; `train.deterministic: true`
for bit-exact runs). Every run folder stores its resolved `config.yaml`, `metrics.json`, `history.csv`.

## 7. References

See the references section of the report. Key sources: Wah et al. 2011 (CUB-200-2011), Reed et al. 2016
(captions), He et al. 2016 (ResNet), Tan & Le 2019 (EfficientNet), Liu et al. 2022 (ConvNeXt),
Selvaraju et al. 2017 (Grad-CAM).
