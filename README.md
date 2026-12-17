# From Pixels to Language - CSE 488 Deep Learning Final Project

One visual encoder, three tasks, on CUB-200-2011:

* **Milestone 1** - EDA (Task 1.1) and image classification + encoder training (Task 1.2).
* **Milestone 2** - colourisation (Task 2.1, U-Net on our encoder) and image captioning (Task 2.2,
  frozen encoder + LSTM-attention or Transformer decoder). Both reuse the encoder trained in Milestone 1.

> Team 30: Hasan Sherif, Nada Gamal, Jana Ehab, Malek Wael, Paula Hanna

## 1. Setup

```bash
git clone https://github.com/HasanSherif77/DL_Project.git && cd DL_Project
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
| 2a'. Baseline, 90 epochs (encoder of the scratch runs in Milestone 2) | `python -m src.cli train --task classification --config configs/cls_scratch_90ep.yaml` |
| **2b. Transfer learning (fine-tune)** | `python -m src.cli train --task classification --config configs/cls_resnet18.yaml` |
| 2c. Frozen backbone | `python -m src.cli train --task classification --config configs/cls_resnet18_frozen.yaml` |
| 2d. Other backbones | `configs/cls_resnet50.yaml`, `configs/cls_efficientnet_b0.yaml`, `configs/cls_convnext_tiny.yaml` |
| **3. Hyperparameter tuning (grid + random + comparison)** | `python -m src.cli tune --config configs/tune.yaml --method both` |
| 3b. Tuning the scratch model | `python -m src.cli tune --config configs/tune_scratch.yaml --method both` |
| 3c. Retrain with the best found params, full length | `python -m src.cli train --task classification --config configs/cls_resnet18_tuned.yaml` (values of our search; a new search writes its own `outputs/tuning/<method>/best_config.yaml`) |
| **4. Compare runs / select final model** | `python -m src.cli compare` |
| **5. Grad-CAM (correct + wrong)** | `python -m src.cli gradcam --checkpoint outputs/runs/<run>/best.pt` |
| 6. Evaluate a checkpoint | `python -m src.cli evaluate --task classification --checkpoint outputs/runs/<run>/best.pt --split test` |
| 7. Predict one image | `python -m src.cli predict --task classification --image bird.jpg --checkpoint outputs/runs/<run>/best.pt --gradcam` |
| **8. Benchmark** | `python -m src.cli benchmark --backbone resnet50` (published numbers already in `configs/benchmarks.yaml`; re-check them in the papers) |
| Experiment tracking UI | `mlflow ui --backend-store-uri sqlite:///outputs/mlflow.db` |

`<run>` is the `run_name` from the config, e.g. `scratch_resnet`, `resnet18_finetune`.

## 2b. Exact commands (Milestone 2)

Train the Milestone 1 classifiers first: Milestone 2 loads the encoder from
`encoder.checkpoint` (default `outputs/runs/resnet18_finetune/best.pt`; change it in the config or with
`--override encoder.checkpoint=...` to the run you selected as final).

| Step | Command |
|---|---|
| **Colourisation (U-Net, fine-tuned encoder)** | `python -m src.cli train --task colorization --config configs/color_unet.yaml` |
| Colourisation, frozen encoder (ablation) | `python -m src.cli train --task colorization --config configs/color_frozen.yaml` |
| Colourisation on the from-scratch encoder | `python -m src.cli train --task colorization --config configs/color_scratch.yaml` |
| **Captioning (Transformer decoder)** | `python -m src.cli train --task caption --config configs/cap_transformer.yaml` |
| Captioning (LSTM + attention decoder) | `python -m src.cli train --task caption --config configs/cap_lstm.yaml` |
| **Captioning, checkpoint selected on CIDEr** | `configs/cap_lstm_cider.yaml`, `configs/cap_transformer_cider.yaml` |
| ConvNeXt-Tiny as the shared encoder | `configs/color_convnext.yaml`, `configs/cap_lstm_convnext.yaml` |
| Captioning on the from-scratch encoder | `python -m src.cli train --task caption --config configs/cap_scratch.yaml` |
| Compare runs / select final model | `python -m src.cli compare --task colorization` and `python -m src.cli compare --task caption` |
| Evaluate a checkpoint | `python -m src.cli evaluate --task caption --checkpoint outputs/runs/<run>/best.pt --split test --beam 3` |
| **Colourise one image** | `python -m src.cli predict --task colorization --image bird.jpg --checkpoint outputs/runs/color_unet_convnext/best.pt --output colorized.png` |
| **Caption one image** | `python -m src.cli predict --task caption --image bird.jpg --checkpoint outputs/runs/cap_lstm_convnext_cider/best.pt` |
| **Where did the captioner look?** | `python -m src.cli predict --task caption --image bird.jpg --checkpoint outputs/runs/cap_lstm_convnext_cider/best.pt --attention --output caption.png` (LSTM decoder) |
| **Benchmark colourisation** | `python -m src.cli benchmark --task colorization --checkpoint outputs/runs/color_unet_resnet18/best.pt` (the open-source model needs the setup described in `src/evaluation/open_source_colorizer.py`, otherwise it is skipped) |
| **Benchmark captioning** | `pip install transformers` then `python -m src.cli benchmark --task caption --checkpoint outputs/runs/cap_transformer_resnet18/best.pt` (add `--no-blip` to skip BLIP) |
| Offline smoke tests (CPU, seconds) | `configs/smoke_color.yaml`, `configs/smoke_caption.yaml` |

Every run folder (`outputs/runs/<run>/`) contains `best.pt`, `config.yaml`, `history.csv`, `metrics.json`,
`curves.png` and example figures (colourisation: grayscale | colourised | ground truth, plus the best and
worst test images by PSNR; captioning: generated vs reference captions, best/worst by ROUGE-L, and
`test_captions.csv` with every generated caption). MLflow experiments: `cub-colorization`, `cub-captioning`.

## Results (Kaggle and Colab T4 GPUs, seed 42)

Trained models (`outputs/runs/<run>/best.pt`), logs and all figures: **[Google Drive, first runs](https://drive.google.com/drive/folders/19k55tb04HYm3n8gG9hjNBad3my056PY1?usp=sharing)**
and **[Google Drive, last six runs](https://drive.google.com/drive/folders/15rDhy6OCNknJBhoPD-3CIvEkoRdPxUd3?usp=sharing)** (marked with * below).
To use a trained model, put its `best.pt` in `outputs/runs/<run>/` (same folder name as on Drive).
The final model of every task is selected on the **validation** split; the test split is used once at the end.

### Milestone 1 - classification (200 species, 5,794 test images)

| Model | Pretrained | Params | Val acc | Test acc | Test top-5 | Test macro F1 |
|---|---|---|---|---|---|---|
| **ConvNeXt-Tiny** (selected) | ImageNet | 28.0M | 85.8% | **83.9%** | 95.9% | 0.838 |
| ResNet-50 | ImageNet | 23.9M | 82.1% | 82.1% | 95.0% | 0.820 |
| ResNet-18, tuned * | ImageNet | 11.3M | 78.6% | 76.5% | 92.6% | 0.762 |
| ResNet-18 (baseline) | ImageNet | 11.3M | 78.3% | 76.1% | 93.2% | 0.760 |
| ResNet-18, frozen encoder * | ImageNet | 11.3M | 66.8% | 63.8% | 89.0% | 0.636 |
| Scratch ResNet, 90 epochs | no | 2.9M | 55.4% | 53.5% | 79.9% | 0.531 |
| Scratch ResNet, 60 epochs | no | 2.9M | 49.5% | 48.4% | 76.4% | 0.477 |

Fine-tuning a pretrained encoder adds about 23-30 points over training from scratch. Tuning ResNet-18 gave almost no gain (+0.4 points).
Hyperparameter tuning (grid and random search, 12 trials each, 6 epochs per trial) is in `outputs/tuning/`.

### Milestone 2 - colourisation (test split)

| Model | PSNR (dB) | SSIM | MAE_ab | Colourfulness ratio |
|---|---|---|---|---|
| **U-Net + ConvNeXt-Tiny, fine-tuned** (selected) * | **24.73** | **0.939** | **8.11** | 0.74 |
| U-Net + ResNet-18, fine-tuned | 24.25 | 0.937 | 8.53 | 0.71 |
| U-Net + ResNet-18, frozen | 24.08 | 0.936 | 8.75 | 0.61 |
| U-Net + scratch encoder | 23.90 | 0.935 | 9.09 | 0.62 |
| Zhang et al. 2017 (siggraph17, open-source) * | 23.62 | 0.932 | 9.02 | **0.91** |
| Grayscale baseline (a = b = 0) | 22.63 | 0.928 | 11.23 | 0.00 |

### Milestone 2 - captioning (test split)

| Model | Val CIDEr-D | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr-D | Distinct captions |
|---|---|---|---|---|---|---|
| **LSTM + attention + ConvNeXt-Tiny** (selected) * | **0.736** | 0.919 | **0.676** | **0.747** | **0.728** | 95 |
| Transformer + ResNet-18 | 0.702 | **0.922** | 0.648 | 0.737 | 0.697 | 76 |
| Transformer + ResNet-18, epoch selected on CIDEr * | 0.701 | 0.921 | 0.650 | 0.738 | 0.698 | 78 |
| Transformer + scratch encoder | 0.677 | 0.915 | 0.651 | 0.736 | 0.681 | 70 |
| LSTM + attention + ResNet-18, epoch selected on CIDEr * | 0.659 | 0.911 | 0.665 | 0.739 | 0.652 | 38 |
| LSTM + attention + ResNet-18 | 0.658 | 0.911 | 0.665 | 0.739 | 0.651 | 34 |
| Nearest-neighbour retrieval (ConvNeXt-Tiny features) * | - | 0.729 | 0.226 | 0.463 | 0.200 | 2,721 |
| BLIP base, zero-shot | - | 0.286 | 0.015 | 0.287 | 0.006 | 495 |

**Limitation.** The decoders learn a small set of sentence templates and fill in the colours ("this bird has wings
that are black and has a white belly"). The 5,794 test images get only 34 to 95 distinct captions. Selecting the epoch
on CIDEr-D instead of BLEU-4 did not change this: both metrics peak at the same epoch. Beam search makes the repetition
stronger than greedy decoding (LSTM + ResNet-18, 800 validation images: 34 against 96 distinct captions). The ConvNeXt-Tiny
encoder helps a little. BLIP scores low because it writes short captions in another style ("a bird sitting on a branch"),
not because it sees the image badly.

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

### Milestone 2

* **Shared encoder** (`src/models/base.py`, `registry.build_task_encoder`): every encoder exposes
  `forward_pyramid` (feature maps at strides 2-32). Milestone 2 loads the encoder weights AND architecture
  from a Milestone 1 classification checkpoint.
* **Colourisation** (`src/models/colorization.py`, `src/training/colorization.py`): Lab colour space
  (`src/data/color.py`) - input = L (the grayscale image), target = a,b. U-Net decoder with skip connections from
  the encoder pyramid + the full-resolution L. Smooth-L1 loss on ab; images that are gray in the dataset get
  weight 0. Encoder frozen for the first epochs, then fine-tuned with a 10x smaller learning rate.
  Geometric augmentation only (colour jitter would corrupt the targets). Metrics
  (`src/evaluation/colorization_metrics.py`): PSNR, SSIM, MAE (RGB), MAE on ab, colourfulness ratio -
  always next to the grayscale baseline.
* **Captioning** (`src/models/captioning.py`, `src/training/captioning.py`): descriptions are split and
  cleaned with the same `CaptionCleaner` as the EDA (fitted on the training part only); word vocabulary
  (`src/data/vocabulary.py`, `min_freq` 3). The encoder is frozen; its feature map becomes h*w visual tokens
  projected to `d_model`. Decoders: LSTM with Bahdanau attention (Show, Attend and Tell) or a Transformer
  decoder (cross-attention to the visual tokens). Teacher forcing for training;
  autoregressive greedy / beam search for generation. Each epoch draws one of the ~10 captions per image at random.
  Metrics (`src/evaluation/caption_metrics.py`, implemented from the definitions and checked against nltk /
  rouge-score): corpus BLEU-1..4, ROUGE-L, CIDEr-D, caption diversity. `compare --task caption` selects on validation
  CIDEr; for runs trained before CIDEr was added, run `evaluate --split val` (and `test`) on them first.
* **Attention maps** (`src/visualization/attention.py`): for each generated word, the image region the LSTM decoder used.
* **Training loop** (`src/training/epoch_trainer.py`): one template (optimiser groups, warm-up + cosine,
  AMP, clipping, freeze schedule, tracking, best checkpoint on a validation metric) shared by both tasks.
* **Benchmark** (`src/evaluation/task_benchmark.py`): same test images, same metric code - colourisation vs
  the grayscale baseline and an open-source pretrained model (Zhang et al., 2017); captioning vs a nearest-neighbour retrieval baseline and the open-source BLIP model
  (zero-shot). Published numbers can be added to `configs/benchmarks_m2.yaml`.

## 4. Project structure

```
configs/        YAML hyperparameters / run settings (base.yaml + one file per experiment)
notebooks/      experiments only (final code is pure Python run through the CLI)
src/
  data/         sources (HF / folder / synthetic), splits, transforms, captions, eda, datamodule
  data/ (M2)    color (Lab), vocabulary, task_datasets (colourisation / caption datasets)
  models/       base encoder interface, scratch CNN, torchvision backbones, classifier, registry,
                colorization (U-Net), captioning (LSTM-attention / Transformer decoders, beam search)
  training/     trainer, pipeline (one full run), tuning (grid / random),
                epoch_trainer (shared M2 loop), colorization, captioning, task_runs (comparison)
  evaluation/   metrics, predictions, benchmark, colorization_metrics, caption_metrics, task_benchmark,
                open_source_colorizer
  visualization/ eda plots, result plots, Grad-CAM, task_plots (M2 figures), attention (caption maps)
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
Selvaraju et al. 2017 (Grad-CAM), Ronneberger et al. 2015 (U-Net), Zhang et al. 2016 (Colorful Image
Colorization, Lab formulation), Xu et al. 2015 (Show, Attend and Tell), Vaswani et al. 2017 (Transformer),
Papineni et al. 2002 (BLEU), Lin 2004 (ROUGE), Vedantam et al. 2015 (CIDEr), Zhang et al. 2017 (open-source
colourisation model), Li et al. 2022 (BLIP).
