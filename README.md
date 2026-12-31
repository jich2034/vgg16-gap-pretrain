# Lightweight VGG16 with Global Average Pooling (VGG16_GAP)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Lightning](https://img.shields.io/badge/PyTorch%20Lightning-2.x-792EE5?logo=lightning&logoColor=white)
![GPU](https://img.shields.io/badge/GPU-GTX%201050%20Ti%20(4GB)-76B900?logo=nvidia&logoColor=white)

A lightweight custom **VGG16** backbone replacing parameter-heavy fully connected layers with **Batch Normalization** and **Global Average Pooling (GAP)**.  
Designed as a low-VRAM feature extractor for high-resolution anomaly detection tasks on **4GB VRAM GPUs**.

## Key Features

* **Drastic Parameter Reduction**: Eliminates standard VGG16 FC layers (`4096 → 4096 → 1000`), keeping backbone memory footprint around `0.4–0.6 GB`.
* **Batch Normalization Integration**: Stabilizes intermediate feature distributions across multi-scale stages (`Stage 1–5: 64ch to 512ch`).

### Comparison with Standard VGG16

Replacing the three dense layers (`25088 -> 4096 -> 4096 -> 1000`, ~123.6M parameters) with `AdaptiveAvgPool2d((1, 1))`, `Dropout(0.0)`, and a single `Linear(512, 300)` head cuts total parameters by roughly **89.2%** (about **9.3x** smaller than `vgg16_bn`), while training strictly from random initialization (`weights=None`) without pre-trained weights.

| Model | Dataset / Init | Classifier Head | Parameters | Eval | Top-1 Acc / Err (%) | Top-5 Acc / Err (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `vgg16` (`IMAGENET1K_V1`) | ImageNet-1K (1,000 cls, pre-trained) | `FC (4096 -> 4096 -> 1000)` | 138.36M | 1-crop | 71.59 / 28.41 | 90.38 / 9.62 |
| `vgg16_bn` (`IMAGENET1K_V1`) | ImageNet-1K (1,000 cls, pre-trained) | `FC (4096 -> 4096 -> 1000)` | 138.37M | 1-crop | 73.36 / 26.64 | 91.52 / 8.48 |
| **`VGG16_GAP` (Ours)** | Open Images V7 (300 cls, scratch) | `GAP + Dropout(0.0) + Linear(512 -> 300)` | **14.88M** | 1-crop | **38.99** / 61.01 | **67.27** / 32.73 |
| **`VGG16_GAP` (Ours)** | Open Images V7 (300 cls, scratch) | `GAP + Dropout(0.0) + Linear(512 -> 300)` | **14.88M** | 10-crop | **41.36** / 58.64 | **70.01** / 29.99 |

* **Parameter breakdown (`VGG16_GAP`)**: 14.72M in the 13 `Conv2d + BatchNorm2d` layers + 0.15M (`153,900`) in the final `Linear(512, 300)` layer (`512 × 300 + 300`).
* **Evaluation protocol (`VGG16_GAP`)**: Checkpoint `vgg16_bn_gap_oi300_scratch_ep399.ckpt` (Epoch 399 / 400, step 100k) evaluated on the full 300-class validation split (15,000 images: 300 classes × 50 images) in FP32 on an NVIDIA GeForce GTX 1050 Ti (`Resize(256)` + `224×224` crop, ImageNet mean/std).
* **Run details**: `1-crop` (`batch_size=64`) finished in `03:15` (`loss=2.5752`, Top-1 `38.99%` / err `61.01%`, Top-5 `67.27%` / err `32.73%`); `10-crop` (`batch_size=4`, softmax probability average across 4 corners + center and horizontal flips) finished in `32:06` (`loss=2.4754`, Top-1 `41.36%` / err `58.64%`, Top-5 `70.01%` / err `29.99%`), gaining `+2.37 pt` Top-1 and `+2.74 pt` Top-5 over `1-crop`.
* **Comparability note**: Figures are not directly comparable across rows because `VGG16_GAP` is trained from scratch on a 300-class Open Images V7 subset with co-occurring labels assigned to the lowest-frequency positive class, whereas the `torchvision.models` (`IMAGENET1K_V1`) reference figures use pre-trained 1,000-class ImageNet-1K evaluation. The previous ImageNet-1K fine-tuned results (`63.18%` 1-crop / `65.94%` 10-crop) are preserved on branch `legacy/imagenet-1k` (tag `imagenet-1k-freeze`, commit `2a39d88`).

## Model Architecture (`VGG16_GAP`)

```mermaid
flowchart TB
    classDef io fill:#f3f4f6,stroke:#4b5563,stroke-width:2px,color:#111827,font-weight:bold;
    classDef conv fill:#dbeafe,stroke:#2563eb,stroke-width:1.5px,color:#1e3a8a;
    classDef pool fill:#dcfce7,stroke:#16a34a,stroke-width:1.5px,color:#14532d;
    classDef gap fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f,font-weight:bold;
    classDef fc fill:#f3e8ff,stroke:#9333ea,stroke-width:2px,color:#581c87,font-weight:bold;

    subgraph Row1["Feature Extraction (Stage 1 - 3)"]
        direction LR
        In["Input Image<br/>3×224×224"]:::io
        S1["Stage 1 (Layer 1-2)<br/>Conv 3×3 ×2<br/>64×224×224"]:::conv
        P1["MaxPool (s=2)<br/>64×112×112"]:::pool
        S2["Stage 2 (Layer 3-4)<br/>Conv 3×3 ×2<br/>128×112×112"]:::conv
        P2["MaxPool (s=2)<br/>128×56×56"]:::pool
        S3["Stage 3 (Layer 5-7)<br/>Conv 3×3 ×3<br/>256×56×56"]:::conv
        P3["MaxPool (s=2)<br/>256×28×28"]:::pool

        In --> S1 --> P1 --> S2 --> P2 --> S3 --> P3
    end

    subgraph Row2["Feature Extraction (Stage 4 - 5) & Classifier"]
        direction LR
        S4["Stage 4 (Layer 8-10)<br/>Conv 3×3 ×3<br/>512×28×28"]:::conv
        P4["MaxPool (s=2)<br/>512×14×14"]:::pool
        S5["Stage 5 (Layer 11-13)<br/>Conv 3×3 ×3<br/>512×14×14"]:::conv
        P5["MaxPool (s=2)<br/>512×7×7"]:::pool
        GAP["Global Avg Pool<br/>(AdaptiveAvgPool2d)<br/>512×1×1"]:::gap
        FC["Flatten + Dropout(0.0)<br/>+ Linear (512 → N)"]:::fc
        Out["Output<br/>(num_classes)"]:::io

        S4 --> P4 --> S5 --> P5 --> GAP --> FC --> Out
    end

    Row1 --> Row2
```

## Directory Structure

```text
vgg16-gap-pretrain/
|-- README.md
|-- .gitignore
|-- requirements.txt
|-- realtime_webcam_oi300.m
|-- export_backbone_weights.py
|-- data
|   `-- class_index.csv    # 300-class mapping (train/ and val/ are gitignored)
|-- src/
|   |-- __init__.py
|   |-- vgg16.py           # VGG16_GAP architecture definition
|   |-- train.py           # Scratch training script
|   `-- eval_imagenet.py   # 1-crop / 10-crop evaluation script
`-- tools/
    |-- __init__.py
    `-- export_onnx.py     # Export ONNX model and 300-class .mat labels
```

---

## Quick Start (Usage)

Please **run all commands from the project root (`vgg16-gap-pretrain/`) with the `-m` option**.

### 1. Setting Up the Environment (Installation)
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Dataset Setup
Set up the Open Images V7 300-class ImageFolder dataset under `data/` (directory or Windows junction):
```text
data/
|-- class_index.csv
|-- train/
`-- val/
```

### 3. Training

Run scratch training on the Open Images V7 300-class subset from the repository root:

```bash
python -m src.train
```

`src/train.py` takes **no CLI arguments**—dataset paths, batch size, optimizer/scheduler settings, epoch count, and checkpoint directories are configured directly inside `src/train.py`. Edit those values before running if you want to adjust the schedule or hardware budget.

* **Backbone initialization**: Initializes `VGG16_GAP` (`Conv2d` + `BatchNorm2d` + `ReLU` backbone with `AdaptiveAvgPool2d((1, 1))` + `Dropout(0.0)` + `Linear(512, 300)`) strictly from random weights (`weights=None` with Kaiming normal initialization). No pre-trained weights or layer-freezing callbacks are used.
* **Optimizer & schedule**: Trains all layers end-to-end with `AdamW` (`lr=2e-4`, `weight_decay=0.05`), a 5-epoch `LinearLR` warmup followed by `CosineAnnealingLR`, `CrossEntropyLoss(label_smoothing=0.1)`, FP32 (`32-true`), and `accumulate_grad_batches=2`.
* **Checkpoints & resume**: `ModelCheckpoint` writes checkpoints to `checkpoints_oi300_scratch/` (`vgg16-oi300-{epoch:03d}-{val_loss:.3f}.ckpt` plus `last.ckpt`). Subsequent runs automatically search `checkpoints_oi300_scratch/` and resume from `last.ckpt` (or the latest `.ckpt` file, restoring optimizer, scheduler, and DataModule shuffle cursor); remove or move existing `.ckpt` files to start a fresh run.
* **Dataset metadata**: Uses `data/class_index.csv` (`folder`, `mid`, `display_name`, `train_pool_count`) alongside `data/train/` and `data/val/` built from `train-annotations-human-imagelabels-boxable.csv` (`Confidence == 1`, assigning each multi-label image to its lowest-frequency positive class without overlap across 300 classes with at least 640 candidate images: 50 images/class for `val` and 590–1,000 images/class for `train`).
* **Monitoring & logging**: Displays progress with `RichProgressBar`, logs metrics via `TensorBoardLogger` (`tb_logs_gap/vgg16_oi300_scratch`), and guards GPU temperature with `ThermalGuardCallback`.

```bash
# Inspect training and validation curves in TensorBoard
tensorboard --logdir tb_logs_gap
```

### 4. Validation
```bash
# 1-crop evaluation on the 300-class validation split (default: batch_size=64)
python -m src.eval_imagenet

# 10-crop evaluation (4 corners + center x horizontal flip, batch_size=4)
python -m src.eval_imagenet --ten-crop

# Specify custom validation directory, checkpoint, and worker count
python -m src.eval_imagenet \
  --val-dir data/val \
  --ckpt checkpoints_oi300_scratch/vgg16_bn_gap_oi300_scratch_ep399.ckpt \
  --ten-crop \
  --num-workers 2
```

### Backbone Weights Download

The exported convolutional backbone weights (`layer1`–`layer13`, excluding the 300-class `fc.*` head) are hosted on Google Drive as a pure `state_dict` (`.pth`) trained strictly from random initialization (`weights=None`) on the Open Images V7 300-class subset.

* **File**: `vgg16_gap_oi300_backbone.pth`
* **Download**: [Google Drive (`vgg16_gap_oi300_backbone.pth`)](https://drive.google.com/file/d/1dAiCqF9wFgpKTW4F57J32pJmeRrm256w/view?usp=sharing)
* **SHA-256**: `<63e00194a8b59c41530760d1efae3444a07802a94733b1536c4007def9a6329f`
* **Source checkpoint**: `vgg16_bn_gap_oi300_scratch_ep399.ckpt` (Epoch 399 / 400, step 100k; 1-crop Top-1 `38.99%` / Top-5 `67.27%`, 10-crop Top-1 `41.36%` / Top-5 `70.01%`)

```python
import torch
from src.vgg16 import VGG16_GAP

model = VGG16_GAP(num_classes=10)
backbone_state = torch.load(
    "vgg16_gap_oi300_backbone.pth",
    map_location="cpu",
    weights_only=True,
)
model.load_state_dict(backbone_state, strict=False)
```

### Weights & Dataset Notice
Dataset images and full Lightning checkpoints are not stored in this repository; exported backbone weights (vgg16_gap_oi300_backbone.pth) are provided via the external link above. The previous ImageNet-1K fine-tuning pipeline is frozen at branch legacy/imagenet-1k and tag imagenet-1k-freeze (commit 2a39d88).

- **Weight initialization**: Trained from scratch (`weights=None`, Kaiming normal initialization) directly in `src/vgg16.py`; no third-party pre-trained weight files are loaded or bundled.
- **Training setup**: Trains the full convolutional backbone and Global Average Pooling (GAP) classification head (`300` classes) from epoch 0 on the Open Images V7 subset.
- Dataset terms: Subset derived from Open Images V7. Individual images are collected under CCBY 2.0; verify per-image license status and attribution requirements per the dataset provider's guidance when usage goes beyond internal evaluation.

## References

* Karen Simonyan and Andrew Zisserman, *"Very Deep Convolutional Networks for Large-Scale Image Recognition,"* ICLR 2015.
* Alina Kuznetsova et al., *"The Open Images Dataset V4: Unified Image Classification, Object Detection, and Visual Relationship Detection at Scale,"* IJCV 2020.
