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

Replacing the three dense layers (`25088 -> 4096 -> 4096 -> 1000`, ~123.6M parameters) with `AdaptiveAvgPool2d((1, 1))`, `Dropout(0.0)`, and a single `Linear(512, 1000)` head cuts total parameters by roughly **89%** (about **9.1x** smaller than `vgg16_bn`), trading top-end accuracy for a much lighter classifier.

| Model | Classifier Head | Parameters | Eval | Top-1 Acc / Err (%) | Top-5 Acc / Err (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `vgg16` (`IMAGENET1K_V1`) | `FC (4096 -> 4096 -> 1000)` | 138.36M | 1-crop | 71.59 / 28.41 | 90.38 / 9.62 |
| `vgg16_bn` (`IMAGENET1K_V1`) | `FC (4096 -> 4096 -> 1000)` | 138.37M | 1-crop | 73.36 / 26.64 | 91.52 / 8.48 |
| **`VGG16_GAP` (Ours)** | `GAP + Dropout(0.0) + Linear(512 -> 1000)` | **15.24M** | 1-crop | **63.18** / 36.82 | **85.45** / 14.55 |
| **`VGG16_GAP` (Ours)** | `GAP + Dropout(0.0) + Linear(512 -> 1000)` | **15.24M** | 10-crop | **65.94** / 34.06 | **87.59** / 12.41 |

* **Parameter breakdown (`VGG16_GAP`)**: 14.72M in the 13 `Conv2d + BatchNorm2d` layers + 0.51M (`513,000`) in the final `Linear(512, 1000)` layer.
* **Evaluation protocol (`VGG16_GAP`)**: Checkpoint `vgg16-imagenet-epoch=277-val_loss=1.519.ckpt` evaluated on the full ILSVRC2012 validation set (50,000 images: 1,000 classes × 50 images) in FP32 on an NVIDIA GeForce GTX 1050 Ti (`Resize(256)` + `224×224` crop, ImageNet mean/std).
* **Run details**: `1-crop` (`batch_size=64`) finished in `17:43` (`val_loss=1.5466`); `10-crop` (`batch_size=4`, softmax probability average across 4 corners + center and horizontal flips) finished in `2:00:02` (`val_loss=1.4935`), gaining `+2.76 pt` Top-1 and `+2.14 pt` Top-5 over `1-crop`.
* **Reference weights**: Standard `vgg16` and `vgg16_bn` figures are from `torchvision.models` (`IMAGENET1K_V1`, 1-crop).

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
|-- src/
|   |-- __init__.py
|   |-- vgg16.py       # VGG16_GAP architecture definition
|   |-- train.py       # Pretraining script and weight export (.pth)
|   `-- eval_imagenet.py
`-- tools/
    |-- __init__.py
    |-- export_onnx.py
    `-- makept.py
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
Set up the ImageNet-1k dataset with the following structure:
```text
datasets/imagenet/
|-- train/
`-- val/
```

### 3. Training

Run pretraining / fine-tuning on ImageNet-1k (`ILSVRC2012`) from the repository root:

```bash
python -m src.train
```

`src/train.py` takes **no CLI arguments**—dataset paths, batch size, optimizer/scheduler settings, epoch count, and checkpoint paths are configured directly inside `src/train.py`. Edit those values before running if you want to adjust the schedule or hardware budget.

* **Backbone initialization & fine-tuning**: Initializes convolutional layers with `torchvision.models.VGG16_BN_Weights` and manages freezing/unfreezing via PyTorch Lightning's `BaseFinetuning` callback while training the GAP head (`AdaptiveAvgPool2d((1, 1))` + `Dropout(0.0)` + `Linear(512, 1000)`).
* **Checkpoints & resume**: `ModelCheckpoint` writes checkpoints to `checkpoints_gap/` (for example, `checkpoints_gap/vgg16-imagenet-epoch=277-val_loss=1.519.ckpt`, plus `last.ckpt` when enabled) so multi-session runs can pick up from a saved checkpoint.
* **Dataset metadata**: Reads ILSVRC2012 `.mat` metadata via `scipy.io` alongside `datasets/imagenet/train/` and `datasets/imagenet/val/`.
* **Monitoring & logging**: Displays progress with `RichProgressBar`, logs metrics via `TensorBoardLogger`, and tracks GPU memory/utilization through NVML (`nvidia-ml-py` / `pynvml`).

```bash
# Inspect training and validation curves in TensorBoard
tensorboard --logdir tb_logs_gap
```

### 4. Validation
```bash
# 1-crop evaluation (default: batch_size=64)
python -m src.eval_imagenet

# 10-crop evaluation (4 corners + center x horizontal flip, batch_size=4)
python -m src.eval_imagenet --ten-crop

# Specify custom validation directory, checkpoint, and worker count
python -m src.eval_imagenet \
  --val-dir datasets/imagenet/val \
  --ckpt checkpoints_gap/vgg16-imagenet-epoch=277-val_loss=1.519.ckpt \
  --ten-crop \
  --num-workers 2
```
### Pre-trained Weights & Dataset Notice

Neither model weights nor dataset images are distributed in this repository; only inference results are published for non-commercial research and educational purposes.

- **Pre-trained initialization**: `torchvision.models.vgg16_bn(weights=VGG16_BN_Weights.IMAGENET1K_V1)` (`DEFAULT`, checkpoint `vgg16_bn-6c64b313.pth`), distributed under the [BSD 3-Clause License](https://github.com "pytorch/vision BSD 3-Clause License")
- **Fine-tuning setup**: Replaced the original FC layers with Global Average Pooling (GAP) and fine-tuned end-to-end (including convolutional layers) on ImageNet-1K (ILSVRC2012)
- **Dataset terms**: Use of ImageNet-1K is subject to the ImageNet Terms of Access (non-commercial research and educational purposes only)

## References

* Karen Simonyan and Andrew Zisserman, *"Very Deep Convolutional Networks for Large-Scale Image Recognition,"* ICLR 2015.
* `torchvision.models.vgg16_bn` (`BSD 3-Clause License`).
