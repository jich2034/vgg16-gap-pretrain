# Lightweight VGG16 with Global Average Pooling (VGG16_GAP)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Lightning](https://img.shields.io/badge/PyTorch%20Lightning-2.x-792EE5?logo=lightning&logoColor=white)
![GPU](https://img.shields.io/badge/GPU-GTX%201050%20Ti%20(4GB)-76B900?logo=nvidia&logoColor=white)

A lightweight custom **VGG16** backbone replacing parameter-heavy fully connected layers with **Batch Normalization** and **Global Average Pooling (GAP)**.  
Designed as a low-VRAM feature extractor for high-resolution anomaly detection tasks on **4GB VRAM GPUs**.

## Key Features

* **Drastic Parameter Reduction**: Eliminates standard VGG16 FC layers (`4096 → 4096 → 1000`), keeping backbone memory footprint around `0.4–0.6 GB`.
* **Batch Normalization Integration**: Stabilizes intermediate feature distributions across multi-scale stages (`Stage 1: 64ch`, `Stage 2: 128ch`, `Stage 3: 256ch`).
* **Downstream-Ready**: Pretrained weights (`vgg16_gap_weights.pth`) serve directly as a frozen feature extractor for [eadflow-mvtec-ad2](https://github.com/jich2034/eadflow-mvtec-ad2).

## Directory Structure

```text
vgg16-gap-pretrain/
├── README.md
├── .gitignore
├── requirements.txt
└── src/
    ├── __init__.py
    ├── vgg16.py       # VGG16_GAP architecture definition
    └── train.py       # Pretraining script and weight export (.pth)
```

---

## Quick Start

Run all commands from the project root (vgg16-gap-pretrain/) using -m:
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run pretraining and export weights
python -m src.train
```

## Related Repository
eadflow-mvtec-ad2: Multi-scale anomaly detection pipeline utilizing this VGG16_GAP backbone.