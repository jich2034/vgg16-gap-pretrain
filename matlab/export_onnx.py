import csv
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch

from src.vgg16 import VGG16_GAP

CKPT_PATH = Path(
    "checkpoints_oi300_scratch/vgg16_bn_gap_oi300_scratch_ep399.ckpt"
)
CLASS_INDEX_CSV = Path("data/class_index.csv")
OUT_DIR = Path("matlab")
ONNX_PATH = OUT_DIR / "vgg16_gap_oi300.onnx"
MAT_PATH = OUT_DIR / "oi300_labels.mat"

def load_model(ckpt_path: Path, num_classes: int) -> VGG16_GAP:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_state = ckpt.get("state_dict", ckpt)
    clean_state = {
        k.removeprefix("model."): v
        for k, v in raw_state.items()
        if k.startswith("model.")
    }
    model = VGG16_GAP(num_classes=num_classes)
    model.load_state_dict(clean_state, strict=True)
    return model.eval().to("cpu")

def load_labels(index_csv: Path) -> list[str]:
    with index_csv.open("r", encoding="utf-8", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["folder"])
    return [r["display_name"] for r in rows]

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    labels = load_labels(CLASS_INDEX_CSV)
    model = load_model(CKPT_PATH, num_classes=len(labels))

    dummy_input = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        model,
        dummy_input,
        str(ONNX_PATH),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )

    label_array = np.array(labels, dtype=object)
    sio.savemat(str(MAT_PATH), {"labels": label_array})

    print(f"Exported ONNX: {ONNX_PATH}")
    print(f"Exported MAT : {MAT_PATH} ({len(labels)} classes)")

if __name__ == "__main__":
    main()
