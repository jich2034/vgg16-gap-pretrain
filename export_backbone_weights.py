import argparse
import hashlib
from pathlib import Path

import torch

from src.vgg16 import VGG16_GAP


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a clean VGG16_GAP state_dict (.pth) from a Lightning checkpoint."
    )
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=Path(
            "checkpoints_oi300_scratch/vgg16_bn_gap_oi300_scratch_ep399.ckpt"
        ),
        help="Input Lightning checkpoint path",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("checkpoints_oi300_scratch/vgg16_gap_oi300_backbone.pth"),
        help="Output .pth file path",
    )
    parser.add_argument(
        "--include-fc",
        action="store_true",
        help="Include classifier head weights (fc.*); exports layer1-layer13 only by default",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    args = parse_args()
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    raw_state = ckpt.get("state_dict", ckpt)

    clean_state: dict[str, torch.Tensor] = {}
    for k, v in raw_state.items():
        if not k.startswith("model."):
            continue
        new_k = k.removeprefix("model.")
        if not args.include_fc and new_k.startswith("fc."):
            continue
        clean_state[new_k] = v.detach().cpu().clone()

    if not clean_state:
        raise RuntimeError("No weights found with prefix 'model.'.")

    # 書き出し前に VGG16_GAP とのキー・shape 整合を検証
    model = VGG16_GAP(num_classes=300)
    incompatible = model.load_state_dict(clean_state, strict=args.include_fc)
    if not args.include_fc:
        unexpected = incompatible.unexpected_keys
        non_fc_missing = [
            k for k in incompatible.missing_keys if not k.startswith("fc.")
        ]
        if unexpected or non_fc_missing:
            raise RuntimeError(
                f"State dict mismatch: missing={non_fc_missing}, unexpected={unexpected}"
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(clean_state, args.out)

    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(f"Saved: {args.out} ({len(clean_state)} tensors, {size_mb:.2f} MB)")
    print(f"SHA-256: {sha256_file(args.out)}")


if __name__ == "__main__":
    main()
