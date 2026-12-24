import argparse
from collections import Counter
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from src.vgg16 import VGG16_GAP

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None


def load_vgg16_gap_from_ckpt(ckpt_path: str, device: torch.device) -> nn.Module:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_state_dict = ckpt["state_dict"]

    clean_state_dict = {
        k.replace("model.", "", 1): v
        for k, v in raw_state_dict.items()
        if k.startswith("model.")
    }

    model = VGG16_GAP(num_classes=1000)
    model.load_state_dict(clean_state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


class StackCropsNormalize:
    def __init__(
        self,
        mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
    ) -> None:
        self.normalize = transforms.Normalize(mean=mean, std=std)

    def __call__(self, crops: tuple) -> torch.Tensor:
        return torch.stack([
            self.normalize(transforms.functional.to_tensor(c)) for c in crops
        ])


def build_ilsvrc2012_val_loader(
    val_dir: str,
    batch_size: int = 64,
    num_workers: int = 4,
    resize_size: int = 256,
    crop_size: int = 224,
    ten_crop: bool = False,
) -> DataLoader:
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)

    if ten_crop:
        val_transform = transforms.Compose([
            transforms.Resize(resize_size),
            transforms.TenCrop(crop_size),
            StackCropsNormalize(mean=mean, std=std),
        ])
    else:
        val_transform = transforms.Compose([
            transforms.Resize(resize_size),
            transforms.CenterCrop(crop_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

    val_dataset = datasets.ImageFolder(root=val_dir, transform=val_transform)

    counts = Counter(val_dataset.targets)
    assert len(val_dataset.classes) == 1000, f"Expected 1000 classes, got {len(val_dataset.classes)}"
    assert len(val_dataset) == 50000, f"Expected 50000 images, got {len(val_dataset)}"
    assert set(counts.values()) == {50}, "Found class(es) without 50 images"

    return DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
    )


@torch.inference_mode()
def evaluate_ilsvrc2012(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    ten_crop: bool = False,
    log_interval: int = 50,
) -> dict[str, float]:
    model.eval()
    total_nll = 0.0
    total_top1 = 0
    total_top5 = 0
    total_samples = 0
    dataset_size = len(val_loader.dataset)
    start_time = time.perf_counter()

    iterator = (
        tqdm(
            val_loader,
            total=len(val_loader),
            desc="10-crop" if ten_crop else "1-crop",
            unit="batch",
            mininterval=1.0,
        )
        if tqdm is not None
        else val_loader
    )

    for step, (images, targets) in enumerate(iterator, start=1):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if ten_crop:
            bsz, ncrops, c, h, w = images.shape
            logits = model(images.view(bsz * ncrops, c, h, w))
            probs = F.softmax(logits, dim=1).view(bsz, ncrops, -1).mean(dim=1)
            scores = probs
            loss = F.nll_loss(probs.clamp_min(1e-12).log(), targets)
        else:
            logits = model(images)
            scores = logits
            loss = F.cross_entropy(logits, targets)

        bsz = targets.size(0)
        total_nll += loss.item() * bsz
        total_samples += bsz

        _, pred = scores.topk(5, dim=1, largest=True, sorted=True)
        correct = pred.eq(targets.view(-1, 1).expand_as(pred))
        total_top1 += correct[:, :1].sum().item()
        total_top5 += correct[:, :5].sum().item()

        top1_err = (1.0 - total_top1 / total_samples) * 100
        top5_err = (1.0 - total_top5 / total_samples) * 100

        if tqdm is not None:
            iterator.set_postfix(
                loss=f"{total_nll / total_samples:.4f}",
                err1=f"{top1_err:.2f}%",
                err5=f"{top5_err:.2f}%",
                refresh=False,
            )
        elif step == 1 or step % log_interval == 0 or total_samples == dataset_size:
            elapsed = time.perf_counter() - start_time
            eta = elapsed * (dataset_size - total_samples) / max(total_samples, 1)
            print(
                f"[{total_samples:5d}/{dataset_size}] "
                f"elapsed={elapsed/60:5.1f}m eta={eta/60:5.1f}m | "
                f"loss={total_nll / total_samples:.4f} | "
                f"err1={top1_err:.2f}% err5={top5_err:.2f}%",
                flush=True,
            )

    top1_acc = total_top1 / total_samples
    top5_acc = total_top5 / total_samples
    return {
        "val_loss": total_nll / total_samples,
        "top1_acc": top1_acc,
        "top5_acc": top5_acc,
        "top1_err": 1.0 - top1_acc,
        "top5_err": 1.0 - top5_acc,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate VGG16_GAP on the ILSVRC2012 validation set (1-crop / 10-crop)."
    )
    parser.add_argument(
        "--val-dir",
        type=str,
        default="E:/datasets/imagenet/val",
        help="Path to the ImageNet-1K val directory.",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default="checkpoints_gap/vgg16-imagenet-epoch=277-val_loss=1.519.ckpt",
        help="Path to the Lightning checkpoint (.ckpt).",
    )
    parser.add_argument(
        "--ten-crop",
        action="store_true",
        help="Run 10-crop evaluation (batch_size=4) instead of 1-crop (batch_size=64).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Number of DataLoader worker processes.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_vgg16_gap_from_ckpt(args.ckpt, device)
    bsz = 4 if args.ten_crop else 64

    val_loader = build_ilsvrc2012_val_loader(
        args.val_dir,
        batch_size=bsz,
        num_workers=args.num_workers,
        resize_size=256,
        crop_size=224,
        ten_crop=args.ten_crop,
    )

    m = evaluate_ilsvrc2012(model, val_loader, device, ten_crop=args.ten_crop)
    print(
        f"loss: {m['val_loss']:.4f} | "
        f"Top-1 acc/err: {m['top1_acc']*100:.2f}% / {m['top1_err']*100:.2f}% | "
        f"Top-5 acc/err: {m['top5_acc']*100:.2f}% / {m['top5_err']*100:.2f}%"
    )


if __name__ == "__main__":
    main()
