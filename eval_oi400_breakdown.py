import argparse
from pathlib import Path

from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from src.vgg16 import VGG16_GAP

OLD_CLASSES = 300

def rgb_loader(path: str) -> Image.Image:
    with Image.open(path) as img:
        return img.convert("RGB")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate 400-class VGG16_GAP across all, base 300, and added 100 classes."
    )
    parser.add_argument(
        "--val-dir",
        type=Path,
        default=Path("data/val"),
        help="Validation ImageFolder directory",
    )
    parser.add_argument(
        "--ckpt",
        type=Path,
        required=True,
        help="Path to best .ckpt file inside checkpoints_oi400_ft/",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()

def load_model(ckpt_path: Path, device: torch.device) -> VGG16_GAP:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    raw_state = ckpt.get("state_dict", ckpt)
    clean_state = {
        k.removeprefix("model."): v
        for k, v in raw_state.items()
        if k.startswith("model.")
    }
    num_classes = clean_state["fc.2.weight"].shape[0]
    model = VGG16_GAP(num_classes=num_classes).to(device)
    model.load_state_dict(clean_state, strict=True)
    return model.eval()

def summarize(
    name: str,
    mask: torch.Tensor,
    losses: torch.Tensor,
    top1: torch.Tensor,
    top5: torch.Tensor,
) -> None:
    count = int(mask.sum().item())
    if count == 0:
        return
    avg_loss = float(losses[mask].mean().item())
    acc1 = float(top1[mask].float().mean().item()) * 100.0
    acc5 = float(top5[mask].float().mean().item()) * 100.0
    print(
        f"{name:<18} | n={count:>5} | loss={avg_loss:.4f} | "
        f"Top-1: {acc1:6.2f}% (err {100.0 - acc1:6.2f}%) | "
        f"Top-5: {acc5:6.2f}% (err {100.0 - acc5:6.2f}%)"
    )

@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.ckpt, device)

    tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_ds = datasets.ImageFolder(args.val_dir, transform=tf, loader=rgb_loader)
    loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    all_targets: list[torch.Tensor] = []
    all_losses: list[torch.Tensor] = []
    all_top1: list[torch.Tensor] = []
    all_top5: list[torch.Tensor] = []

    for x, y in tqdm(loader, desc="eval oi400"):
        x = x.to(device, non_blocking=True)
        y_dev = y.to(device, non_blocking=True)
        logits = model(x)
        loss_vec = F.cross_entropy(logits, y_dev, reduction="none").cpu()
        pred1 = logits.argmax(dim=1).cpu()
        pred5 = logits.topk(5, dim=1).indices.cpu()

        all_targets.append(y)
        all_losses.append(loss_vec)
        all_top1.append(pred1.eq(y))
        all_top5.append(pred5.eq(y.unsqueeze(1)).any(dim=1))

    targets = torch.cat(all_targets)
    losses = torch.cat(all_losses)
    top1 = torch.cat(all_top1)
    top5 = torch.cat(all_top5)

    summarize("All (0-399)", torch.ones_like(targets, dtype=torch.bool), losses, top1, top5)
    summarize("Base (0-299)", targets < OLD_CLASSES, losses, top1, top5)
    summarize("Added (300-399)", targets >= OLD_CLASSES, losses, top1, top5)

if __name__ == "__main__":
    main()
