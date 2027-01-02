from pathlib import Path
import torch

SRC_CKPT = Path(
    "checkpoints_oi300_scratch/vgg16_bn_gap_oi300_scratch_ep399.ckpt"
)
DST_CKPT = Path("checkpoints_oi400_ft/init_from_oi300.ckpt")
OLD_CLASSES = 300
NEW_CLASSES = 400


def main() -> None:
  ckpt = torch.load(SRC_CKPT, map_location="cpu", weights_only=False)
  state = ckpt["state_dict"]

  old_w = state["model.fc.2.weight"]
  old_b = state["model.fc.2.bias"]

  torch.manual_seed(42)
  new_w = torch.empty((NEW_CLASSES, old_w.shape[1]), dtype=old_w.dtype)
  torch.nn.init.normal_(new_w, mean=0.0, std=0.01)
  new_w[:OLD_CLASSES] = old_w

  new_b = torch.zeros(NEW_CLASSES, dtype=old_b.dtype)
  new_b[:OLD_CLASSES] = old_b

  state["model.fc.2.weight"] = new_w
  state["model.fc.2.bias"] = new_b

  DST_CKPT.parent.mkdir(parents=True, exist_ok=True)
  torch.save({"state_dict": state}, DST_CKPT)
  print(
      f"Saved expanded checkpoint ({OLD_CLASSES} -> {NEW_CLASSES}): {DST_CKPT}"
  )


if __name__ == "__main__":
  main()
