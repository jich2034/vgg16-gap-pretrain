"""
VGG16(GAP) -- train ImageNet-1K（ILSVRC2012）

"""

import os
import glob

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torchvision.models import VGG16_BN_Weights
from torch.utils.data import DataLoader, Subset
import lightning.pytorch as L
from lightning.pytorch import LightningModule, LightningDataModule
from lightning.pytorch.callbacks import BaseFinetuning, ModelCheckpoint, RichProgressBar
from lightning.pytorch.loggers import TensorBoardLogger
from torchmetrics import Accuracy
from src.vgg16 import VGG16_GAP

import time
import pynvml
import lightning as L
from PIL import Image

# --- GPU Temperature Monitoring + Automatic Break ---
class ThermalGuardCallback(L.Callback):
    def __init__(self, target_temp=75):
        super().__init__()
        self.target_temp = target_temp
        self.gpu_handle = None
        self.has_nvml = False

    def setup(self, trainer, pl_module, stage=None):
        """Automatically detects an NVIDIA GPU (GTX 1050 Ti) when training begins"""
        try:
            pynvml.nvmlInit()
            for i in range(pynvml.nvmlDeviceGetCount()):
                handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                name = pynvml.nvmlDeviceGetName(handle)
                if isinstance(name, bytes):
                    name = name.decode("utf-8")
                if "1050" in name or "NVIDIA" in name.upper():
                    self.gpu_handle = handle
                    self.has_nvml = True
                    print(f"Temperature-monitored GPU identified: [{i}] {name} (Target upper limit: {self.target_temp}℃)")
                    break
        except Exception as e:
            print(f"Failed to initialize GPU temperature monitoring (operating with a fixed idle period): {e}")

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        """Check the temperature immediately after the actual weight update based on gradient accumulation is complete"""
        if (batch_idx + 1) % trainer.accumulate_grad_batches != 0:
            return

        if not self.has_nvml:
            time.sleep(0.8)
            return

        temp = pynvml.nvmlDeviceGetTemperature(self.gpu_handle, pynvml.NVML_TEMPERATURE_GPU)

# When performing long-term machine learning on a GTX 1050 Ti, it's best to aim for a temperature of 75°C or lower.
#
# Temperature Range    Status/Evaluation     Recommended Action
# 65°C and above    Ideal/Safe   This temperature is safe even for continuous operation over long periods (several hours to several days).
# 75°C
#
# 76°C and above    Acceptable Range       Performance will not degrade, but if running for several days, it’s best to cool it down a bit more.
# 82°C
#
# 83°C and above    Caution Required     The default temperature limit (83°C) has been reached, and calculation speed begins to drop
# 88°C
#
# 89°C and above  Dangerous (Countermeasures Required) Countermeasures are essential due to the high risk of thermal degradation and failure
#

        # 4-Stage Brake for the 75°C Limit
        if temp < self.target_temp - 4:       # Less than 71°C: Full power operation
            sleep_sec = 0.05
        elif temp < self.target_temp:         # 71–74°C: Take a quick, light breath early on to prevent the temperature from reaching 75°C
            sleep_sec = 0.6
        elif temp < self.target_temp + 3:     # 75–77°C: Take a good break and let the temperature drop back below 75°C
            sleep_sec = 1.8
        else:                                 #  78°C or higher: Take a longer break in emergency cooling mode
            sleep_sec = 3.5

        time.sleep(sleep_sec)

        # Display the current GPU temperature and rest time on the progress bar
        pl_module.log("GPU_C", float(temp), prog_bar=True, on_step=True, on_epoch=False, logger=False)

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if batch_idx % 10 == 0 and self.has_nvml:
            temp = pynvml.nvmlDeviceGetTemperature(self.gpu_handle, pynvml.NVML_TEMPERATURE_GPU)
            if temp >= self.target_temp:
                time.sleep(1.0)

    def teardown(self, trainer, pl_module, stage=None):
        """Safely terminate monitoring when training is complete"""
        if self.has_nvml:
            pynvml.nvmlShutdown()


class LitVGG16_GAP(L.LightningModule):
    def __init__(self,
        num_classes=266,
        learning_rate=3e-4,
        weight_decay: float = 0.05,
        warmup_epochs: int = 5,
        label_smoothing: float = 0.1,
    ):
        super().__init__()
        self.save_hyperparameters() # Save hyperparameters for TensorBoard
        self.model = VGG16_GAP(num_classes=num_classes)
        self.criterion = nn.CrossEntropyLoss()
        self.train_acc_top1 = Accuracy(task="multiclass", num_classes=num_classes, top_k=1)
        self.val_acc_top1 = Accuracy(task="multiclass", num_classes=num_classes, top_k=1)
        self.val_acc_top5 = Accuracy(task="multiclass", num_classes=num_classes, top_k=5)

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        
        self.train_acc_top1(logits, y)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train_acc", self.train_acc_top1, on_step=False, on_epoch=True, prog_bar=True)
        
        opts = self.optimizers()
        current_lr = opts.param_groups[0]['lr']
        self.log("lr_unified", current_lr, on_step=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)

        # Record metrics for verification
        self.val_acc_top1(logits, y)
        self.val_acc_top5(logits, y)

        # If you set `prog_bar=True`, it will be displayed in real time in the Rich ProgressBar.
        self.log("val_loss", loss, on_epoch=True, prog_bar=True)
        self.log("val_acc", self.val_acc_top1, on_epoch=True, prog_bar=True)
        self.log("val_acc_top5", self.val_acc_top5, on_epoch=True, prog_bar=True)

    def configure_optimizers(self):
        max_epochs = self.trainer.max_epochs
        warmup_epochs = min(self.hparams.warmup_epochs, max(1, max_epochs - 1))

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
        )

        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.1,
            total_iters=warmup_epochs,
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, max_epochs - warmup_epochs),
            eta_min=1e-6,
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup, cosine],
            milestones=[warmup_epochs],
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }

def rgb_loader(path: str) -> Image.Image:
    with Image.open(path) as img:
        return img.convert("RGB")

class ImageNetDataModule(L.LightningDataModule):
    def __init__(self, root_dir, batch_size=16, num_workers=2, samples_per_epoch=8000):
        super().__init__()
        self.root_dir = root_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        # Number of images processed per epoch (batch_size=4 * limit_train_batches=2000 = 8,000 images)
        self.samples_per_epoch = samples_per_epoch
        
        self.indices = None
        self.cursor = 0  # Your current reading position

        # --- For Learning: Training the Model by “Shaking” It ---
        self.train_transform = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.2, 1.0)), # Zoom and Crop
            transforms.RandomHorizontalFlip(),                  # Mirror Image
            transforms.RandomRotation(8),  # ±8 degrees: A perfect line that preserves the horizontal and vertical alignment of man-made structures
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),  # Color Changes
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # --- For Evaluation: Measuring “True Ability” Under Consistently Identical Conditions ---
        self.val_transform = transforms.Compose([
            transforms.Resize(256),            # After resizing it to be a little larger,
            transforms.CenterCrop(224),        # Cut out the center at 224 (standard method)
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def setup(self, stage=None):
        # Skip if the dataset has already been loaded
        if not hasattr(self, "train_dataset"):
            self.train_dataset = datasets.ImageFolder(
                os.path.join(self.root_dir, "train"),
                transform=self.train_transform,
                loader=rgb_loader,
            )
            self.val_dataset = datasets.ImageFolder(
                os.path.join(self.root_dir, "val"),
                transform=self.val_transform,
                loader=rgb_loader
            )
        if self.train_dataset.class_to_idx != self.val_dataset.class_to_idx:
            raise RuntimeError(
                "train と val でクラス構成が一致していません。空フォルダがないか確認してください。"
            )
        # Generate a total of 1.28 million random permutations only on the first run
        if self.indices is None:
            g = torch.Generator()
            g.manual_seed(42)
            self.indices = torch.randperm(len(self.train_dataset), generator=g).tolist()

    def train_dataloader(self):
        total = len(self.indices)
        start = self.cursor
        end = start + self.samples_per_epoch

        if end <= total:
            epoch_indices = self.indices[start:end]
            self.cursor = end
        else:
            # Once you reach the end of the 1.28 million cards, collect the remaining ones, shuffle the deck again, and start the second round.
            remain = self.indices[start:]
            g = torch.Generator()
            self.indices = torch.randperm(total, generator=g).tolist()
            need = self.samples_per_epoch - len(remain)
            epoch_indices = remain + self.indices[:need]
            self.cursor = need
            print(f"Completed 1 full pass ({total} images). Starting next pass with a new shuffle.")

        # Pass a subset consisting of 8,000 extracted images (process in order with `shuffle=False`)
        subset = Subset(self.train_dataset, epoch_indices)
        return DataLoader(
            subset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    # Automatically saves your “current reading position” and “shuffle order” when you save a checkpoint
    def state_dict(self):
        return {
            "indices": self.indices,
            "cursor": self.cursor,
        }

    # Automatically resume from where you left off when the checkpoint restarts
    def load_state_dict(self, state_dict):
        self.indices = state_dict["indices"]
        self.cursor = state_dict["cursor"]
        print(f"DataModule restoration complete: Resuming from {self.cursor} out of a total of {len(self.indices)} items")

    def val_dataloader(self):
        # Randomly determine the order of all data using a fixed seed
        g = torch.Generator()
        g.manual_seed(42)   # In the science fiction novel *The Hitchhiker's Guide to the Galaxy*, the “Answer to the Ultimate Question of Life, the Universe, and Everything” is 42.
        indices = torch.randperm(len(self.val_dataset), generator=g).tolist()

        # Create a `Subset` sorted in that order and pass it with `shuffle=False` (the warning will disappear).
        shuffled_val_dataset = Subset(self.val_dataset, indices)

        return DataLoader(
            shuffled_val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True
        )

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    num_classes = 266
    checkpoint_dir = "checkpoints_oi266_scratch/"

    # Logger Settings
    logger = TensorBoardLogger("tb_logs_gap", name="vgg16_oi266_scratch")

    dm = ImageNetDataModule(root_dir=r"D:\py_work\openimagesv7\oi_imagefolder", batch_size=16, num_workers=2)

    # A setting that saves the model with the lowest `val_loss` at each epoch
    checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="vgg16-oi266-{epoch:02d}-{val_loss:.3f}",
        save_top_k=3,
        mode="min",
        monitor="val_loss",
        save_last=True
    )

    thermal_guard = ThermalGuardCallback(target_temp=75)

    trainer = L.Trainer(
        accelerator="gpu",
        devices=1,
        precision="16-mixed",
        accumulate_grad_batches=2,
        limit_train_batches=500,
        limit_val_batches=100,
        reload_dataloaders_every_n_epochs=1,
        logger=logger,
        max_epochs=400,
        callbacks=[
            thermal_guard,
            checkpoint_callback,
            RichProgressBar()
        ]
    )

    # --- Automatically search for the latest checkpoint files ---
    last_ckpt = os.path.join(checkpoint_dir, "last.ckpt")

    if os.path.exists(last_ckpt):
        latest_checkpoint = last_ckpt
    else:
        list_of_files = glob.glob(os.path.join(checkpoint_dir, "*.ckpt"))
        latest_checkpoint = max(list_of_files, key=os.path.getmtime) if list_of_files else None

    model = LitVGG16_GAP(num_classes=num_classes, learning_rate=2e-4)

    if latest_checkpoint:
        print(f"Resuming scratch training from: {latest_checkpoint}")
        trainer.fit(model, datamodule=dm, ckpt_path=latest_checkpoint)
    else:
        print("Starting new scratch training (weights=None, no pretrained weights).")
        trainer.fit(model, datamodule=dm)


