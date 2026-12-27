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
    def __init__(self, num_classes=100, learning_rate=1e-4):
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
        optimizer = torch.optim.AdamW([
            {"params": [p for n, p in self.model.named_parameters() if "fc" not in n], "lr": 2e-5},
            {"params": [p for n, p in self.model.named_parameters() if "fc" in n], "lr": 5e-5}
        ], weight_decay=0.05)

        self.plateau_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.2, patience=10
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": self.plateau_scheduler,
                "monitor": "val_loss",
                "interval": "epoch",
            }
        }


def load_official_weights_to_custom_vgg(num_classes=1000, device="cuda"):
    new_model = LitVGG16_GAP(num_classes=num_classes)
    
    # Get the original vgg16_bn (if you have a local .pth file, load it using `torch.load`)
    official = models.vgg16_bn(weights=VGG16_BN_Weights.DEFAULT)
    
    # Extract only the Conv2d and BatchNorm2d modules in sequence
    official_layers = [m for m in official.features if isinstance(m, (nn.Conv2d, nn.BatchNorm2d))]
    custom_layers = [m for m in new_model.model.modules() if isinstance(m, (nn.Conv2d, nn.BatchNorm2d))]
    
    assert len(official_layers) == len(custom_layers), "The number of layers does not match."
    
    # Copy all parameters in order
    for off_m, cus_m in zip(official_layers, custom_layers):
        cus_m.load_state_dict(off_m.state_dict())
        
    # Initialize a new FC layer
    for layer in new_model.model.fc:
        if isinstance(layer, nn.Linear):
            nn.init.kaiming_normal_(layer.weight)
            if layer.bias is not None:
                nn.init.constant_(layer.bias, 0)
                
    print("I ported the weights from the Conv/BN layer of the original vgg16_bn model to my custom class.")
    return new_model.to(device)

class ImageNetDataModule(L.LightningDataModule):
    def __init__(self, root_dir, batch_size=4, num_workers=2, samples_per_epoch=8000):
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
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)), # Zoom and Crop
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
            self.train_dataset = datasets.ImageFolder(os.path.join(self.root_dir, "train"),
                                                      transform=self.train_transform
                                                     )
            self.val_dataset = datasets.ImageFolder(os.path.join(self.root_dir, "val"),
                                                    transform=self.val_transform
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
            print("I've gone through all 1.28 million tracks once! I'm starting the next loop with a new shuffle order.")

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

class SimpleVGG16Finetuning(L.Callback):
    """
    Two-stage fine-tuning callback for VGG16_GAP
    - Epochs 0 through (unfreeze_at_epoch - 1):
        Fully freeze the Conv layers and BatchNorm, and train only the FC layers with a learning rate of warmup_fc_lr (3e-4)
    - From epoch `unfreeze_at_epoch` onward:
        Unfreeze the Conv layers and BatchNorm, reset the FC layer learning rate to `finetune_fc_lr` (5e-5), and perform full training
    """

    def __init__(
        self,
        unfreeze_at_epoch: int = 5,
        warmup_fc_lr: float = 3e-4,
        finetune_fc_lr: float = 5e-5,
        lock_bn_during_warmup: bool = True,
    ):
        super().__init__()
        self.unfreeze_at_epoch = unfreeze_at_epoch
        self.warmup_fc_lr = warmup_fc_lr
        self.finetune_fc_lr = finetune_fc_lr
        self.lock_bn_during_warmup = lock_bn_during_warmup

    def on_train_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        optimizer = trainer.optimizers[0]

        if trainer.current_epoch < self.unfreeze_at_epoch:
            # New Start or Resume During Warm-up: Freeze the Conv layer and set the FC learning rate to 3e-4
            self._set_backbone_state(pl_module, unfreeze=False)
            optimizer.param_groups[1]["lr"] = self.warmup_fc_lr
            print(
                f"Epoch {trainer.current_epoch}: We will freeze the Conv layer and begin the warm-up process."
                f"(FC lr={self.warmup_fc_lr})"
            )
        else:
            # When resuming from a checkpoint after the 5th epoch: Ensure that the Conv layer is in a decompressed state
            self._set_backbone_state(pl_module, unfreeze=True)
            print(
                f"Epoch {trainer.current_epoch}: Resume training with the data already unpacked."
            )

    def on_train_epoch_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if trainer.current_epoch < self.unfreeze_at_epoch:
            # Since Lightning calls `model.train()` at the start of every epoch,
            # During warm-up, lock BatchNorm2d to `eval()` again (to address the `batch_size=4` issue)
            if self.lock_bn_during_warmup:
                self._lock_backbone_bn(pl_module)

        elif trainer.current_epoch == self.unfreeze_at_epoch:
            # Specified epoch reached: Unpack the Conv layers and BatchNorm, and reset the FC learning rate to 5e-5
            self._set_backbone_state(pl_module, unfreeze=True)
            optimizer = trainer.optimizers[0]
            optimizer.param_groups[1]["lr"] = self.finetune_fc_lr
            print(
                f"Epoch {trainer.current_epoch}: I unfroze the Conv layer and set the "
                f"FC learning rate to {self.finetune_fc_lr}"
            )

    def _set_backbone_state(self, pl_module: L.LightningModule, unfreeze: bool) -> None:
        for name, module in pl_module.model.named_children():
            if name == "fc":
                continue

            # Enable/Disable Gradient Calculation (Weight Update)
            for param in module.parameters():
                param.requires_grad = unfreeze

            # Locking/Unlocking BatchNorm Statistics (running_mean / running_var)
            if not unfreeze and self.lock_bn_during_warmup:
                module.eval()
            else:
                module.train()

    def _lock_backbone_bn(self, pl_module: L.LightningModule) -> None:
        for name, module in pl_module.model.named_children():
            if name == "fc":
                continue
            for m in module.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Logger Settings
    logger = TensorBoardLogger("tb_logs_gap", name="vgg16_imagenet")

    dm = ImageNetDataModule(root_dir=r"C:\Datasets\ImageNet", batch_size=16, num_workers=2)

    # For the first 5 epochs, train only the fc layer; starting from the 5th epoch, unharness the Conv layer with lr=1e-4.
    finetuning_callback = SimpleVGG16Finetuning(
        unfreeze_at_epoch=5,
        warmup_fc_lr=3e-4,
        finetune_fc_lr=5e-5,
    )

    # A setting that saves the model with the lowest `val_loss` at each epoch
    checkpoint_callback = ModelCheckpoint(
        dirpath="checkpoints_gap/",
        filename="vgg16-imagenet-{epoch:02d}-{val_loss:.3f}",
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
        accumulate_grad_batches=1,
        limit_train_batches=500,
        limit_val_batches=100,
        reload_dataloaders_every_n_epochs=1,
        logger=logger,
        max_epochs=400,
        callbacks=[
            finetuning_callback,
            thermal_guard,
            checkpoint_callback,
            RichProgressBar()
        ]
    )

    # --- Automatically search for the latest checkpoint files ---
    checkpoint_dir = "checkpoints_gap/"
    last_ckpt = os.path.join(checkpoint_dir, "last.ckpt")

    if os.path.exists(last_ckpt):
        latest_checkpoint = last_ckpt
    else:
        list_of_files = glob.glob(os.path.join(checkpoint_dir, "*.ckpt"))
        latest_checkpoint = max(list_of_files, key=os.path.getmtime) if list_of_files else None

    if latest_checkpoint:
        print(f"I found the latest checkpoint.: {latest_checkpoint}")
        # When resuming, skip downloading the main character's weight data and just create an empty vessel.
        model = LitVGG16_GAP(num_classes=1000)
        trainer.fit(model, datamodule=dm, ckpt_path=latest_checkpoint)
    else:
        print("Starting a new training session (porting weights from the original vgg16_bn)）")
        model = load_official_weights_to_custom_vgg(num_classes=1000, device=device)
        trainer.fit(model, datamodule=dm)


