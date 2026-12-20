#!/usr/bin/env python3
"""
Train/Fine-tune deepfake detection model on Kaggle Deepfake-and-Real-Images dataset.
Supports: efficientnet_b0, efficientnet_b4, efficientnet_b7, resnet50, vit_b_16, convnext_small.

Key fixes over legacy script:
- Shuffled, reproducible stratified sampling (never slices first N sorted filenames)
- Supports .jpg, .jpeg, .png, .webp
- Realistic deepfake augmentations (JPEG recompression, blur, flip, crop, color jitter)
- Classifier dropout + label smoothing + AdamW + cosine schedule with backbone warmup
- Early stopping + automatic reload of best checkpoint before final Test evaluation
- Saves complete metrics JSON (accuracy, real/fake acc, precision, recall, F1, ROC-AUC, confusion matrix, args)
"""

import argparse
import io
import json
import os
import random
import warnings
from pathlib import Path
from typing import List, Optional, Tuple

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image, ImageFilter
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import (
    ConvNeXt_Small_Weights,
    EfficientNet_B0_Weights,
    EfficientNet_B4_Weights,
    EfficientNet_B7_Weights,
    ResNet50_Weights,
    ViT_B_16_Weights,
    convnext_small,
    efficientnet_b0,
    efficientnet_b4,
    efficientnet_b7,
    resnet50,
    vit_b_16,
)
from tqdm import tqdm

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class RandomJPEGCompression:
    """Simulate social-media / web JPEG recompression artifacts."""

    def __init__(self, p: float = 0.5, quality_range: Tuple[int, int] = (45, 95)):
        self.p = p
        self.quality_range = quality_range

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        buf = io.BytesIO()
        quality = random.randint(*self.quality_range)
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class RandomGaussianBlur:
    def __init__(self, p: float = 0.2, radius_range: Tuple[float, float] = (0.3, 1.5)):
        self.p = p
        self.radius_range = radius_range

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        return img.filter(ImageFilter.GaussianBlur(radius=random.uniform(*self.radius_range)))


class DeepfakeDataset(Dataset):
    """PyTorch Dataset for Kaggle Deepfake-and-Real-Images (0 = Real, 1 = Fake)."""

    def __init__(
        self,
        root_dir: str,
        split: str = "Train",
        transform=None,
        max_samples_per_class: Optional[int] = None,
        seed: int = 42,
    ):
        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform
        self.max_samples_per_class = max_samples_per_class
        self.seed = seed
        self.samples: List[Tuple[str, int]] = []
        self._load_samples()

    def _list_images(self, folder: Path) -> List[Path]:
        if not folder.exists():
            return []
        files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]
        files.sort()
        return files

    def _load_samples(self):
        split_dir = self.root_dir / self.split
        real_files = self._list_images(split_dir / "Real")
        fake_files = self._list_images(split_dir / "Fake")

        rng = random.Random(f"{self.seed}_{self.split}")
        rng.shuffle(real_files)
        rng.shuffle(fake_files)

        if self.max_samples_per_class:
            real_files = real_files[: self.max_samples_per_class]
            fake_files = fake_files[: self.max_samples_per_class]

        self.samples = [(str(f), 0) for f in real_files] + [(str(f), 1) for f in fake_files]
        rng.shuffle(self.samples)
        print(f"Loaded {len(real_files)} real + {len(fake_files)} fake = {len(self.samples)} total for {self.split}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def get_model(model_name: str, num_classes: int = 2, pretrained: bool = True, dropout: float = 0.3):
    """Build classifier backbone with regularized binary head."""
    if model_name == "efficientnet_b0":
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = efficientnet_b0(weights=weights)
        in_f = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, num_classes))
    elif model_name == "efficientnet_b4":
        weights = EfficientNet_B4_Weights.DEFAULT if pretrained else None
        model = efficientnet_b4(weights=weights)
        in_f = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, num_classes))
    elif model_name == "efficientnet_b7":
        weights = EfficientNet_B7_Weights.DEFAULT if pretrained else None
        model = efficientnet_b7(weights=weights)
        in_f = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, num_classes))
    elif model_name == "resnet50":
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        model = resnet50(weights=weights)
        in_f = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, num_classes))
    elif model_name == "vit_b_16":
        weights = ViT_B_16_Weights.DEFAULT if pretrained else None
        model = vit_b_16(weights=weights)
        in_f = model.heads.head.in_features
        model.heads.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, num_classes))
    elif model_name == "convnext_small":
        weights = ConvNeXt_Small_Weights.DEFAULT if pretrained else None
        model = convnext_small(weights=weights)
        in_f = model.classifier[2].in_features
        model.classifier[2] = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, num_classes))
    else:
        raise ValueError(
            f"Unknown model: {model_name}. Choose from: "
            "efficientnet_b0, efficientnet_b4, efficientnet_b7, resnet50, vit_b_16, convnext_small"
        )
    return model


def set_backbone_trainable(model: nn.Module, model_name: str, trainable: bool):
    """Freeze/unfreeze backbone while always keeping the classifier head trainable."""
    head_keywords = ("classifier", "fc", "heads")
    for name, param in model.named_parameters():
        is_head = any(name.startswith(k) for k in head_keywords)
        param.requires_grad = True if is_head else trainable


def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch, total_epochs, scaler=None):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    use_amp = scaler is not None and device.type == "cuda"

    pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{total_epochs} [Train]")
    for images, labels in pbar:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            with torch.amp.autocast("cuda"):
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        pbar.set_postfix(loss=f"{running_loss / (pbar.n + 1):.4f}", acc=f"{100.0 * correct / max(1, total):.2f}%")

    return running_loss / max(1, len(dataloader)), 100.0 * correct / max(1, total)


def evaluate(model, dataloader, criterion, device, desc="[Val]"):
    model.eval()
    running_loss = 0.0
    all_preds, all_labels, all_fake_probs = [], [], []

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc=desc):
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            probs = torch.softmax(outputs, dim=-1)[:, 1]
            _, predicted = outputs.max(1)

            running_loss += loss.item()
            all_preds.extend(predicted.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
            all_fake_probs.extend(probs.cpu().numpy().tolist())

    acc = 100.0 * accuracy_score(all_labels, all_preds)
    auc = roc_auc_score(all_labels, all_fake_probs) if len(set(all_labels)) > 1 else 0.0
    return running_loss / max(1, len(dataloader)), acc, auc, all_preds, all_labels, all_fake_probs


def main():
    parser = argparse.ArgumentParser(description="Train Deepfake Detection Model")
    parser.add_argument("--data-dir", type=str, default="datasets/kaggle_deepfake_real/Dataset")
    parser.add_argument(
        "--model",
        type=str,
        default="efficientnet_b0",
        choices=["efficientnet_b0", "efficientnet_b4", "efficientnet_b7", "resnet50", "vit_b_16", "convnext_small"],
    )
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--freeze-epochs", type=int, default=1, help="Warmup epochs training only the classifier head")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--patience", type=int, default=4, help="Early stopping patience on val AUC")
    parser.add_argument("--max-samples", type=int, default=None, help="Max shuffled samples per class")
    parser.add_argument("--num-workers", type=int, default=4 if os.name != "nt" else 0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", type=str, default="checkpoints")
    parser.add_argument("--quick", action="store_true", help="Quick smoke test with 1000 shuffled samples/class")
    args = parser.parse_args()

    if args.quick:
        args.max_samples = 1000

    set_seed(args.seed)
    device = torch.device(args.device)
    print(f"Device: {device} | Model: {args.model} | Epochs: {args.epochs} | Max/class: {args.max_samples}")

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(args.img_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.02),
        RandomJPEGCompression(p=0.4, quality_range=(45, 95)),
        RandomGaussianBlur(p=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
      