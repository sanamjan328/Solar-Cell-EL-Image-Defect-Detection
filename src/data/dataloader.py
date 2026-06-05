"""
DataLoader factory for EL2021 with stratified train/val splits.

Usage — classification:
    train_loader, val_loader, meta = make_classification_loaders(
        el2021_root="data-set/EL2021",
        img_size=512,
        batch_size=32,
    )
    # meta contains: class_weights (for loss), class_counts, split sizes

Usage — detection (custom detector, not Ultralytics):
    train_loader, val_loader, meta = make_detection_loaders(
        el2021_root="data-set/EL2021",
        img_size=640,
        batch_size=8,
    )

Notes:
  - Training uses WeightedRandomSampler so every class is seen roughly equally
    within an epoch, compensating for the finger (1506) vs scratch (3) skew.
  - DataLoader is created with pin_memory=False — required on Apple MPS.
  - num_workers defaults to 0 (avoids fork-safety issues on macOS with MPS);
    set to 2–4 if you are not using MPS.
"""

from __future__ import annotations

from pathlib import Path

import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, WeightedRandomSampler

from .augmentation import (
    get_detection_transforms,
    get_train_transforms,
    get_val_transforms,
)
from .dataset import CLASSES, EL2021Dataset


def _make_split(
    el2021_root: Path,
    val_size: float = 0.15,
    random_state: int = 42,
):
    """Build a stratified train/val manifest split from EL2021 trainval.

    Returns:
        train_frame, val_frame — pandas DataFrames with manifest columns.
    """
    full_ds = EL2021Dataset(root=el2021_root, split="trainval")
    manifest = full_ds.build_manifest()

    train_frame, val_frame = train_test_split(
        manifest,
        test_size=val_size,
        random_state=random_state,
        stratify=manifest["target"],
    )
    return train_frame.reset_index(drop=True), val_frame.reset_index(drop=True)


def make_classification_loaders(
    el2021_root: str | Path = "data-set/EL2021",
    img_size: int = 512,
    batch_size: int = 32,
    val_size: float = 0.15,
    num_workers: int = 0,
    random_state: int = 42,
) -> tuple[DataLoader, DataLoader, dict]:
    """Return (train_loader, val_loader, meta) for 12-class classification.

    ``meta`` keys:
        class_weights   — FloatTensor[12], pass to CrossEntropyLoss(weight=...)
        class_counts    — dict {class_name: count} from training split
        train_size      — int
        val_size        — int
        classes         — list[str]
    """
    el2021_root = Path(el2021_root)
    train_frame, val_frame = _make_split(el2021_root, val_size, random_state)

    train_ds = EL2021Dataset.from_frame(
        frame=train_frame,
        root=el2021_root,
        mode="classification",
        transform=get_train_transforms(img_size),
    )
    val_ds = EL2021Dataset.from_frame(
        frame=val_frame,
        root=el2021_root,
        mode="classification",
        transform=get_val_transforms(img_size),
    )

    # WeightedRandomSampler balances class frequency within each epoch
    sample_weights = train_ds.sample_weights
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=False,  # required on MPS
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=False,
    )

    meta = {
        "class_weights": train_ds.class_weights,
        "class_counts": train_ds.class_counts,
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "classes": CLASSES,
    }
    return train_loader, val_loader, meta


def make_detection_loaders(
    el2021_root: str | Path = "data-set/EL2021",
    img_size: int = 640,
    batch_size: int = 8,
    val_size: float = 0.15,
    num_workers: int = 0,
    random_state: int = 42,
) -> tuple[DataLoader, DataLoader, dict]:
    """Return (train_loader, val_loader, meta) for detection (non-Ultralytics).

    Uses a custom collate function that stacks images into a batch tensor
    while keeping target dicts in a list (required because each image can
    have a different number of boxes).

    Note: when training with Ultralytics YOLO, use the Ultralytics DataLoader
    via ``configs/detection.yaml`` instead of this factory.
    """
    el2021_root = Path(el2021_root)
    train_frame, val_frame = _make_split(el2021_root, val_size, random_state)

    train_ds = EL2021Dataset.from_frame(
        frame=train_frame,
        root=el2021_root,
        mode="detection",
        transform=get_detection_transforms(img_size),
    )
    val_ds = EL2021Dataset.from_frame(
        frame=val_frame,
        root=el2021_root,
        mode="detection",
        transform=get_val_transforms(img_size),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
        collate_fn=_detection_collate,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        collate_fn=_detection_collate,
        drop_last=False,
    )

    meta = {
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "classes": CLASSES,
    }
    return train_loader, val_loader, meta


def _detection_collate(
    batch: list[tuple[torch.Tensor, dict]],
) -> tuple[torch.Tensor, list[dict]]:
    """Stack images; keep per-image target dicts in a list."""
    images, targets = zip(*batch)
    return torch.stack(images, dim=0), list(targets)


def compute_class_weights(
    el2021_root: str | Path = "data-set/EL2021",
) -> torch.Tensor:
    """Compute inverse-frequency class weights from the full trainval split.

    Convenience function — call this once and pass the result to your loss:
        criterion = nn.CrossEntropyLoss(weight=compute_class_weights(...).to(device))
    """
    ds = EL2021Dataset(root=Path(el2021_root), split="trainval")
    return ds.class_weights
