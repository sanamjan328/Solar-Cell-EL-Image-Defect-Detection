"""
12-class EL defect classifier built on a timm backbone.

Training strategy (two-phase fine-tuning):
  Phase 1 -- warmup_epochs: backbone frozen, only the classifier head is updated.
  Phase 2 -- remaining epochs: full model unfrozen; backbone LR = lr * backbone_lr_scale,
             head LR = lr, cosine schedule down to min_lr.

CLI:
    uv run python src/models/classifier.py --config configs/classification.yaml

Programmatic:
    from src.models.classifier import ClassifierConfig, build_classifier, train

    cfg = ClassifierConfig.from_yaml("configs/classification.yaml")
    train_loader, val_loader, meta = make_classification_loaders(
        cfg.el2021_root, cfg.img_size, cfg.batch_size,
        cfg.val_size, cfg.num_workers, cfg.random_state,
    )
    best_ckpt = train(cfg, train_loader, val_loader, meta)
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import timm
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from src.data.dataset import IDX_TO_CLASS

# -- Config -------------------------------------------------------------------

@dataclass
class ClassifierConfig:
    # Architecture
    arch: str = "efficientnet_b4"
    pretrained: bool = True
    num_classes: int = 12
    img_size: int = 512
    dropout: float = 0.3

    # Data
    el2021_root: str = "data-set/EL2021"
    val_size: float = 0.15
    random_state: int = 42
    num_workers: int = 0

    # Training
    epochs: int = 50
    batch_size: int = 32

    # Optimiser
    lr: float = 5e-4
    weight_decay: float = 1e-4

    # Two-phase fine-tuning
    warmup_epochs: int = 3
    backbone_lr_scale: float = 0.1

    # LR schedule (cosine, phase 2 only)
    min_lr: float = 1e-6

    # Loss
    use_class_weights: bool = True
    label_smoothing: float = 0.1

    # Output
    output_dir: str = "outputs/models"
    run_name: str = "classification_efficientnet_b4"

    # Internal -- populated at runtime
    device: torch.device = field(default_factory=lambda: torch.device("cpu"), repr=False)

    def __post_init__(self) -> None:
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    @classmethod
    def from_yaml(cls, path: str | Path) -> ClassifierConfig:
        with open(path) as f:
            d = yaml.safe_load(f)
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in valid})

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if k != "device"}


# -- Model construction -------------------------------------------------------

def build_classifier(cfg: ClassifierConfig) -> nn.Module:
    """Create a timm model with a fresh num_classes head."""
    return timm.create_model(
        cfg.arch,
        pretrained=cfg.pretrained,
        num_classes=cfg.num_classes,
        drop_rate=cfg.dropout,
    ).to(cfg.device)


def _freeze_backbone(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = False
    for param in model.get_classifier().parameters():
        param.requires_grad = True


def _unfreeze_all(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = True


# -- Training helpers ---------------------------------------------------------

def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float, list[int], list[int]]:
    """One forward pass over loader. optimizer=None means inference mode."""
    training = optimizer is not None
    model.train(training)

    total_loss, all_preds, all_targets = 0.0, [], []
    use_amp = device.type == "mps"

    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            if use_amp:
                with torch.autocast(device_type="mps", dtype=torch.bfloat16):
                    logits = model(images)
                    loss = criterion(logits, targets)
            else:
                logits = model(images)
                loss = criterion(logits, targets)

        if training:
            loss.backward()
            optimizer.step()

        preds = logits.detach().argmax(dim=1).cpu().tolist()
        all_preds.extend(preds)
        all_targets.extend(targets.cpu().tolist())
        total_loss += loss.item() * images.size(0)

    avg_loss = total_loss / len(loader.dataset)  # type: ignore[arg-type]
    macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    return avg_loss, macro_f1, all_targets, all_preds


# -- Evaluation ---------------------------------------------------------------

def run_evaluation(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    verbose: bool = True,
) -> dict[str, Any]:
    """Return macro F1, per-class report, and confusion matrix."""
    criterion = nn.CrossEntropyLoss()
    loss, macro_f1, y_true, y_pred = _run_epoch(model, loader, criterion, device)

    present = sorted(set(y_true) | set(y_pred))
    names = [IDX_TO_CLASS[i] for i in present]
    report = classification_report(
        y_true, y_pred, labels=present, target_names=names, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=present)

    if verbose:
        print(f"\nVal loss: {loss:.4f}  |  Macro F1: {macro_f1:.4f}")
        print(report)

    return {
        "loss": loss,
        "macro_f1": macro_f1,
        "y_true": y_true,
        "y_pred": y_pred,
        "report": report,
        "confusion_matrix": cm,
        "class_names": names,
    }


# -- Main training loop -------------------------------------------------------

def train(
    cfg: ClassifierConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    meta: dict,
) -> Path:
    """Train and return the path of the best checkpoint (by val macro F1).

    Saves:
      <output_dir>/<run_name>.pt            -- best checkpoint
      <output_dir>/<run_name>_history.csv   -- per-epoch metrics
    """
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = output_dir / f"{cfg.run_name}.pt"
    history_path = output_dir / f"{cfg.run_name}_history.csv"

    model = build_classifier(cfg)
    class_weights = (
        meta["class_weights"].to(cfg.device) if cfg.use_class_weights else None
    )
    criterion = nn.CrossEntropyLoss(
        weight=class_weights, label_smoothing=cfg.label_smoothing
    )

    # -- Phase 1: head-only warmup --------------------------------------------
    print(f"\n[Phase 1] Backbone frozen -- head warmup for {cfg.warmup_epochs} epoch(s)")
    _freeze_backbone(model)
    head_params = [p for p in model.parameters() if p.requires_grad]
    optimizer: torch.optim.Optimizer = torch.optim.AdamW(
        head_params, lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    best_val_f1 = -1.0
    history: list[dict] = []

    for epoch in range(1, cfg.warmup_epochs + 1):
        tr_loss, tr_f1, _, _ = _run_epoch(model, train_loader, criterion, cfg.device, optimizer)
        vl_loss, vl_f1, _, _ = _run_epoch(model, val_loader, criterion, cfg.device)
        history.append({"epoch": epoch, "phase": 1, "train_loss": tr_loss,
                        "train_f1": tr_f1, "val_loss": vl_loss, "val_f1": vl_f1, "lr": cfg.lr})
        print(f"  Ep {epoch:03d} | train_loss={tr_loss:.4f} train_f1={tr_f1:.4f}"
              f" | val_loss={vl_loss:.4f} val_f1={vl_f1:.4f}")
        if vl_f1 > best_val_f1:
            best_val_f1 = vl_f1
            _save_checkpoint(model, optimizer, None, epoch, vl_f1, vl_loss, cfg, best_ckpt_path)

    # -- Phase 2: full fine-tuning --------------------------------------------
    remaining = cfg.epochs - cfg.warmup_epochs
    print(f"\n[Phase 2] All layers unfrozen -- fine-tuning for {remaining} epoch(s)")
    _unfreeze_all(model)

    head_prefix = next(
        name for name, mod in model.named_modules() if mod is model.get_classifier()
    )
    backbone_p = [p for n, p in model.named_parameters() if not n.startswith(head_prefix)]
    head_p2 = list(model.get_classifier().parameters())

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_p, "lr": cfg.lr * cfg.backbone_lr_scale},
            {"params": head_p2,   "lr": cfg.lr},
        ],
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(remaining, 1), eta_min=cfg.min_lr
    )

    for epoch in range(cfg.warmup_epochs + 1, cfg.epochs + 1):
        tr_loss, tr_f1, _, _ = _run_epoch(model, train_loader, criterion, cfg.device, optimizer)
        vl_loss, vl_f1, _, _ = _run_epoch(model, val_loader, criterion, cfg.device)
        scheduler.step()
        current_lr = scheduler.get_last_lr()[1]  # head LR (param group 1)

        history.append({"epoch": epoch, "phase": 2, "train_loss": tr_loss,
                        "train_f1": tr_f1, "val_loss": vl_loss, "val_f1": vl_f1, "lr": current_lr})
        improved = vl_f1 > best_val_f1
        marker = " *" if improved else ""
        print(f"  Ep {epoch:03d} | train_loss={tr_loss:.4f} train_f1={tr_f1:.4f}"
              f" | val_loss={vl_loss:.4f} val_f1={vl_f1:.4f}  lr={current_lr:.2e}{marker}")
        if improved:
            best_val_f1 = vl_f1
            _save_checkpoint(model, optimizer, scheduler, epoch, vl_f1, vl_loss, cfg, best_ckpt_path)

    _write_history(history, history_path)

    print(f"\n{'='*60}")
    print(f"  Best val macro F1 : {best_val_f1:.4f}")
    print(f"  Checkpoint        : {best_ckpt_path}")
    print(f"  History           : {history_path}")
    print(f"{'='*60}\n")
    return best_ckpt_path


# -- Checkpoint helpers -------------------------------------------------------

def _save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    epoch: int,
    val_f1: float,
    val_loss: float,
    cfg: ClassifierConfig,
    path: Path,
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "arch": cfg.arch,
            "num_classes": cfg.num_classes,
            "val_f1": val_f1,
            "val_loss": val_loss,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
            "config": cfg.to_dict(),
        },
        path,
    )


def _write_history(history: list[dict], path: Path) -> None:
    if not history:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


# -- Load for inference -------------------------------------------------------

def load_classifier(
    checkpoint_path: str | Path,
    device: torch.device | None = None,
    *,
    arch: str | None = None,
    num_classes: int = 12,
) -> tuple[nn.Module, dict]:
    """Load a checkpoint and return (model_in_eval_mode, config_dict).

    Handles two formats:
      - New format (saved by this module): dict with 'arch', 'model_state_dict', ...
      - Legacy format (saved by notebooks): raw OrderedDict (state dict only).
        Requires ``arch`` kwarg to know which architecture to reconstruct.
    """
    if device is None:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Detect legacy raw state dict (all keys are parameter tensor names)
    if isinstance(ckpt, dict) and "arch" not in ckpt:
        if arch is None:
            # Infer from filename heuristic: ..._efficientnet_b0.pt -> efficientnet_b0
            stem = Path(checkpoint_path).stem
            parts = stem.split("_")
            # Walk from the end to find a valid timm arch name
            for i in range(len(parts), 0, -1):
                candidate = "_".join(parts[-i:])
                try:
                    timm.create_model(candidate, pretrained=False)
                    arch = candidate
                    break
                except RuntimeError:
                    continue
        if arch is None:
            raise ValueError(
                "Cannot determine arch from checkpoint. Pass arch= explicitly. "
                "e.g. load_classifier(path, arch='efficientnet_b0')"
            )
        model = timm.create_model(arch, pretrained=False, num_classes=num_classes)
        model.load_state_dict(ckpt)
        meta: dict = {"arch": arch, "num_classes": num_classes}
    else:
        model = timm.create_model(
            ckpt["arch"], pretrained=False, num_classes=ckpt["num_classes"]
        )
        model.load_state_dict(ckpt["model_state_dict"])
        meta = ckpt.get("config", {})

    model.to(device)
    model.eval()
    return model, meta


# -- CLI ----------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Train EL defect classifier")
    parser.add_argument("--config", required=True, help="Path to classification.yaml")
    args = parser.parse_args()

    cfg = ClassifierConfig.from_yaml(args.config)
    print(f"Device : {cfg.device}")
    print(f"Arch   : {cfg.arch}")
    print(f"Epochs : {cfg.epochs}  (warmup={cfg.warmup_epochs})")

    from src.data.dataloader import make_classification_loaders  # noqa: PLC0415

    train_loader, val_loader, meta = make_classification_loaders(
        el2021_root=cfg.el2021_root,
        img_size=cfg.img_size,
        batch_size=cfg.batch_size,
        val_size=cfg.val_size,
        num_workers=cfg.num_workers,
        random_state=cfg.random_state,
    )
    print(f"Train: {meta['train_size']}  Val: {meta['val_size']}\n")

    best_ckpt = train(cfg, train_loader, val_loader, meta)

    # Final evaluation on best checkpoint
    print("[Final evaluation on best checkpoint]")
    best_model, _ = load_classifier(best_ckpt, cfg.device)

    from torch.utils.data import DataLoader as DL  # noqa: PLC0415

    from src.data.augmentation import get_val_transforms  # noqa: PLC0415
    from src.data.dataloader import _make_split  # noqa: PLC0415
    from src.data.dataset import EL2021Dataset  # noqa: PLC0415

    _, val_frame = _make_split(Path(cfg.el2021_root), cfg.val_size, cfg.random_state)
    val_ds = EL2021Dataset.from_frame(
        val_frame, cfg.el2021_root, "classification", get_val_transforms(cfg.img_size)
    )
    final_val_loader = DL(
        val_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=False,
    )
    run_evaluation(best_model, final_val_loader, cfg.device)


if __name__ == "__main__":
    main()
