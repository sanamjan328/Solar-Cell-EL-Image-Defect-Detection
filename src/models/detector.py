"""
Ultralytics YOLO wrapper for EL2021 defect detection.

Handles VOC XML -> YOLO txt dataset preparation and training via the
Ultralytics API. Prediction and validation helpers are also provided.

CLI:
    uv run python src/models/detector.py --config configs/detection.yaml

Programmatic:
    from src.models.detector import DetectorConfig, prepare_yolo_dataset, train_detector

    cfg = DetectorConfig.from_yaml("configs/detection.yaml")
    data_yaml = prepare_yolo_dataset(cfg)
    train_detector(cfg, data_yaml)
"""

from __future__ import annotations

import argparse
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from sklearn.model_selection import train_test_split

from src.data.dataset import CLASS_TO_IDX, CLASSES

# -- Config -------------------------------------------------------------------

@dataclass
class DetectorConfig:
    # Model
    model: str = "yolo11m.pt"

    # Data preparation
    el2021_root: str = "data-set/EL2021"
    processed_dir: str = "data-set/processed/el2021_yolo_detection"
    val_size: float = 0.15
    random_state: int = 42
    force_prepare: bool = False

    # Training
    epochs: int = 100
    imgsz: int = 640
    batch: int = 8
    device: str = "mps"
    patience: int = 30

    # Augmentation (Ultralytics built-in)
    cos_lr: bool = True
    mosaic: float = 1.0
    copy_paste: float = 0.1
    mixup: float = 0.0
    flipud: float = 0.0

    # Output
    project: str = "outputs/runs"
    name: str = "el2021_detection_v2"
    exist_ok: bool = False

    @classmethod
    def from_yaml(cls, path: str | Path) -> DetectorConfig:
        with open(path) as f:
            d = yaml.safe_load(f)
        valid = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in valid})

    def to_train_kwargs(self, data_yaml: str | Path) -> dict[str, Any]:
        """Return kwargs dict suitable for ``YOLO.train(**kwargs)``."""
        return {
            "data": str(data_yaml),
            "epochs": self.epochs,
            "imgsz": self.imgsz,
            "batch": self.batch,
            "device": self.device,
            "patience": self.patience,
            "cos_lr": self.cos_lr,
            "mosaic": self.mosaic,
            "copy_paste": self.copy_paste,
            "mixup": self.mixup,
            "flipud": self.flipud,
            "project": self.project,
            "name": self.name,
            "exist_ok": self.exist_ok,
        }


# -- YOLO dataset preparation -------------------------------------------------

def prepare_yolo_dataset(cfg: DetectorConfig) -> Path:
    """Convert EL2021 VOC annotations to YOLO format.

    Idempotent: skips conversion if ``processed_dir`` already contains images
    and labels unless ``cfg.force_prepare`` is True.

    Directory layout produced:
        <processed_dir>/
            images/train/   <-- symlinked or copied JPEGs
            images/val/
            labels/train/   <-- YOLO txt label files
            labels/val/
            el2021_detection.yaml

    Returns the path to the dataset YAML consumed by Ultralytics.
    """
    processed_dir = Path(cfg.processed_dir)
    data_yaml = processed_dir / "el2021_detection.yaml"

    img_train = processed_dir / "images" / "train"
    img_val = processed_dir / "images" / "val"
    lbl_train = processed_dir / "labels" / "train"
    lbl_val = processed_dir / "labels" / "val"

    already_done = (
        data_yaml.exists()
        and img_train.exists()
        and any(img_train.iterdir())
    )
    if already_done and not cfg.force_prepare:
        n_train = len(list(img_train.glob("*.jpg")))
        n_val = len(list(img_val.glob("*.jpg")))
        print(f"[prepare] Dataset already prepared ({n_train} train / {n_val} val). Skipping.")
        return data_yaml

    # Create dirs (clear existing contents if re-preparing)
    for folder in [img_train, img_val, lbl_train, lbl_val]:
        folder.mkdir(parents=True, exist_ok=True)
        for f in folder.glob("*"):
            f.unlink()

    el_root = Path(cfg.el2021_root)
    trainval_imgs = el_root / "trainval" / "JPEGImages"
    trainval_ann = el_root / "trainval" / "Annotations"

    # Build a box manifest from all XML annotations
    records = _parse_voc_to_records(trainval_imgs, trainval_ann)

    # Stratified split by dominant class per image
    image_files = list(records.keys())
    dominant = [
        _dominant_class(records[f]) for f in image_files
    ]
    train_imgs, val_imgs = train_test_split(
        image_files,
        test_size=cfg.val_size,
        random_state=cfg.random_state,
        stratify=dominant,
    )
    train_set = set(train_imgs)

    # Write YOLO labels and copy images
    for img_file in image_files:
        src_img = trainval_imgs / img_file
        boxes = records[img_file]
        if img_file in train_set:
            dst_img = img_train / img_file
            dst_lbl = lbl_train / (Path(img_file).stem + ".txt")
        else:
            dst_img = img_val / img_file
            dst_lbl = lbl_val / (Path(img_file).stem + ".txt")

        shutil.copy2(src_img, dst_img)
        _write_yolo_label(boxes, dst_lbl)

    # Write dataset YAML
    data_yaml.write_text(
        f"path: {processed_dir.resolve()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"nc: {len(CLASSES)}\n"
        f"names: {CLASSES}\n"
    )

    n_train = len(train_imgs)
    n_val = len(val_imgs)
    print(f"[prepare] Dataset ready: {n_train} train / {n_val} val images.")
    print(f"[prepare] YAML: {data_yaml}")
    return data_yaml


def _parse_voc_to_records(
    img_dir: Path,
    ann_dir: Path,
) -> dict[str, list[dict]]:
    """Return {filename: [box_dict, ...]} for every annotated image."""
    records: dict[str, list[dict]] = {}
    for xml_path in sorted(ann_dir.glob("*.xml")):
        root = ET.parse(xml_path).getroot()
        filename = root.find("filename").text
        if not (img_dir / filename).exists():
            continue
        size = root.find("size")
        w = int(size.find("width").text)
        h = int(size.find("height").text)
        boxes = []
        for obj in root.findall("object"):
            label = obj.find("name").text.strip()
            if label not in CLASS_TO_IDX:
                continue
            bb = obj.find("bndbox")
            boxes.append({
                "class_id": CLASS_TO_IDX[label],
                "xmin": float(bb.find("xmin").text),
                "ymin": float(bb.find("ymin").text),
                "xmax": float(bb.find("xmax").text),
                "ymax": float(bb.find("ymax").text),
                "width": w,
                "height": h,
            })
        if boxes:
            records[filename] = boxes
    return records


def _dominant_class(boxes: list[dict]) -> int:
    from collections import Counter
    return Counter(b["class_id"] for b in boxes).most_common(1)[0][0]


def _write_yolo_label(boxes: list[dict], path: Path) -> None:
    """Write normalized YOLO bounding boxes to a .txt file."""
    lines = []
    for b in boxes:
        x_c = ((b["xmin"] + b["xmax"]) / 2) / b["width"]
        y_c = ((b["ymin"] + b["ymax"]) / 2) / b["height"]
        bw = (b["xmax"] - b["xmin"]) / b["width"]
        bh = (b["ymax"] - b["ymin"]) / b["height"]
        lines.append(f"{b['class_id']} {x_c:.6f} {y_c:.6f} {bw:.6f} {bh:.6f}")
    path.write_text("\n".join(lines) + "\n")


# -- Model construction -------------------------------------------------------

def build_detector(model_name: str = "yolo11m.pt"):
    """Return a YOLO model loaded from a name or checkpoint path."""
    from ultralytics import YOLO
    return YOLO(model_name)


# -- Training -----------------------------------------------------------------

def train_detector(cfg: DetectorConfig, data_yaml: Path):
    """Run Ultralytics training and return the Ultralytics Results object."""
    from ultralytics import YOLO

    Path(cfg.project).mkdir(parents=True, exist_ok=True)
    model = YOLO(cfg.model)
    results = model.train(**cfg.to_train_kwargs(data_yaml))

    run_dir = Path(cfg.project) / cfg.name
    best_weights = run_dir / "weights" / "best.pt"
    print(f"\n[train] Run dir   : {run_dir}")
    print(f"[train] Best weights: {best_weights}")
    return results


# -- Prediction ---------------------------------------------------------------

def predict(
    source: str | Path | list,
    weights: str | Path,
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 640,
    device: str = "mps",
) -> list:
    """Run inference and return Ultralytics Results list."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    return model.predict(
        source=source,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        device=device,
        agnostic_nms=True,
        verbose=False,
    )


# -- Validation ---------------------------------------------------------------

def validate(
    weights: str | Path,
    data_yaml: str | Path,
    imgsz: int = 640,
    device: str = "mps",
) -> dict[str, float]:
    """Return mAP50, mAP50-95, precision, recall from Ultralytics validation."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    metrics = model.val(data=str(data_yaml), imgsz=imgsz, device=device, verbose=False)
    return {
        "mAP50":    float(metrics.box.map50),
        "mAP50-95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall":    float(metrics.box.mr),
    }


# -- CLI ----------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Train EL defect detector (YOLO)")
    parser.add_argument("--config", required=True, help="Path to detection.yaml")
    parser.add_argument(
        "--skip-prepare", action="store_true",
        help="Skip VOC->YOLO dataset conversion (use if already prepared)"
    )
    args = parser.parse_args()

    cfg = DetectorConfig.from_yaml(args.config)
    print(f"Model  : {cfg.model}")
    print(f"Device : {cfg.device}")
    print(f"Epochs : {cfg.epochs}  batch={cfg.batch}  imgsz={cfg.imgsz}")
    print(f"Output : {cfg.project}/{cfg.name}\n")

    if args.skip_prepare:
        data_yaml = Path(cfg.processed_dir) / "el2021_detection.yaml"
        if not data_yaml.exists():
            raise FileNotFoundError(
                f"--skip-prepare set but YAML not found: {data_yaml}\n"
                "Remove the flag to run data preparation."
            )
        print(f"[prepare] Skipped. Using existing YAML: {data_yaml}")
    else:
        data_yaml = prepare_yolo_dataset(cfg)

    train_detector(cfg, data_yaml)

    # Quick validation on best weights
    best_weights = Path(cfg.project) / cfg.name / "weights" / "best.pt"
    if best_weights.exists():
        print("\n[validate] Running final validation on best.pt ...")
        metrics = validate(best_weights, data_yaml, cfg.imgsz, cfg.device)
        print(f"  mAP@50     : {metrics['mAP50']:.4f}")
        print(f"  mAP@50-95  : {metrics['mAP50-95']:.4f}")
        print(f"  Precision  : {metrics['precision']:.4f}")
        print(f"  Recall     : {metrics['recall']:.4f}")


if __name__ == "__main__":
    main()
