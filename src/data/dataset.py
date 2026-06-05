"""
PyTorch Dataset for EL2021 (Electroluminescence solar-cell defect dataset).

Dataset structure on disk:
    data-set/EL2021/
        trainval/
            JPEGImages/   ← 4,500 RGB JPEG, 1024×1024, grayscale content
            Annotations/  ← Pascal VOC XML, one file per image
        test/
            JPEGImages/   ← 5,474 images, no annotations
        othertypes/
            good/         ← 11,353 defect-free images (optional extra negatives)
            meterial/     ← 1,540 material-type images

Annotation format (Pascal VOC XML):
    Each <object> block has <name> (one of the 12 classes below) and <bndbox>.
    A single image can contain multiple objects, possibly of different classes.

Modes:
    'classification' — one label per image (dominant class by bbox count).
                       Returns (image_tensor, class_index).
    'detection'      — all bounding boxes for the image.
                       Returns (image_tensor, target_dict) where target_dict
                       follows the torchvision detection convention:
                         {"boxes": FloatTensor[N,4], "labels": Int64Tensor[N]}
                       Boxes are in [xmin, ymin, xmax, ymax] pixel format
                       (un-normalised, relative to the resized image).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

# ── Label taxonomy ────────────────────────────────────────────────────────────

CLASSES: list[str] = [
    "crack",
    "finger",
    "black_core",
    "thick_line",
    "star_crack",
    "corner",
    "fragment",
    "scratch",
    "horizontal_dislocation",
    "vertical_dislocation",
    "printing_error",
    "short_circuit",
]

CLASS_TO_IDX: dict[str, int] = {cls: i for i, cls in enumerate(CLASSES)}
IDX_TO_CLASS: dict[int, str] = {i: cls for cls, i in CLASS_TO_IDX.items()}

# ── Internal helpers ──────────────────────────────────────────────────────────


def _parse_xml(xml_path: Path) -> list[dict]:
    """Return a list of annotation dicts from a Pascal VOC XML file.

    Each dict: {"name": str, "xmin": int, "ymin": int, "xmax": int, "ymax": int}
    Objects whose class name is not in CLASSES are silently skipped.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    objects = []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip()
        if name not in CLASS_TO_IDX:
            continue
        bb = obj.find("bndbox")
        objects.append(
            {
                "name": name,
                "xmin": int(float(bb.find("xmin").text)),
                "ymin": int(float(bb.find("ymin").text)),
                "xmax": int(float(bb.find("xmax").text)),
                "ymax": int(float(bb.find("ymax").text)),
            }
        )
    return objects


def _dominant_class(objects: list[dict]) -> str:
    """Return the most-frequent class name; tie-break by CLASSES order."""
    counts = Counter(o["name"] for o in objects)
    return max(counts, key=lambda c: (counts[c], -CLASSES.index(c)))


def _build_manifest(
    img_dir: Path,
    ann_dir: Path,
) -> pd.DataFrame:
    """Scan XML annotations and pair them with their JPEG images.

    Returns a DataFrame with one row per image:
        xml_file, image_path, n_objects, top_label, target, objects (list[dict])
    """
    records = []
    for xml_path in sorted(ann_dir.glob("*.xml")):
        img_path = img_dir / xml_path.with_suffix(".jpg").name
        if not img_path.exists():
            continue
        objects = _parse_xml(xml_path)
        if not objects:
            continue
        top_label = _dominant_class(objects)
        records.append(
            {
                "xml_file": xml_path.name,
                "image_path": str(img_path),
                "n_objects": len(objects),
                "top_label": top_label,
                "target": CLASS_TO_IDX[top_label],
                "objects": objects,
            }
        )
    return pd.DataFrame(records)


# ── Public Dataset class ──────────────────────────────────────────────────────


class EL2021Dataset(Dataset):
    """EL2021 dataset supporting classification and detection tasks.

    Args:
        root:       Path to the ``data-set/EL2021/`` directory.
        split:      ``'trainval'`` (annotated, 4 500 images) or ``'test'``
                    (unannotated; only works with ``mode='inference'``).
        mode:       ``'classification'`` — returns ``(tensor, class_idx)``
                    ``'detection'``     — returns ``(tensor, target_dict)``
        transform:  Albumentations ``Compose`` pipeline.  If ``None`` images
                    are returned as plain ``(H, W)`` uint8 numpy arrays
                    (useful for inspection).
        frame:      Optionally pass a pre-built manifest DataFrame (e.g. a
                    train or val slice produced by ``dataloader.py``).
    """

    def __init__(
        self,
        root: str | Path,
        split: Literal["trainval", "test"] = "trainval",
        mode: Literal["classification", "detection"] = "classification",
        transform: Callable | None = None,
        frame: pd.DataFrame | None = None,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.mode = mode
        self.transform = transform

        if frame is not None:
            self.frame = frame.reset_index(drop=True)
        else:
            img_dir = self.root / split / "JPEGImages"
            ann_dir = self.root / split / "Annotations"
            if not img_dir.exists():
                raise FileNotFoundError(f"Image directory not found: {img_dir}")
            if split == "trainval" and not ann_dir.exists():
                raise FileNotFoundError(f"Annotation directory not found: {ann_dir}")
            self.frame = _build_manifest(img_dir, ann_dir)

    # ── Public properties ─────────────────────────────────────────────────────

    @property
    def class_counts(self) -> dict[str, int]:
        """Image count per dominant class (classification labels)."""
        return dict(self.frame["top_label"].value_counts())

    @property
    def class_weights(self) -> torch.Tensor:
        """Inverse-frequency weight per class; useful for ``CrossEntropyLoss``.

        Returns a 1-D tensor of length ``len(CLASSES)`` where rare classes
        receive higher weight. Weights are normalised to sum to ``len(CLASSES)``.
        """
        counts = self.frame["target"].value_counts().sort_index()
        freq = torch.zeros(len(CLASSES))
        for idx, cnt in counts.items():
            freq[idx] = cnt
        freq = freq.clamp(min=1)
        weights = 1.0 / freq
        return weights / weights.sum() * len(CLASSES)

    @property
    def sample_weights(self) -> list[float]:
        """Per-sample weight for ``WeightedRandomSampler``.

        Each sample receives the inverse frequency of its class so that
        every class is sampled roughly equally within an epoch.
        """
        class_w = self.class_weights
        return [float(class_w[t]) for t in self.frame["target"]]

    # ── Core interface ────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int):
        row = self.frame.iloc[idx]
        image = self._load_image(row["image_path"])

        if self.mode == "classification":
            return self._classification_item(image, row)
        if self.mode == "detection":
            return self._detection_item(image, row)
        raise ValueError(f"Unknown mode: {self.mode!r}")

    # ── Private loading helpers ───────────────────────────────────────────────

    def _load_image(self, path: str) -> np.ndarray:
        """Load a JPEG as a grayscale uint8 numpy array (H, W)."""
        img = Image.open(path).convert("L")
        return np.array(img, dtype=np.uint8)

    def _apply_transform(self, image: np.ndarray, boxes=None, class_labels=None):
        """Run the Albumentations pipeline and return the tensor + transformed boxes."""
        if self.transform is None:
            return image, boxes

        if boxes is not None:
            result = self.transform(
                image=image, bboxes=boxes, class_labels=class_labels
            )
            return result["image"], result["bboxes"], result.get("class_labels", [])
        result = self.transform(image=image)
        return result["image"], None

    def _classification_item(self, image: np.ndarray, row: pd.Series):
        tensor, _ = self._apply_transform(image)
        # Replicate single channel → 3 channels expected by ImageNet-pretrained models
        if isinstance(tensor, torch.Tensor) and tensor.shape[0] == 1:
            tensor = tensor.repeat(3, 1, 1)
        return tensor, int(row["target"])

    def _detection_item(self, image: np.ndarray, row: pd.Series):
        orig_h, orig_w = image.shape[:2]
        objects = row["objects"]

        raw_boxes = [
            [o["xmin"], o["ymin"], o["xmax"], o["ymax"]] for o in objects
        ]
        class_labels = [o["name"] for o in objects]

        if self.transform is not None:
            tensor, boxes_out, labels_out = self._apply_transform(
                image, raw_boxes, class_labels
            )
            # Albumentations returns boxes in the same format they were passed in;
            # re-scale from original pixel coords to post-resize pixel coords.
            if isinstance(tensor, torch.Tensor) and tensor.shape[0] == 1:
                tensor = tensor.repeat(3, 1, 1)
            if boxes_out:
                boxes_tensor = torch.tensor(boxes_out, dtype=torch.float32)
                labels_tensor = torch.tensor(
                    [CLASS_TO_IDX[lbl] for lbl in labels_out], dtype=torch.int64
                )
            else:
                boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
                labels_tensor = torch.zeros(0, dtype=torch.int64)
        else:
            # No transform — return raw pixel coords as tensors
            tensor = torch.from_numpy(image).unsqueeze(0).float()
            boxes_tensor = torch.tensor(raw_boxes, dtype=torch.float32)
            labels_tensor = torch.tensor(
                [CLASS_TO_IDX[o["name"]] for o in objects], dtype=torch.int64
            )

        target = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "image_path": row["image_path"],
            "orig_size": (orig_h, orig_w),
        }
        return tensor, target

    # ── Convenience factory methods ───────────────────────────────────────────

    @classmethod
    def from_frame(
        cls,
        frame: pd.DataFrame,
        root: str | Path,
        mode: Literal["classification", "detection"] = "classification",
        transform: Callable | None = None,
    ) -> EL2021Dataset:
        """Construct a dataset from an externally built manifest slice."""
        return cls(root=root, mode=mode, transform=transform, frame=frame)

    def build_manifest(self) -> pd.DataFrame:
        """Return a copy of the internal manifest (useful for splitting)."""
        return self.frame.copy()
