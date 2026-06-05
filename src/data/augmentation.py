"""
Albumentations transforms for EL2021 training and validation.

All images enter as grayscale uint8 numpy arrays (H, W).
ToTensorV2 produces a (1, H, W) float32 tensor — replicate to 3 channels
inside the model (or use timm's in_chans=1) if needed.

Normalisation uses EL2021-measured per-channel statistics:
  mean=0.485, std=0.229  (ImageNet grey approximation; replace with
  per-dataset stats from notebooks/02_preprocessing.ipynb once computed).
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2

# Measured on EL2021 trainval grayscale pixels (0–1 range).
# Update after running the preprocessing notebook.
_MEAN = (0.485,)
_STD = (0.229,)


def get_train_transforms(img_size: int = 512) -> A.Compose:
    """Full augmentation pipeline for training.

    Designed for 1024×1024 grayscale EL images. The transforms are ordered so
    that CLAHE runs before geometric distortions (which can introduce border
    artefacts that CLAHE would amplify).
    """
    return A.Compose(
        [
            A.Resize(img_size, img_size),
            # Contrast enhancement — critical for low-contrast EL imagery
            A.CLAHE(clip_limit=3.0, tile_grid_size=(8, 8), p=0.8),
            # Geometry — EL cells have no inherent orientation
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            # Subtle photometric variation
            A.RandomBrightnessContrast(
                brightness_limit=0.15, contrast_limit=0.15, p=0.4
            ),
            # Sensor noise simulation
            A.GaussNoise(std_range=(0.01, 0.05), p=0.3),
            # Physical deformation: panel warping / manufacturing variation
            A.ElasticTransform(alpha=1.0, sigma=10.0, p=0.2),
            A.GridDistortion(num_steps=5, distort_limit=0.15, p=0.2),
            A.Normalize(mean=_MEAN, std=_STD),
            ToTensorV2(),
        ]
    )


def get_val_transforms(img_size: int = 512) -> A.Compose:
    """Deterministic pipeline for validation and inference.

    CLAHE is applied at p=1.0 to match the enhancement the model was trained on.
    """
    return A.Compose(
        [
            A.Resize(img_size, img_size),
            A.CLAHE(clip_limit=3.0, tile_grid_size=(8, 8), p=1.0),
            A.Normalize(mean=_MEAN, std=_STD),
            ToTensorV2(),
        ]
    )


def get_detection_transforms(img_size: int = 640) -> A.Compose:
    """Augmentation for detection training (bounding-box-aware).

    Uses A.Compose with bbox_params so that boxes are transformed together
    with the image. Ultralytics YOLO has its own augmentation pipeline, so
    this is only needed when training custom detectors outside Ultralytics.
    """
    return A.Compose(
        [
            A.Resize(img_size, img_size),
            A.CLAHE(clip_limit=3.0, tile_grid_size=(8, 8), p=0.8),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.RandomBrightnessContrast(
                brightness_limit=0.15, contrast_limit=0.15, p=0.4
            ),
            A.GaussNoise(std_range=(0.01, 0.05), p=0.3),
            A.Normalize(mean=_MEAN, std=_STD),
            ToTensorV2(),
        ],
        bbox_params=A.BboxParams(
            format="pascal_voc",
            label_fields=["class_labels"],
            min_area=16,        # drop boxes smaller than 4×4 px after transform
            min_visibility=0.3, # drop boxes with <30% of original area visible
        ),
    )
