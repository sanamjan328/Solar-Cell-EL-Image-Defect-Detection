# 🌞 Solar Cell EL Image Defect Detection — Full-Stack AI Portfolio Project Plan

> **Dataset:** PVEL-AD (Photovoltaic EL imagery)
> **Hardware:** MacBook M5, 16GB RAM
> **Language:** Python
> **Last Updated:** 2026-05-26

---

## 📌 Project Overview

Build a production-grade AI pipeline that ingests Electroluminescence (EL) solar cell images and delivers:
- **12-class defect classification**
- **Object detection** (locating exact broken/defective areas)
- **Contour extraction** of defect boundaries
- **Distance measurement** between defects and cell edges
- **Automated inspection report** export (PDF/HTML)
- **Interactive dashboard** for visualization

---

## 🗂️ Project Structure

```
solar-el-defect/
├── data/
│   ├── raw/                    # Original PVEL-AD images
│   ├── processed/              # Preprocessed, augmented
│   └── annotations/            # COCO/YOLO format labels
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_classification.ipynb
│   ├── 04_detection.ipynb
│   ├── 05_contour_distance.ipynb
│   └── 06_report_generation.ipynb
├── src/
│   ├── data/
│   │   ├── dataset.py
│   │   ├── augmentation.py
│   │   └── dataloader.py
│   ├── models/
│   │   ├── classifier.py
│   │   ├── detector.py
│   │   └── contour.py
│   ├── analysis/
│   │   ├── contour_extractor.py
│   │   └── distance_measure.py
│   ├── report/
│   │   ├── generator.py
│   │   └── templates/
│   └── dashboard/
│       ├── app.py
│       └── components/
├── configs/
│   ├── classification.yaml
│   ├── detection.yaml
│   └── dashboard.yaml
├── outputs/
│   ├── models/
│   ├── reports/
│   └── visualizations/
├── tests/
├── requirements.txt
└── README.md
```

---

## 🔬 Phase 1 — Data Analysis & Preparation (Week 1–2)

### 1.1 Exploratory Data Analysis (EDA)

**Goal:** Deeply understand PVEL-AD structure before modeling.

**Techniques:**
- Class distribution analysis (imbalance detection across 12 labels)
- Image statistics: mean, std, histogram per class
- t-SNE / UMAP embedding of raw pixel features to visualize class separability
- Duplicate/near-duplicate detection with perceptual hashing (`imagehash`)
- Inter-class visual similarity matrix

**Tools:**
```python
# Core EDA stack
pandas, numpy, matplotlib, seaborn
scikit-learn (t-SNE, PCA)
umap-learn
imagehash
opencv-python
albumentations
```

**Key Outputs:**
- Class imbalance report
- Visual cluster map (t-SNE/UMAP)
- Dataset quality report (corrupted, low-contrast images)

---

### 1.2 Preprocessing Pipeline

**Techniques:**
- **Contrast Enhancement:** CLAHE (Contrast Limited Adaptive Histogram Equalization) — critical for EL images which are grayscale and often low-contrast
- **Noise Reduction:** Gaussian blur + Non-local means denoising
- **Normalization:** Per-channel ImageNet stats or EL-specific mean/std
- **Resize Strategy:** Maintain aspect ratio, pad to square (e.g., 512×512)
- **Train/Val/Test Split:** Stratified 70/15/15 with class-balanced sampling

**Augmentation Strategy (M5 MPS-optimized):**
```python
import albumentations as A

train_transform = A.Compose([
    A.RandomRotate90(p=0.5),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.3),
    A.GaussNoise(p=0.2),
    A.ElasticTransform(p=0.2),          # Simulate panel warping
    A.GridDistortion(p=0.2),             # Simulate manufacturing defects
    A.CLAHE(clip_limit=4.0, p=0.5),
])
```

---

### 1.3 Annotation Format Conversion

Convert PVEL-AD annotations → dual formats:
- **COCO JSON** for detection/segmentation models
- **YOLO TXT** for YOLO-family models
- **CSV** for classification baseline

```python
# Tool: FiftyOne for annotation visualization & management
import fiftyone as fo
dataset = fo.Dataset.from_dir(
    dataset_type=fo.types.COCODetectionDataset,
    data_path="data/raw/",
    labels_path="data/annotations/coco.json"
)
```

---

## 🧠 Phase 2 — Classification (Week 3–4)

### 2.1 Baseline Models

| Model | Architecture | Rationale |
|---|---|---|
| ResNet-50 | CNN | Strong baseline, well-understood |
| EfficientNet-B4 | CNN | Best accuracy/param trade-off |
| ViT-B/16 | Transformer | Global attention captures cell-wide patterns |
| ConvNeXt-Small | Hybrid | Modern CNN, M5 MPS compatible |
| **DINOv2-ViT-S** | SSL Transformer | **Recommended** — self-supervised, excellent few-shot |

### 2.2 Training Strategy

**Framework:** PyTorch + Apple MPS (Metal Performance Shaders)

```python
# M5 MPS acceleration
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Use bfloat16 for M5 efficiency
model = model.to(device)
scaler = torch.cuda.amp.GradScaler()  # Use MPS equivalent
```

**Techniques:**
- **Transfer Learning:** ImageNet → EL domain fine-tuning
- **Cosine Annealing LR** with warm restarts
- **Label Smoothing** (handle class ambiguity)
- **Mixup / CutMix** augmentation
- **Class-Weighted Loss** for imbalance correction
- **Focal Loss** for hard negative mining

**Hyperparameter Search:**
```python
# Optuna for efficient HPO on 16GB RAM
import optuna

def objective(trial):
    lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    dropout = trial.suggest_float("dropout", 0.1, 0.5)
    # ... train and return val_accuracy
```

### 2.3 Evaluation Metrics

- **Macro F1-Score** (primary — handles imbalance)
- **Per-class Precision / Recall / F1**
- **Confusion Matrix** (12×12)
- **Top-1 / Top-3 Accuracy**
- **ROC-AUC per class** (One-vs-Rest)
- **Grad-CAM / EigenCAM** heatmaps for explainability

```python
# Explainability
from pytorch_grad_cam import GradCAM, EigenCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
```

---

## 🎯 Phase 3 — Object Detection (Week 5–6)

### 3.1 Model Selection

| Model | Speed | Accuracy | M5 Compatibility |
|---|---|---|---|
| YOLOv11-m | ⚡⚡⚡ | ★★★★ | ✅ CoreML export |
| RT-DETR-L | ⚡⚡ | ★★★★★ | ✅ MPS |
| **DINO (Grounding)** | ⚡ | ★★★★★ | ✅ MPS |
| Mask R-CNN | ⚡⚡ | ★★★★ | ✅ MPS |

**Recommended:** YOLOv11-m for speed + RT-DETR-L for accuracy ensemble.

### 3.2 Training Pipeline

```python
# YOLOv11 with Ultralytics
from ultralytics import YOLO

model = YOLO("yolo11m.pt")  # Pre-trained
results = model.train(
    data="configs/detection.yaml",
    epochs=100,
    imgsz=640,
    batch=8,           # Fits 16GB RAM
    device="mps",      # M5 acceleration
    cos_lr=True,
    mixup=0.1,
    copy_paste=0.1,    # Good for small defects
    mosaic=1.0,
)
```

### 3.3 Detection Post-Processing

```python
# NMS + confidence thresholding
results = model.predict(
    source=image,
    conf=0.25,
    iou=0.45,
    agnostic_nms=True,
    max_det=50
)

# Multi-scale inference for small defects
results_multi = model.predict(source=image, imgsz=[640, 1280])
```

**Evaluation:**
- mAP@50, mAP@50:95
- Per-class AP
- Small/Medium/Large object AP breakdown
- Inference time on M5 (target: <50ms/image)

---

## 🔲 Phase 4 — Contour Extraction (Week 7)

### 4.1 Classical CV Pipeline

```python
import cv2
import numpy as np

def extract_defect_contours(image, bbox):
    """Extract precise defect boundary within detection bbox."""
    roi = image[bbox.y1:bbox.y2, bbox.x1:bbox.x2]
    
    # Step 1: CLAHE enhancement
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    enhanced = clahe.apply(roi)
    
    # Step 2: Adaptive thresholding (handles uneven EL illumination)
    binary = cv2.adaptiveThreshold(
        enhanced, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 2
    )
    
    # Step 3: Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
    
    # Step 4: Contour detection
    contours, hierarchy = cv2.findContours(
        cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_TC89_KCOS
    )
    
    # Step 5: Filter by area
    valid_contours = [c for c in contours if cv2.contourArea(c) > 50]
    
    return valid_contours, hierarchy
```

### 4.2 Deep Contour Extraction (SAM2)

For complex defects, use Segment Anything Model 2:

```python
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

predictor = SAM2ImagePredictor.from_pretrained("facebook/sam2-hiera-small")

# Use detection bbox as prompt
with torch.inference_mode():
    predictor.set_image(image)
    masks, scores, _ = predictor.predict(
        box=bbox_xyxy,
        multimask_output=False
    )
```

### 4.3 Contour Metrics

```python
def analyze_contour(contour, pixel_to_mm_ratio):
    area_px = cv2.contourArea(contour)
    perimeter_px = cv2.arcLength(contour, True)
    
    # Fit minimum bounding rectangle
    rect = cv2.minAreaRect(contour)
    
    # Convexity defects
    hull = cv2.convexHull(contour, returnPoints=False)
    defects = cv2.convexityDefects(contour, hull)
    
    return {
        "area_mm2": area_px * pixel_to_mm_ratio**2,
        "perimeter_mm": perimeter_px * pixel_to_mm_ratio,
        "circularity": 4 * np.pi * area_px / (perimeter_px**2),
        "aspect_ratio": rect[1][0] / max(rect[1][1], 1e-5),
        "convexity_defect_count": len(defects) if defects is not None else 0,
    }
```

---

## 📏 Phase 5 — Distance Measurement (Week 7–8)

### 5.1 Pixel Calibration

```python
class PixelCalibrator:
    """Convert pixel distances to physical measurements."""
    
    def __init__(self, cell_width_mm=156.0, cell_height_mm=156.0):
        self.cell_dims_mm = (cell_width_mm, cell_height_mm)
    
    def calibrate(self, cell_bbox_pixels):
        """Derive px→mm ratio from known cell dimensions."""
        w_px = cell_bbox_pixels[2] - cell_bbox_pixels[0]
        h_px = cell_bbox_pixels[3] - cell_bbox_pixels[1]
        self.ratio_x = self.cell_dims_mm[0] / w_px
        self.ratio_y = self.cell_dims_mm[1] / h_px
    
    def px_to_mm(self, px_distance, axis='x'):
        ratio = self.ratio_x if axis == 'x' else self.ratio_y
        return px_distance * ratio
```

### 5.2 Distance Metrics

```python
def compute_defect_distances(contours, cell_boundary, calibrator):
    measurements = []
    for i, contour in enumerate(contours):
        M = cv2.moments(contour)
        centroid = (int(M["m10"]/M["m00"]), int(M["m01"]/M["m00"]))
        
        # Distance to cell edges
        dist_to_edges = {
            "top":    calibrator.px_to_mm(centroid[1], 'y'),
            "bottom": calibrator.px_to_mm(cell_boundary[3] - centroid[1], 'y'),
            "left":   calibrator.px_to_mm(centroid[0], 'x'),
            "right":  calibrator.px_to_mm(cell_boundary[2] - centroid[0], 'x'),
        }
        
        # Inter-defect distances (all pairs)
        for j, other in enumerate(contours):
            if i >= j: continue
            M2 = cv2.moments(other)
            centroid2 = (int(M2["m10"]/M2["m00"]), int(M2["m01"]/M2["m00"]))
            px_dist = np.linalg.norm(np.array(centroid) - np.array(centroid2))
            measurements.append({
                "pair": (i, j),
                "distance_mm": calibrator.px_to_mm(px_dist)
            })
    
    return measurements
```

---

## 📄 Phase 6 — Inspection Report Generation (Week 9)

### 6.1 Report Engine

**Libraries:** `reportlab` (PDF) + `jinja2` (HTML templates) + `weasyprint`

```python
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Table, Image, Paragraph
from jinja2 import Environment, FileSystemLoader

class InspectionReportGenerator:
    def generate_pdf(self, inspection_result: dict, output_path: str):
        doc = SimpleDocTemplate(output_path, pagesize=A4)
        story = []
        
        # Header with logo and metadata
        # Summary table: defect count, severity score, pass/fail
        # Per-defect section: annotated image + contour overlay + measurements
        # Statistical charts: defect distribution, severity histogram
        # Recommendations section
        
        doc.build(story)
    
    def generate_html(self, inspection_result: dict, output_path: str):
        env = Environment(loader=FileSystemLoader("src/report/templates"))
        template = env.get_template("report.html")
        html = template.render(**inspection_result)
        with open(output_path, "w") as f:
            f.write(html)
```

### 6.2 Report Contents

Each report includes:
- **Cover Page:** Cell ID, inspection date, operator, pass/fail verdict
- **Executive Summary:** Total defects, severity score (0–100), power loss estimate
- **Defect Map:** Full cell image with all bboxes + contour overlays
- **Per-Defect Table:** Class, confidence, area(mm²), distances to edges
- **Classification Breakdown:** 12-class bar chart
- **Measurement Summary:** Min/max/avg defect size, inter-defect spacing
- **Recommendations:** Severity-based action items (monitor / repair / reject)

---

## 📊 Phase 7 — Dashboard (Week 10–12)

### 7.1 Tech Stack

| Layer | Technology | Reason |
|---|---|---|
| Backend API | FastAPI | Async, auto-docs, fast |
| ML Serving | Torchserve / direct PyTorch | M5 MPS inference |
| Frontend | React + Vite + TypeScript | Modern, fast HMR |
| UI Components | shadcn/ui + Tailwind CSS | Professional look |
| Charts | Recharts / Plotly.js | Interactive data viz |
| Image Annotation | OpenSeadragon / Konva.js | Zoom + bbox/contour overlay |
| Report Export | FastAPI endpoint → PDF | Server-side generation |
| Database | SQLite → PostgreSQL | Store inspection history |
| Cache | Redis | Model inference cache |
| Containerization | Docker Compose | One-command deploy |

### 7.2 Dashboard Pages

**1. Upload & Inspect**
- Drag & drop EL image upload
- Real-time inference progress bar
- Annotated result with interactive bbox/contour explorer

**2. Defect Explorer**
- Side-by-side: original vs annotated image
- Click a defect → detail panel (class, confidence, area, distances)
- Zoom into specific defect region
- Contour overlay toggle

**3. Analytics Dashboard**
- Defect frequency by class (bar chart)
- Severity heatmap across cell grid
- Historical trend: defect rate over time
- Pass/Fail ratio gauge

**4. Batch Processing**
- Upload folder of EL images
- Background job processing (Celery + Redis)
- Batch summary table with sort/filter
- Export all reports as ZIP

**5. Model Performance**
- Live accuracy metrics
- Confusion matrix visualization
- Confidence score distribution
- Inference time histogram

### 7.3 FastAPI Backend

```python
from fastapi import FastAPI, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import torch

app = FastAPI(title="Solar EL Defect Inspector", version="1.0.0")

@app.post("/api/inspect")
async def inspect_image(file: UploadFile):
    image = load_image(await file.read())
    
    # Pipeline
    classification = classifier.predict(image)          # 12-class
    detections = detector.predict(image)                 # BBoxes
    contours = contour_extractor.extract(image, detections)
    distances = distance_measurer.measure(contours, image)
    report_path = report_generator.generate(
        image, classification, detections, contours, distances
    )
    
    return {
        "classification": classification,
        "detections": detections,
        "contours": serialize_contours(contours),
        "distances": distances,
        "report_url": f"/reports/{report_path.name}"
    }

@app.get("/api/history")
async def get_inspection_history(limit: int = 50, offset: int = 0):
    return db.get_inspections(limit=limit, offset=offset)
```

---

## ⚙️ Phase 8 — Optimization for M5 / 16GB (Week 12–13)

### 8.1 Model Optimization

```python
# CoreML export for maximum M5 performance
import coremltools as ct

traced_model = torch.jit.trace(model, example_input)
coreml_model = ct.convert(
    traced_model,
    inputs=[ct.ImageType(shape=example_input.shape)],
    compute_units=ct.ComputeUnit.ALL  # Uses Neural Engine + GPU + CPU
)
coreml_model.save("outputs/models/classifier.mlpackage")
```

**Quantization:**
```python
# INT8 quantization for inference speedup
import torch.quantization
quantized_model = torch.quantization.quantize_dynamic(
    model, {torch.nn.Linear}, dtype=torch.qint8
)
```

### 8.2 Memory Management (16GB)

- Batch size tuning: classification=32, detection=8, SAM2=1–2
- `torch.compile()` for 10–30% speedup on M5
- Gradient checkpointing during training
- Mixed precision (bfloat16) — native on M5
- DataLoader `num_workers=4`, `pin_memory=False` (MPS requirement)
- Model offloading: keep only active model in memory

### 8.3 Inference Benchmarks (Target)

| Task | Target Latency | Memory |
|---|---|---|
| Classification (EfficientNet-B4) | < 20ms | ~500MB |
| Detection (YOLOv11-m) | < 50ms | ~800MB |
| Contour Extraction (CV) | < 10ms | ~100MB |
| SAM2 Segmentation | < 200ms | ~2GB |
| Full Pipeline | < 500ms | ~4GB |

---

## 🔧 Tech Stack Summary

```yaml
# requirements.txt (core)
torch>=2.3.0
torchvision>=0.18.0
ultralytics>=8.2.0          # YOLOv11
timm>=0.9.0                 # EfficientNet, ViT, ConvNeXt
transformers>=4.40.0        # DINOv2, RT-DETR
sam2>=0.1.0                 # Segment Anything v2
opencv-python>=4.9.0
albumentations>=1.4.0
scikit-learn>=1.4.0
optuna>=3.6.0               # HPO
pytorch-grad-cam>=1.5.0     # Explainability
fiftyone>=0.23.0            # Dataset management
fastapi>=0.111.0
uvicorn>=0.29.0
celery>=5.3.0
redis>=5.0.0
reportlab>=4.1.0
jinja2>=3.1.0
weasyprint>=61.0
coremltools>=7.2.0          # M5 optimization
sqlalchemy>=2.0.0
pillow>=10.3.0
numpy>=1.26.0
pandas>=2.2.0
matplotlib>=3.8.0
seaborn>=0.13.0
plotly>=5.20.0
umap-learn>=0.5.6
imagehash>=4.3.1
pydantic>=2.7.0
python-multipart>=0.0.9
```

---

## 📅 Timeline (13 Weeks)

```
Week 1–2   ░░░░  EDA + Preprocessing + Annotation Setup
Week 3–4   ░░░░  Classification Models (Train + Evaluate)
Week 5–6   ░░░░  Object Detection (Train + Evaluate)
Week 7     ░░    Contour Extraction Pipeline
Week 8     ░░    Distance Measurement Module
Week 9     ░░    Report Generation Engine
Week 10–12 ░░░░░░ Dashboard (Backend + Frontend)
Week 13    ░░    Optimization, Testing, Documentation
```

---

## 🏆 Deliverables

| # | Deliverable | Format |
|---|---|---|
| 1 | EDA Report | Jupyter Notebook + HTML |
| 2 | Trained Classifier | `.pt` + `.mlpackage` |
| 3 | Trained Detector | `.pt` + `.mlpackage` |
| 4 | Contour + Distance Module | Python package |
| 5 | Report Generator | PDF + HTML output |
| 6 | Full-Stack Dashboard | Docker Compose |
| 7 | REST API | FastAPI + OpenAPI docs |
| 8 | Portfolio README | GitHub |

---

## 🚀 Getting Started

```bash
# 1. Clone & setup
git clone https://github.com/yourname/solar-el-defect
cd solar-el-defect
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Verify M5 MPS
python -c "import torch; print(torch.backends.mps.is_available())"  # True

# 3. Download PVEL-AD dataset
# Request access: https://www.pvel.com/

# 4. Run EDA
jupyter notebook notebooks/01_eda.ipynb

# 5. Train classification
python src/models/classifier.py --config configs/classification.yaml

# 6. Launch dashboard
docker-compose up --build
# → http://localhost:3000
```

---

## 📚 References

- **PVEL-AD Dataset:** Pollard et al., "PVEL-AD: A Large-Scale Open-World Dataset for Photovoltaic Cell Anomaly Detection" (2022)
- **YOLOv11:** Ultralytics, 2024
- **SAM2:** Ravi et al., "SAM 2: Segment Anything in Images and Videos", Meta AI (2024)
- **DINOv2:** Oquab et al., "DINOv2: Learning Robust Visual Features without Supervision", Meta AI (2023)
- **RT-DETR:** Zhao et al., "DETRs Beat YOLOs on Real-time Object Detection" (2023)
- **EL Imaging:** Fuyuki et al., "Photographic surveying of minority carrier diffusion length in polycrystalline silicon solar cells" (2005)

---

*Generated: 2026-05-26 | Hardware Target: Apple M5 + 16GB RAM | Stack: Python + PyTorch + FastAPI + React*
