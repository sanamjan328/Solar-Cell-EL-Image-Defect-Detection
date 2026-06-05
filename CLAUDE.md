# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Solar cell EL (Electroluminescence) image defect detection and inspection platform. The dataset is **EL2021** (2,624 grayscale PNG images, `data-set/data/`), with 12 defect classes defined in `data-set/EL2021/annotation_classes.txt`:
`crack, finger, black_core, thick_line, star_crack, corner, fragment, scratch, horizontal_dislocation, vertical_dislocation, printing_error, short_circuit`

The `labels.csv` has columns: `image_path, label (0.0/1.0), color_mode`. This appears to be binary (defective/non-defective) classification at the image level — confirm exact annotation format in `notebooks/01_eda.ipynb` before writing any modeling code.

## Environment & Package Management

Python 3.12, managed with `uv`. All dependencies are in `pyproject.toml` with dependency groups.

```bash
# Install all groups needed for notebooks + ML + CV
uv sync --group notebook --group ml --group cv --group detection

# Add a dependency
uv add <package>              # production
uv add --dev <package>        # dev tooling

# Run anything in the venv
uv run python <script>
uv run jupyter notebook
uv run pytest tests/ -v
uv run uvicorn src.api.main:app --reload --port 8000
```

Dependency groups: `notebook`, `cv`, `ml`, `detection`, `viz`, `api`, `report`, `dev`

## Hardware: Apple M5 (MPS)

Training always runs on the **host** (MPS unavailable in Docker on Apple Silicon — containers run CPU-only).

```python
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Mixed precision on MPS: use torch.autocast, NOT torch.cuda.amp.GradScaler
with torch.autocast(device_type="mps", dtype=torch.bfloat16):
    outputs = model(inputs)

# DataLoader: pin_memory=False on MPS
DataLoader(dataset, num_workers=4, pin_memory=False)
```

## Linting

```bash
uv run ruff check .          # lint
uv run ruff check . --fix    # auto-fix
uv run mypy src/             # type check
```

Line length: 100. Target: Python 3.12. Rules: E, F, I (isort), UP (pyupgrade).

## Current State

**Phase A (dataset audit) is in progress.** Notebooks completed so far:
- `01_eda.ipynb` — EDA
- `02_preprocessing.ipynb` — CLAHE pipeline, augmentation
- `03_classification.ipynb` — classification baseline training
- `04_detection.ipynb` — YOLO detection training
- `05_evaluation.ipynb` — error analysis

Existing trained outputs in `outputs/`:
- `outputs/models/classification_baseline_efficientnet_b0.pt`
- `outputs/runs/el2021_detection_baseline/` (YOLO run)
- `outputs/visualizations/classification_confusion_matrix.png`

## Planned Architecture (not yet built)

The target structure is a monorepo split into:

**`src/` — Python backend**
- `data/` — PyTorch Dataset, Albumentations augmentation pipeline, stratified DataLoader factory
- `models/classifier.py` — timm backbone fine-tuning (EfficientNet-B4 / DINOv2 recommended); CLI: `--config configs/classification.yaml`
- `models/detector.py` — Ultralytics YOLO wrapper; CLI: `--config configs/detection.yaml`
- `inference/pipeline.py` — single-image: CLAHE → classify → detect → annotate → severity score
- `inference/batch.py` — loops pipeline over list of images, writes to DB
- `analysis/` — contour extraction (OpenCV CLAHE→threshold→findContours) + pixel→mm distance measurement (Phase E)
- `chatbot/agent.py` — OpenAI `gpt-4o-mini` vision; `chat_with_image()` and `chat_text_only()`
- `chatbot/memory.py` — fetches recent DB records to build history context
- `db/models.py` — SQLAlchemy ORM: `Inspection` and `ChatMessage` tables
- `db/session.py` — SQLite by default; swap via `DATABASE_URL` env var
- `api/main.py` — FastAPI app factory; routes: `/health`, `/api/inspect`, `/api/batch`, `/api/chat`, `/api/history`, `/api/reports/{id}`
- `report/generator.py` — Jinja2 HTML reports (WeasyPrint PDF deferred to Phase E)

**`frontend/` — Next.js 15 + App Router (TypeScript)**
- Pages: `/chat`, `/dashboard` (batch upload + gallery), `/history`, `/history/[id]`
- API calls proxied via `next.config.ts` rewrites: `/api/*` → FastAPI (`http://localhost:8000` dev / `http://api:8000` Docker)
- UI: shadcn/ui + Tailwind CSS; charts: Recharts; image overlay: Konva.js

**Docker** (`docker-compose.yml`): `api` service (CPU inference) + `frontend` service. Training is always host-side (MPS). `docker-compose.override.yml` provides hot-reload for dev.

## Key Design Decisions

- **MVP baseline model:** Detection (YOLOv11-m) preferred for showcase — produces visual bbox output that drives the dashboard, chatbot context, and reports. Classification (EfficientNet-B4) used as a fast preliminary benchmark and secondary severity signal.
- **Severity logic:** `severity_score` 0–100; `pass_fail = "FAIL" if severity > 50 else "PASS"`. Severity derivation needs explicit definition before `inference/pipeline.py` is written.
- **Database:** SQLite (`solar_inspection.db`) for development; `DATABASE_URL` env var for PostgreSQL migration. Tables: `inspections` (one row per image) and `chat_messages` (full chat log).
- **`uv.lock` is committed** — ensures reproducible installs in Docker and on CI.
- **No Redis/Celery yet** — add only if synchronous batch processing proves too slow.

## Preprocessing Convention

EL images are grayscale and low-contrast. Always apply CLAHE before model input:

```python
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
enhanced = clahe.apply(image)
```
