# 🌞 Solar Cell EL Image Defect Detection — AI Chatbot + Full-Stack Inspection Platform

> **Dataset:** PVEL-AD (Photovoltaic EL imagery)
> **Hardware:** MacBook M5, 16GB RAM
> **Language:** Python (backend) · TypeScript (frontend)
> **Package manager:** `uv` (Python) · `npm` (Node)
> **Containerisation:** Docker Compose
> **Last Updated:** 2026-06-03

---

## 📌 Project Overview

Build an end-to-end AI inspection platform for Electroluminescence (EL) solar cell images combining:

- **AI-powered chatbot** — upload an image, describe a problem, receive a plain-language defect analysis
- **12-class defect classification** and **object detection** via a trained PyTorch pipeline
- **Batch dashboard** — upload N test images at once, see all results in a gallery, filter and sort
- **Database persistence** — every inspection and chat message is saved automatically
- **Chatbot memory** — the chatbot reads from the database to answer history questions
- **HTML inspection reports** — downloadable per inspection (PDF deferred to Phase E)

### Core User Flows

```
Flow 1 — AI Chatbot (single image + question)
  User uploads image → types a question
  → pipeline runs → Claude answers with inspection context
  → result + answer saved to DB

Flow 2 — Batch Dashboard (test images)
  User uploads N images → all inspected in sequence
  → results shown as annotated card gallery + sortable table
  → all saved to DB

Flow 3 — Chatbot History Query (text only)
  User asks "show me failures from last week"
  → chatbot queries DB → returns a natural-language summary
```

---

## 🗂️ Project Structure

A single monorepo. The backend (Python) and frontend (Next.js) are separate top-level directories. Docker Compose wires them together.

```
solar-el-defect/
│
│  ── Root config files ──────────────────────────────────────────────────────
├── pyproject.toml              # Python deps (uv); single source of truth
├── uv.lock                     # Locked Python dep graph — commit this
├── docker-compose.yml          # Production stack: api + frontend
├── docker-compose.override.yml # Dev overrides: hot-reload + Next.js dev server
├── .env.example                # Template: OPENAI_API_KEY, DATABASE_URL, etc.
├── .gitignore
└── README.md
│
│  ── ML training & research (host only, MPS) ────────────────────────────────
├── data/
│   ├── raw/                    # Original PVEL-AD images (gitignored)
│   ├── processed/              # CLAHE-enhanced, resized images
│   └── annotations/
│       ├── coco.json           # COCO format for detection/segmentation
│       └── yolo/               # YOLO .txt labels per image
│
├── notebooks/
│   ├── 01_eda.ipynb            # Dataset audit, class counts, t-SNE, hashing
│   ├── 02_preprocessing.ipynb  # CLAHE pipeline, augmentation preview
│   ├── 03_classification.ipynb # Baseline training + confusion matrix
│   ├── 04_detection.ipynb      # YOLO training + mAP curves
│   └── 05_evaluation.ipynb     # Error analysis, failure gallery
│
│  ── Python backend (src/) ──────────────────────────────────────────────────
├── src/
│   │
│   ├── data/                   # Dataset loading & augmentation
│   │   ├── __init__.py
│   │   ├── dataset.py          # PyTorch Dataset class for PVEL-AD
│   │   ├── augmentation.py     # Albumentations pipeline (CLAHE, flips, noise)
│   │   └── dataloader.py       # DataLoader factory, stratified splits
│   │
│   ├── models/                 # Model definitions & training entry points
│   │   ├── __init__.py
│   │   ├── classifier.py       # timm backbone + fine-tuning; CLI: --config
│   │   └── detector.py         # Ultralytics YOLO wrapper; CLI: --config
│   │
│   ├── inference/              # Runtime prediction (used by API)
│   │   ├── __init__.py
│   │   ├── pipeline.py         # Single-image: preprocess → classify → detect → annotate
│   │   └── batch.py            # Loop pipeline over list of images; writes to DB
│   │
│   ├── analysis/               # Phase E (deferred — add after baseline is solid)
│   │   ├── __init__.py
│   │   ├── contour_extractor.py  # Classical CV: CLAHE → threshold → findContours
│   │   └── distance_measure.py   # Pixel→mm conversion (requires calibration)
│   │
│   ├── report/                 # Report generation
│   │   ├── __init__.py
│   │   ├── generator.py        # HTML (Jinja2) first; PDF (WeasyPrint) Phase E
│   │   └── templates/
│   │       └── report.html     # Jinja2 template: header, defect table, annotated img
│   │
│   ├── chatbot/                # OpenAI GPT-4o mini integration
│   │   ├── __init__.py
│   │   ├── agent.py            # chat_with_image() and chat_text_only()
│   │   ├── memory.py           # build_history_context(): fetches DB → formats prompt
│   │   └── tools.py            # (Phase E) Tool-use definitions for structured queries
│   │
│   ├── db/                     # Database layer
│   │   ├── __init__.py
│   │   ├── models.py           # SQLAlchemy ORM: Inspection, ChatMessage
│   │   ├── crud.py             # All DB read/write helpers
│   │   └── session.py          # Engine + SessionLocal + get_db() dependency
│   │
│   └── api/                    # FastAPI application
│       ├── __init__.py
│       ├── main.py             # App factory, CORS, static files, router registration
│       ├── schemas.py          # Pydantic request/response models (shared types)
│       └── routes/
│           ├── __init__.py
│           ├── health.py       # GET  /health                    → liveness probe
│           ├── inspect.py      # POST /api/inspect               → single image
│           ├── batch.py        # POST /api/batch                 → multiple images
│           ├── chat.py         # POST /api/chat                  → chatbot turn
│           ├── history.py      # GET  /api/history               → list inspections
│           │                   # GET  /api/history/{id}          → single inspection
│           └── reports.py      # GET  /api/reports/{id}          → HTML report
│
│  ── Next.js frontend ───────────────────────────────────────────────────────
├── frontend/
│   ├── package.json
│   ├── next.config.ts          # rewrites: /api/* → http://api:8000
│   ├── tsconfig.json
│   ├── tailwind.config.ts
│   ├── Dockerfile              # Multi-stage: build → node:20-alpine runner
│   │
│   └── src/
│       ├── app/                        # Next.js App Router
│       │   ├── layout.tsx              # Root layout: nav sidebar + theme
│       │   ├── page.tsx                # Redirect → /chat
│       │   ├── chat/
│       │   │   └── page.tsx            # Chatbot page (image upload + Q&A)
│       │   ├── dashboard/
│       │   │   └── page.tsx            # Batch upload + results gallery
│       │   ├── history/
│       │   │   ├── page.tsx            # Paginated inspection history table
│       │   │   └── [id]/
│       │   │       └── page.tsx        # Single inspection detail view
│       │   └── api/                    # Next.js Route Handlers (thin proxies)
│       │       └── [...proxy]/
│       │           └── route.ts        # Forwards to FastAPI; avoids CORS in browser
│       │
│       ├── components/
│       │   ├── layout/
│       │   │   ├── Sidebar.tsx         # Nav: Chat / Dashboard / History
│       │   │   └── TopBar.tsx          # Page title + breadcrumb
│       │   ├── chat/
│       │   │   ├── ChatWindow.tsx      # Message list with scroll-to-bottom
│       │   │   ├── ChatInput.tsx       # Textarea + image attach button + send
│       │   │   ├── MessageBubble.tsx   # User / assistant bubble renderer
│       │   │   └── InspectionCard.tsx  # Inline inspection result inside a message
│       │   ├── dashboard/
│       │   │   ├── BatchUploader.tsx   # Drag-and-drop multi-file zone
│       │   │   ├── ProgressBar.tsx     # Per-image and overall upload progress
│       │   │   ├── ResultGallery.tsx   # CSS grid of DefectCards
│       │   │   ├── DefectCard.tsx      # Thumbnail + class chip + Pass/Fail badge
│       │   │   └── ResultsTable.tsx    # Sortable/filterable table below gallery
│       │   ├── history/
│       │   │   ├── InspectionTable.tsx # Paginated history with search
│       │   │   └── InspectionDetail.tsx # Annotated image + defects + AI answer
│       │   └── shared/
│       │       ├── PassFailBadge.tsx   # Green PASS / red FAIL pill
│       │       ├── SeverityBar.tsx     # 0–100 colour-coded bar
│       │       ├── ConfidenceChip.tsx  # "Crack — 94%" label
│       │       └── DefectOverlay.tsx   # Konva.js bbox + contour canvas
│       │
│       ├── lib/
│       │   ├── api.ts          # Typed fetch wrappers for all FastAPI endpoints
│       │   └── types.ts        # Shared TypeScript types (Inspection, Detection, etc.)
│       │
│       └── hooks/
│           ├── useChat.ts      # Chat state: messages, sending, streaming
│           └── useInspections.ts # SWR-based fetching for history/gallery
│
│  ── Outputs (Docker volume) ─────────────────────────────────────────────────
├── outputs/
│   ├── models/                 # Saved .pt checkpoints
│   ├── uploads/                # Persisted annotated images (served as /static/)
│   ├── reports/                # Generated HTML reports
│   └── visualizations/         # Grad-CAM, confusion matrix exports
│
│  ── Config files ────────────────────────────────────────────────────────────
├── configs/
│   ├── classification.yaml     # arch, lr, epochs, batch_size, device
│   ├── detection.yaml          # model, imgsz, epochs, batch, device
│   └── app.yaml                # API settings, output paths, severity thresholds
│
│  ── Tests ──────────────────────────────────────────────────────────────────
├── tests/
│   ├── test_pipeline.py        # Unit: run_inspection() with a dummy image
│   ├── test_crud.py            # Unit: DB create/read with in-memory SQLite
│   ├── test_api.py             # Integration: FastAPI TestClient for all routes
│   └── conftest.py             # Shared fixtures (test DB, dummy model stubs)
│
│  ── Docker ──────────────────────────────────────────────────────────────────
└── docker/
    └── api/
        └── Dockerfile          # Python 3.11-slim + uv + production deps
```

---

## 🚀 Delivery Strategy

Five sequential phases. Each must be stable before the next begins.

| Phase | Goal | Gate to proceed |
|---|---|---|
| **A** | Dataset audit + full project setup | Labels confirmed, DB schema initialised, Docker boots |
| **B** | MVP baseline model | One model trained + evaluated; 10 failure cases logged |
| **C** | AI chatbot with single-image inspection | Chat endpoint live; results saved to DB |
| **D** | Batch dashboard (Next.js) | Multi-upload working; gallery + history page |
| **E** | Contour/measurement + report polish | HTML report downloadable; calibration documented |

---

## 📐 Phase A — Dataset Audit & Project Setup (Week 1–2)

### A.1 Dataset Audit Notebook (`notebooks/01_eda.ipynb`)

Confirm everything before writing any modeling code:

```python
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from pathlib import Path
import imagehash
from PIL import Image

# Deliverables from this notebook:
# 1. Label taxonomy: exact class names, annotation format (image/box/mask)
# 2. Class distribution bar chart — identify imbalance severity
# 3. Sample sheet: 16 images × 1 per class
# 4. Near-duplicate report via perceptual hashing
# 5. Train/val/test split strategy (stratified 70/15/15)
# 6. Task decision: classification-only | detection-only | both
# 7. Risk log (documented before any model code is written)
```

### A.2 Environment Setup with `uv`

```bash
# Install uv once globally
curl -LsSf https://astral.sh/uv/install.sh | sh   # or: brew install uv

# Clone and bootstrap
git clone https://github.com/yourname/solar-el-defect
cd solar-el-defect
uv sync --extra dev          # creates .venv + installs everything from uv.lock

# Verify MPS (Apple Silicon)
uv run python -c "import torch; print(torch.backends.mps.is_available())"  # True

# Add a new dependency at any time
uv add <package>             # production
uv add --dev <package>       # dev only
```

**`pyproject.toml`:**

```toml
[project]
name = "solar-el-defect"
version = "0.1.0"
description = "Solar EL defect detection — AI chatbot + inspection platform"
requires-python = ">=3.11"
dependencies = [
    "torch>=2.3.0",
    "torchvision>=0.18.0",
    "ultralytics>=8.2.0",
    "timm>=0.9.0",
    "openai>=1.30.0",
    "opencv-python>=4.9.0",
    "albumentations>=1.4.0",
    "scikit-learn>=1.4.0",
    "pytorch-grad-cam>=1.5.0",
    "fastapi>=0.111.0",
    "uvicorn[standard]>=0.29.0",
    "sqlalchemy>=2.0.0",
    "jinja2>=3.1.0",
    "pillow>=10.3.0",
    "numpy>=1.26.0",
    "pandas>=2.2.0",
    "matplotlib>=3.8.0",
    "seaborn>=0.13.0",
    "plotly>=5.20.0",
    "pydantic>=2.7.0",
    "python-multipart>=0.0.9",
    "python-dotenv>=1.0.0",
    "imagehash>=4.3.1",
    "weasyprint>=61.0",         # PDF reports — Phase E
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0.0",
    "pytest-asyncio>=0.23.0",
    "httpx>=0.27.0",            # FastAPI test client
    "ruff>=0.4.0",
    "mypy>=1.10.0",
    "jupyter>=1.0.0",
    "ipykernel>=6.0.0",
    "umap-learn>=0.5.6",
    "fiftyone>=0.23.0",
]

[tool.ruff]
line-length = 100
target-version = "py311"

[tool.mypy]
python_version = "3.11"
ignore_missing_imports = true

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
```

**Commit `uv.lock`.** It ensures bit-for-bit identical installs on every machine and in every Docker build.

### A.3 Docker Setup

Docker runs the **API and frontend services only**. Training always runs on the host (MPS is unavailable inside Docker on Apple Silicon — containers run in a Linux VM with no access to the Neural Engine or Metal GPU).

#### Container responsibilities

| Service | Container | MPS? | Notes |
|---|---|---|---|
| `api` | `docker/api/Dockerfile` | ❌ CPU | Inference only; MPS on host for training |
| `frontend` | `frontend/Dockerfile` | N/A | Next.js production server (node:20-alpine) |
| Training | Host only | ✅ MPS | `uv run python src/models/classifier.py` |
| Notebooks | Host only | ✅ MPS | `uv run jupyter notebook` |

#### `docker/api/Dockerfile`

```dockerfile
FROM python:3.11-slim

# Copy uv binary from official image — no extra install step
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# Layer-cache: copy manifest + lockfile before source
COPY pyproject.toml uv.lock ./

# Install production deps only; --frozen ensures lockfile is respected
RUN uv sync --frozen --no-dev

# Copy application source
COPY src/       ./src/
COPY configs/   ./configs/

EXPOSE 8000
CMD ["uv", "run", "uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

#### `frontend/Dockerfile` (Next.js multi-stage)

```dockerfile
# Stage 1: install deps + build
FROM node:20-alpine AS builder
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
# NEXT_PUBLIC_API_URL is not needed — rewrites handle proxying internally
RUN npm run build

# Stage 2: minimal production runtime
FROM node:20-alpine AS runner
WORKDIR /app
ENV NODE_ENV=production
COPY --from=builder /app/.next/standalone ./
COPY --from=builder /app/.next/static    ./.next/static
COPY --from=builder /app/public          ./public
EXPOSE 3000
CMD ["node", "server.js"]
```

> Requires `output: 'standalone'` in `next.config.ts` to enable the minimal server bundle.

#### `frontend/next.config.ts`

```typescript
import type { NextConfig } from 'next'

const nextConfig: NextConfig = {
  output: 'standalone',   // enables standalone Docker build

  // Proxy all /api/* calls to the FastAPI container
  // Works identically in dev (localhost:8000) and Docker (service name: api)
  async rewrites() {
    return [
      {
        source: '/api/:path*',
        destination: `${process.env.API_URL ?? 'http://localhost:8000'}/api/:path*`,
      },
    ]
  },
}

export default nextConfig
```

#### `docker-compose.yml`

```yaml
services:

  api:
    build:
      context: .
      dockerfile: docker/api/Dockerfile
    container_name: solar_api
    restart: unless-stopped
    ports:
      - "8000:8000"
    env_file: .env
    volumes:
      - ./outputs:/app/outputs          # annotated images + reports
      - ./solar_inspection.db:/app/solar_inspection.db
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3

  frontend:
    build:
      context: ./frontend
      dockerfile: Dockerfile
    container_name: solar_frontend
    restart: unless-stopped
    ports:
      - "3000:3000"
    environment:
      - API_URL=http://api:8000        # service-name resolution inside Docker network
    depends_on:
      api:
        condition: service_healthy
```

#### `docker-compose.override.yml` (local dev — auto-merged)

```yaml
services:

  api:
    volumes:
      - ./src:/app/src                  # mount source for hot-reload
      - ./configs:/app/configs
      - ./outputs:/app/outputs
      - ./solar_inspection.db:/app/solar_inspection.db
    command: >
      uv run uvicorn src.api.main:app
      --host 0.0.0.0 --port 8000 --reload

  frontend:
    build:
      context: ./frontend
      target: builder                   # use builder stage (has devDeps)
    command: npm run dev
    ports:
      - "3000:3000"
    environment:
      - API_URL=http://localhost:8000   # dev: API runs on host, not Docker network
```

#### Common Docker commands

```bash
docker compose up --build        # build images and start all services
docker compose up -d             # start in background
docker compose logs -f api       # stream API logs
docker compose logs -f frontend  # stream frontend logs
docker compose up --build api    # rebuild + restart only the API
docker compose down              # stop and remove containers
docker compose down -v           # also wipe named volumes (resets DB)
```

### A.4 Database Initialization

```python
# src/db/models.py
from sqlalchemy import Column, Integer, String, Float, DateTime, JSON, Text
from sqlalchemy.orm import declarative_base
import datetime

Base = declarative_base()

class Inspection(Base):
    """One row per image inspected — from chatbot or batch dashboard."""
    __tablename__ = "inspections"

    id             = Column(Integer, primary_key=True, index=True)
    created_at     = Column(DateTime, default=datetime.datetime.utcnow, index=True)
    image_filename = Column(String, nullable=False)
    image_path     = Column(String, nullable=False)   # path under outputs/uploads/
    source         = Column(String, default="chatbot") # "chatbot" | "dashboard"
    user_question  = Column(Text, nullable=True)       # chatbot only

    # Model outputs
    top_class      = Column(String, nullable=True)
    top_confidence = Column(Float, nullable=True)
    all_classes    = Column(JSON, nullable=True)       # [{class, confidence}, ...]
    detections     = Column(JSON, nullable=True)       # [{label, bbox, conf}, ...]

    # Derived
    severity_score = Column(Float, nullable=True)      # 0–100
    pass_fail      = Column(String, nullable=True)     # "PASS" | "FAIL"
    report_path    = Column(String, nullable=True)

    # Chatbot answer stored for recall
    chatbot_answer = Column(Text, nullable=True)

class ChatMessage(Base):
    """Full chat log; each turn optionally linked to an inspection."""
    __tablename__ = "chat_messages"

    id            = Column(Integer, primary_key=True, index=True)
    created_at    = Column(DateTime, default=datetime.datetime.utcnow)
    role          = Column(String)                    # "user" | "assistant"
    content       = Column(Text)
    inspection_id = Column(Integer, nullable=True)    # FK → inspections.id
    image_path    = Column(String, nullable=True)
```

Initialize schema:

```bash
uv run python -c "
from src.db.models import Base
from src.db.session import engine
Base.metadata.create_all(engine)
print('DB initialized.')
"
```

---

## 🧠 Phase B — MVP Baseline Model (Week 2–4)

**Goal:** one working, evaluated model before any product layer is built. Pick one task after the Phase A audit.

### B.1 Classification Baseline

```python
# src/models/classifier.py
import torch, timm

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

def build_classifier(num_classes: int = 12, arch: str = "efficientnet_b4"):
    model = timm.create_model(arch, pretrained=True, num_classes=num_classes)
    return model.to(device)
```

Mixed precision on M5 — use `torch.autocast`, **not** `torch.cuda.amp.GradScaler` (CUDA-only):

```python
with torch.autocast(device_type="mps", dtype=torch.bfloat16):
    outputs = model(inputs)
    loss = criterion(outputs, labels)
```

### B.2 Detection Baseline

```python
# src/models/detector.py
from ultralytics import YOLO

def train_detector(config_path: str):
    model = YOLO("yolo11m.pt")
    model.train(
        data=config_path,
        epochs=100,
        imgsz=640,
        batch=8,          # fits 16 GB RAM
        device="mps",
        cos_lr=True,
        copy_paste=0.1,   # good for small defects
    )
```

### B.3 Phase B Gate (all required before Phase C)

- [ ] Reproducible training from `configs/*.yaml`
- [ ] Validation metrics logged (macro F1 or mAP@50)
- [ ] Confusion matrix / PR curves generated
- [ ] At least 10 failure cases reviewed and written up
- [ ] Annotated prediction examples saved to `outputs/visualizations/`

---

## 💬 Phase C — AI Chatbot with Image Inspection (Week 4–6)

### C.1 Architecture

```
Browser (Next.js)
  │  POST /api/chat  (multipart: message + optional image file)
  ▼
FastAPI  src/api/routes/chat.py
  │
  ├── save image bytes → outputs/uploads/{uuid}_{filename}
  ├── run_inspection(image_bytes)           # src/inference/pipeline.py
  ├── crud.create_inspection(...)           # src/db/crud.py → SQLite
  │
  ├── build OpenAI API call:
  │     model:   gpt-4o-mini
  │     system:  SYSTEM_PROMPT (defect analysis expert)
  │     user:    [image (base64)] + [inspection context JSON] + [user question]
  │
  ├── crud.update_inspection_answer(...)    # store AI answer
  ├── crud.save_chat_message(...)           # persist both turns
  │
  └── return JSON: {answer, inspection_id, annotated_image_url, detections, pass_fail}
```

### C.2 Chatbot Agent (`src/chatbot/agent.py`)

```python
# src/chatbot/agent.py
import openai, base64
from src.inference.pipeline import run_inspection
from src.db import crud

client = openai.OpenAI()  # reads OPENAI_API_KEY from env

SYSTEM_PROMPT = """
You are an expert solar cell defect analysis assistant.
Automated inspection results (classification + detection) are provided as context.

When an image is uploaded:
1. Interpret detected defects in plain language.
2. Explain the likely impact on cell performance.
3. Recommend next steps: monitor / repair / reject.

When no image is uploaded (history query):
- Answer using the database context provided.
- Reference inspection IDs and dates where relevant.
- Summarise trends across multiple inspections if asked.

Be concise, factual, and do not speculate beyond the data provided.
"""

def chat_with_image(image_bytes: bytes, filename: str, question: str, db) -> dict:
    result     = run_inspection(image_bytes, filename)
    inspection = crud.create_inspection(db, filename, "chatbot", result, question)

    # OpenAI vision: base64-encode the image and pass as image_url with data URI
    b64_image = base64.standard_b64encode(image_bytes).decode()
    data_uri  = f"data:image/jpeg;base64,{b64_image}"

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        max_tokens=1000,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri}},
                    {"type": "text",      "text": (
                        f"Inspection results:\n{_fmt(result)}\n\nQuestion: {question}"
                    )},
                ],
            },
        ],
    )
    answer = response.choices[0].message.content
    crud.update_inspection_answer(db, inspection.id, answer)
    crud.save_chat_message(db, "user",      question, inspection.id)
    crud.save_chat_message(db, "assistant", answer,   inspection.id)
    return {**result, "answer": answer, "inspection_id": inspection.id}

def _fmt(r: dict) -> str:
    lines = [
        f"Top class: {r['top_class']} ({r['top_confidence']:.1%})",
        f"Verdict: {r['pass_fail']}  |  Severity: {r['severity_score']}/100",
        f"Detections: {len(r['detections'])} region(s)",
    ]
    for i, d in enumerate(r["detections"][:5], 1):
        lines.append(f"  {i}. {d['label']} — {d['conf']:.1%}")
    return "\n".join(lines)
```

### C.3 History Queries — no image (`src/chatbot/memory.py`)

```python
# src/chatbot/memory.py
import openai
from src.db import crud
from src.chatbot.agent import client, SYSTEM_PROMPT

def chat_text_only(message: str, db) -> str:
    recent  = crud.get_recent_inspections(db, limit=20)
    context = "Recent inspections:\n" + "\n".join(
        f"- [{i.id}] {i.created_at.date()} | {i.image_filename} "
        f"| {i.top_class} | {i.pass_fail} | severity {i.severity_score}"
        for i in recent
    ) if recent else "No past inspections found."

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        max_tokens=1000,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": f"{context}\n\nQuestion: {message}"},
        ],
    )
    answer = response.choices[0].message.content
    crud.save_chat_message(db, "user",      message)
    crud.save_chat_message(db, "assistant", answer)
    return answer
```

### C.4 Chat API Endpoint (`src/api/routes/chat.py`)

```python
from fastapi import APIRouter, UploadFile, Form, File, Depends
from sqlalchemy.orm import Session
from src.chatbot.agent  import chat_with_image
from src.chatbot.memory import chat_text_only
from src.db.session import get_db
from typing import Optional

router = APIRouter()

@router.post("/api/chat")
async def chat(
    message: str           = Form(...),
    image:   Optional[UploadFile] = File(None),
    db:      Session       = Depends(get_db),
):
    if image:
        return chat_with_image(await image.read(), image.filename, message, db)
    return {"answer": chat_text_only(message, db)}
```

### C.5 Next.js Chat Page

**`frontend/src/app/chat/page.tsx`** — Server Component shell, delegates to client component.

**`frontend/src/components/chat/ChatWindow.tsx`** — client component behaviours:
- Scrollable message list; auto-scrolls to bottom on new messages
- `MessageBubble` renders user text or assistant text; assistant bubbles optionally include an `InspectionCard`
- `InspectionCard` shows: annotated image thumbnail + Pass/Fail badge + top class + severity bar
- Image preview shown inline in the input area before the message is sent
- History questions (no image) return plain text answers

**`frontend/src/lib/api.ts`** — typed fetch helper:

```typescript
export async function sendChatMessage(message: string, image?: File) {
  const form = new FormData()
  form.append('message', message)
  if (image) form.append('image', image)
  const res = await fetch('/api/chat', { method: 'POST', body: form })
  if (!res.ok) throw new Error(await res.text())
  return res.json()   // typed as ChatResponse
}
```

---

## 📊 Phase D — Batch Dashboard (Week 6–9)

### D.1 Batch Inference (`src/inference/batch.py`)

```python
from src.inference.pipeline import run_inspection
from src.db import crud

def run_batch(files: list[tuple[str, bytes]], db) -> list[dict]:
    results = []
    for filename, image_bytes in files:
        result     = run_inspection(image_bytes, filename)
        inspection = crud.create_inspection(db, filename, "dashboard", result)
        results.append({**result, "inspection_id": inspection.id})
    return results
```

### D.2 Batch API Endpoint (`src/api/routes/batch.py`)

```python
from fastapi import APIRouter, UploadFile, Depends
from sqlalchemy.orm import Session
from src.inference.batch import run_batch
from src.db.session import get_db

router = APIRouter()

@router.post("/api/batch")
async def batch_inspect(images: list[UploadFile], db: Session = Depends(get_db)):
    files = [(f.filename, await f.read()) for f in images]
    results = run_batch(files, db)
    return {"count": len(results), "results": results}
```

### D.3 History API Endpoint (`src/api/routes/history.py`)

```python
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session
from src.db import crud
from src.db.session import get_db

router = APIRouter()

@router.get("/api/history")
def list_inspections(
    limit:     int          = Query(50, le=200),
    offset:    int          = 0,
    source:    str | None   = None,    # "chatbot" | "dashboard"
    pass_fail: str | None   = None,    # "PASS" | "FAIL"
    db:        Session      = Depends(get_db),
):
    return crud.get_inspections(db, limit, offset, source, pass_fail)

@router.get("/api/history/{inspection_id}")
def get_inspection(inspection_id: int, db: Session = Depends(get_db)):
    return crud.get_inspection_by_id(db, inspection_id)
```

### D.4 Next.js Dashboard Pages

**`/dashboard` — Batch Upload + Results Gallery**
- `BatchUploader` component: drag-and-drop multi-file zone; shows file count + total size
- On submit → POST `/api/batch` → streams progress via response chunks or polling
- `ProgressBar` shows per-image counter ("Inspecting 3 of 12...")
- `ResultGallery` renders CSS grid of `DefectCard` components
- `DefectCard` shows: annotated thumbnail, top class chip, Pass/Fail badge (green/red), severity bar
- Filterable `ResultsTable` below gallery: columns Date | Filename | Class | Confidence | Severity | Pass/Fail | Report
- "Export CSV" button downloads current filtered table
- "Download Report" button per row

**`/history` — Inspection History**
- `InspectionTable`: paginated server-side, with search by filename or class
- Columns: Date | Source | Filename | Top Class | Severity | Pass/Fail | Actions
- Click any row → navigate to `/history/[id]`

**`/history/[id]` — Single Inspection Detail**
- `InspectionDetail` component: full annotated image with `DefectOverlay` (Konva.js bboxes)
- Defect table: class | confidence | area (if Phase E)
- AI chatbot answer (if source = chatbot)
- "Download HTML Report" button

**`/chat` — Chatbot**
- See Phase C.5 above

---

## 🔁 Inference Pipeline (`src/inference/pipeline.py`)

```python
import cv2, numpy as np, uuid
from pathlib import Path

def run_inspection(image_bytes: bytes, filename: str) -> dict:
    # 1. Decode
    arr   = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)

    # 2. CLAHE enhancement
    clahe    = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(image)

    # 3. Classify + detect (models loaded at startup via lifespan event)
    classification = classifier.predict(enhanced)
    detections     = detector.predict(enhanced)

    # 4. Annotate and persist image
    annotated  = draw_detections(image, detections)
    save_name  = f"{uuid.uuid4().hex}_{filename}"
    save_path  = Path("outputs/uploads") / save_name
    cv2.imwrite(str(save_path), annotated)

    # 5. Severity + verdict
    severity  = compute_severity(classification, detections)
    pass_fail = "FAIL" if severity > 50 else "PASS"

    return {
        "image_path":          str(save_path),
        "annotated_image_url": f"/static/uploads/{save_name}",
        "top_class":           classification["top_class"],
        "top_confidence":      classification["top_confidence"],
        "all_classes":         classification["all_classes"],
        "detections":          detections,
        "severity_score":      severity,
        "pass_fail":           pass_fail,
    }
```

---

## 🔧 Phase E — Contour Analysis, Measurement & Report Polish (Week 9–11)

Add only after Phase D is stable. Gate criteria:
- Detection mAP is high enough for contour extraction to be meaningful
- Pixel-to-mm calibration assumptions are documented
- Phase D dashboard is working end-to-end

### E.1 Contour Extraction (`src/analysis/contour_extractor.py`)

```python
import cv2, numpy as np

def extract_defect_contours(image: np.ndarray, bbox: dict) -> list:
    roi      = image[bbox["y1"]:bbox["y2"], bbox["x1"]:bbox["x2"]]
    clahe    = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(roi)
    binary   = cv2.adaptiveThreshold(
        enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 2
    )
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours
```

### E.2 Physical Measurement (`src/analysis/distance_measure.py`)

```python
def measure_defect(contour, pixels_per_mm: float) -> dict:
    """pixels_per_mm established from calibration metadata — document assumptions."""
    area_px = cv2.contourArea(contour)
    return {
        "area_mm2":     area_px / (pixels_per_mm ** 2),
        "perimeter_mm": cv2.arcLength(contour, True) / pixels_per_mm,
    }
```

Measurements are flagged as **estimated** in reports unless calibration is verified.

### E.3 HTML Report (`src/report/generator.py`)

```python
from jinja2 import Environment, FileSystemLoader

class ReportGenerator:
    def generate_html(self, inspection: dict, output_path: str):
        env      = Environment(loader=FileSystemLoader("src/report/templates"))
        template = env.get_template("report.html")
        with open(output_path, "w") as f:
            f.write(template.render(**inspection))
```

Report contents: inspection metadata, Pass/Fail verdict, severity score, annotated image, defect table (class / confidence / area), AI chatbot answer, recommendations (monitor / repair / reject).

---

## 🗄️ Database Layer

SQLite for development. PostgreSQL migration path exists but is deferred until volume warrants it.

```python
# src/db/session.py
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
import os

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./solar_inspection.db")
engine       = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
```

### Tables

| Table | Purpose |
|---|---|
| `inspections` | One row per image; stores ML results, image path, AI answer |
| `chat_messages` | Full chat log; each turn optionally linked to an inspection |

### Key CRUD signatures (`src/db/crud.py`)

```python
def create_inspection(db, filename, source, result, user_question=None) -> Inspection
def update_inspection_answer(db, inspection_id, answer) -> None
def get_inspections(db, limit, offset, source=None, pass_fail=None) -> list[Inspection]
def get_inspection_by_id(db, inspection_id) -> Inspection | None
def get_recent_inspections(db, limit=20) -> list[Inspection]
def save_chat_message(db, role, content, inspection_id=None) -> ChatMessage
def get_chat_history(db, limit=100) -> list[ChatMessage]
```

---

## ⚙️ Tech Stack

| Layer | Technology | Notes |
|---|---|---|
| Python package manager | `uv` | Replaces pip + venv; `uv.lock` committed |
| Containerisation | Docker Compose | API + frontend only; training on host |
| ML — training | PyTorch + MPS + `timm` | `bfloat16`; never use CUDA GradScaler |
| ML — detection | Ultralytics YOLO | MPS-compatible |
| AI chatbot | OpenAI API | `gpt-4o-mini`; vision + text |
| Backend API | FastAPI + Uvicorn | Async, auto-docs at `/docs` |
| Database | SQLAlchemy + SQLite | Easy PostgreSQL swap via `DATABASE_URL` |
| Report | Jinja2 HTML | PDF via WeasyPrint deferred to Phase E |
| Frontend | **Next.js 15 + App Router** | TypeScript; replaces Vite/React |
| Frontend serving | Next.js standalone server | No nginx needed; rewrites proxy `/api/*` |
| UI Components | shadcn/ui + Tailwind CSS | |
| Charts | Recharts | |
| Image overlay | Konva.js | Bbox + contour canvas |
| Data fetching | SWR | Client-side cache for history/gallery |
| Preprocessing | OpenCV + Albumentations | |

**Deliberately deferred:**
- Redis / Celery — add only if synchronous batch processing proves too slow
- PostgreSQL — SQLite sufficient until data volume warrants migration
- CoreML export — optimisation pass after the baseline is solid and demo is polished

---

## 📦 Dependencies

Managed via `uv` and `pyproject.toml`. To add or remove:

```bash
uv add <package>          # production dep → updates pyproject.toml + uv.lock
uv add --dev <package>    # dev dep (tests, notebooks, linting)
uv sync                   # re-sync .venv after manual edits
```

Frontend deps managed normally via `npm` inside `frontend/`.

---

## 📅 Revised Timeline

| Phase | Duration | Key Gate |
|---|---:|---|
| A — Dataset audit + full setup | 1–2 weeks | Labels confirmed, Docker boots, DB schema ready |
| B — MVP model baseline | 2–3 weeks | Model trained + eval; 10 failure cases documented |
| C — AI chatbot + single-image API | 2 weeks | Chat endpoint live; results persisted in DB |
| D — Next.js batch dashboard | 2 weeks | Multi-upload gallery + history page working |
| E — Contour + measurement + report | 2 weeks | HTML report downloadable; calibration noted |
| Cleanup + demo polish | 1 week | README, tests passing, demo video |
| **Total** | **~12 weeks** | |

---

## ✅ MVP Definition

The project is demo-ready when all of the following pass:

- [ ] Validated dataset split with documented class counts
- [ ] One trained baseline model (classification or detection)
- [ ] Single-image chatbot: upload image + question → AI answer saved to DB
- [ ] Batch dashboard: upload N images → annotated gallery → all saved to DB
- [ ] History page: browse all past inspections from DB
- [ ] Chatbot history query: "show me failures last week" reads DB and answers correctly
- [ ] HTML report generated and downloadable per inspection
- [ ] Inference on one image < 2 seconds on M5 (host, MPS)
- [ ] `docker compose up --build` starts the full stack (API + Next.js frontend)
- [ ] `uv sync` reproduces the Python environment from `uv.lock` on a clean machine

---

## 📏 Success Metrics

**Model:**
- Macro F1 > 0.80 (classification) or mAP@50 > 0.70 (detection) on held-out test set
- At least 10 failure cases reviewed and documented

**System:**
- Single-image inference < 2 s on M5 host
- Chatbot response (image + text) < 5 s end-to-end
- Batch of 20 images completes in < 60 s
- All inspections retrievable from DB with correct metadata

**Product:**
- Chatbot correctly answers a history question ("what was my worst result this month?")
- Report downloads from the dashboard
- `docker compose up --build` works on a fresh clone with only a `.env` file

---

## 🏆 Deliverables

| # | Deliverable | Format |
|---|---|---|
| 1 | EDA + dataset audit | Jupyter Notebook |
| 2 | Trained baseline model | `.pt` checkpoint + `configs/*.yaml` |
| 3 | Inference pipeline | `src/inference/pipeline.py` |
| 4 | AI chatbot endpoint | FastAPI + OpenAI SDK |
| 5 | Inspection database | SQLite (SQLAlchemy ORM) |
| 6 | Next.js batch dashboard | `/dashboard` page |
| 7 | Inspection history page | `/history` + `/history/[id]` pages |
| 8 | AI chatbot page | `/chat` page |
| 9 | HTML inspection report | Jinja2 template |
| 10 | REST API with auto-docs | FastAPI + OpenAPI (`/docs`) |
| 11 | Docker Compose stack | `docker-compose.yml` + Dockerfiles |
| 12 | Reproducible environment | `pyproject.toml` + `uv.lock` |
| 13 | Portfolio README | GitHub Markdown |

---

## 🚀 Getting Started

### Local development (training + notebooks — MPS active)

```bash
# 1. Install uv (once)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Clone and install
git clone https://github.com/yourname/solar-el-defect
cd solar-el-defect
uv sync --extra dev

# 3. Environment
cp .env.example .env
# Edit .env → set OPENAI_API_KEY=sk-...

# 4. Init DB
uv run python -c "
from src.db.models import Base; from src.db.session import engine
Base.metadata.create_all(engine); print('DB ready.')
"

# 5. Verify MPS
uv run python -c "import torch; print(torch.backends.mps.is_available())"

# 6. Dataset audit
uv run jupyter notebook notebooks/01_eda.ipynb

# 7. Train baseline (runs on MPS)
uv run python src/models/classifier.py --config configs/classification.yaml

# 8. Run tests
uv run pytest tests/ -v

# 9. Start API only (no Docker)
uv run uvicorn src.api.main:app --reload --port 8000

# 10. Start Next.js frontend only
cd frontend && npm install && npm run dev
# → http://localhost:3000
```

### Full stack with Docker

```bash
docker compose up --build
# API:      http://localhost:8000/docs
# Frontend: http://localhost:3000
```

### `.env.example`

```bash
OPENAI_API_KEY=sk-...
DATABASE_URL=sqlite:///./solar_inspection.db
OUTPUTS_DIR=./outputs
```

---

## 📚 References

- **PVEL-AD Dataset:** Pollard et al., "PVEL-AD: A Large-Scale Open-World Dataset for Photovoltaic Cell Anomaly Detection" (2022)
- **YOLOv11:** Ultralytics, 2024
- **DINOv2:** Oquab et al., "DINOv2: Learning Robust Visual Features without Supervision", Meta AI (2023)
- **OpenAI API:** https://platform.openai.com/docs
- **timm:** Ross Wightman, PyTorch Image Models
- **Next.js App Router:** https://nextjs.org/docs/app
- **uv:** https://docs.astral.sh/uv

---

*Generated: 2026-06-03 | Based on PLAN.md + PLAN_UPDATE.md | Hardware: Apple M5 + 16GB RAM | Stack: Python + uv + PyTorch + FastAPI + OpenAI + Next.js 15 + SQLite + Docker Compose*
