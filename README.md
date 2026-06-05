# Solar EL Defect Inspection Platform

Full-stack platform for automated inspection of solar cell
Electroluminescence (EL) images. A dual-model ML pipeline (EfficientNet
classifier + YOLOv11 detector) analyses each image, assigns a severity score,
and drives a Next.js dashboard, an AI chatbot, persisted inspection history,
and HTML reports.

---

## Features

- **Single-image & batch inspection** — upload via dashboard or REST API
- **Dual-model pipeline** — CLAHE → classify (12 defect classes) → YOLO detect → contour analysis → severity score → PASS/FAIL
- **AI chatbot** — GPT-4o-mini interprets results with vision; text-only mode answers trend questions with structured DB tool calls
- **Inspection history** — paginated table with search, status filter, bulk delete
- **Date-filtered chat recovery** — chat starts clean; recover past conversations filtered by year / month / day
- **HTML reports** — per-inspection Jinja2 report, downloadable from the history detail page
- **Docker deployment** — single `docker compose up --build`

---

## Quick Start

### 1. Prerequisites

- Python 3.12 with [`uv`](https://github.com/astral-sh/uv)
- Node.js 20+
- An [OpenAI API key](https://platform.openai.com/account/api-keys) (for the chatbot)

### 2. Environment

```bash
cp .env.example .env
# Open .env and replace sk-... with your real OpenAI key
```

### 3. Backend

```bash
uv sync --group notebook --group cv --group ml --group detection --group api --group report --group dev
uv run pytest tests/ -v                          # verify everything passes
uv run uvicorn src.api.main:app --reload --port 8000
```

### 4. Frontend (separate terminal)

```bash
cd frontend
npm install
npm run dev   # http://localhost:3000
```

API docs: `http://localhost:8000/docs`

---

## Docker

```bash
docker compose up --build
```

| Service | URL |
|---|---|
| Frontend | http://localhost:3000 |
| API + docs | http://localhost:8000/docs |

> **Apple Silicon note:** Training must run on the host (MPS is unavailable inside Docker). The containers are for API/frontend runtime only.

---

## Project Structure

```
configs/
  app.yaml                  Model paths, severity thresholds, device
data-set/                   EL2021 dataset (2 624 images, 12 defect classes)
docker/api/Dockerfile
docker-compose.yml
frontend/
  src/
    app/                    Next.js App Router pages (/, /dashboard, /chat, /history, /history/[id])
    components/
      chat/                 ChatWindow, MessageBubble, ChatInput, InspectionCard
      dashboard/            BatchUploader, SingleImageInspect, ResultGallery, ResultsTable
      history/              InspectionTable (with bulk delete), InspectionDetail
      layout/               Sidebar, TopBar
      shared/               PassFailBadge, SeverityBar, DefectOverlay, ConfidenceChip
    hooks/                  useChat, useInspections
    lib/                    api.ts, types.ts, utils.ts
notebooks/                  01_eda → 05_evaluation (Phase A, completed)
outputs/
  models/                   classification_baseline_efficientnet_b0.pt
  runs/el2021_detection_baseline/  YOLOv11 weights
src/
  analysis/                 Contour extraction + pixel distance measurement
  api/
    main.py                 FastAPI app factory (load_dotenv → init_db → load models)
    routes/                 health, inspect, batch, chat, history, reports
    schemas.py              Pydantic v2 request/response models
  chatbot/
    agent.py                chat_with_image, chat_text_only (Chat Completions API)
    memory.py               DB context builder for chatbot prompts
    tools.py                OpenAI function-calling tool definitions
  data/                     PyTorch Dataset, augmentation, DataLoader factory
  db/
    models.py               SQLAlchemy ORM: Inspection, ChatMessage
    session.py              Engine factory, init_db, runtime migrations
    crud.py                 All DB read/write helpers
  inference/
    pipeline.py             Single-image pipeline (CLAHE → classify → detect → annotate → severity)
    batch.py                Batch loop over pipeline.run()
    severity.py             Weighted severity scoring with per-class weights
  models/                   classifier.py (timm), detector.py (Ultralytics YOLO)
  report/generator.py       Jinja2 HTML report generation
tests/                      conftest, test_api, test_crud, test_pipeline
```

---

## API Reference

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Liveness probe |
| POST | `/api/inspect` | Single-image inspection (multipart/form-data) |
| POST | `/api/batch` | Batch inspection |
| POST | `/api/chat` | Chatbot turn — `message` + optional `image` (multipart) |
| GET | `/api/chat/history` | Chat messages; params: `limit`, `inspection_id`, `year`, `month`, `day` |
| GET | `/api/history` | Paginated inspections; params: `limit`, `offset`, `source`, `pass_fail` |
| DELETE | `/api/history` | Bulk delete — body: `{"ids": [1, 2, 3]}` |
| GET | `/api/history/{id}` | Single inspection record |
| GET | `/api/reports/{id}` | HTML report |

---

## Configuration (`configs/app.yaml`)

```yaml
classifier_checkpoint: outputs/models/classification_baseline_efficientnet_b0.pt
classifier_arch: efficientnet_b0

detector_weights: outputs/runs/el2021_detection_baseline/weights/best.pt
detector_conf: 0.25

device: mps          # mps | cpu | 0 (CUDA)

severity_threshold: 50.0
severity_detection_weight: 0.6
severity_classification_weight: 0.4
```

Set either path to `null` to disable that model (pipeline continues with the other).

---

## Environment Variables (`.env`)

| Variable | Required | Default | Description |
|---|---|---|---|
| `OPENAI_API_KEY` | Yes | — | OpenAI key for the chatbot (`sk-proj-...`) |
| `DATABASE_URL` | No | `sqlite:///./solar_inspection.db` | SQLAlchemy URL — swap for PostgreSQL in production |
| `OUTPUTS_DIR` | No | `./outputs` | Root for uploads, models, runs |

---

## Hardware

Training is tested on **Apple M5 (MPS)**. Key MPS notes:

```python
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Mixed precision — use torch.autocast, NOT GradScaler
with torch.autocast(device_type="mps", dtype=torch.bfloat16):
    outputs = model(inputs)

# DataLoader
DataLoader(dataset, num_workers=4, pin_memory=False)
```

---

## Development Commands

```bash
# Lint
uv run ruff check .
uv run ruff check . --fix

# Type check
uv run mypy src/

# Tests
uv run pytest tests/ -v

# Add a dependency
uv add <package>
uv add --dev <package>
```

---

## Roadmap

- [ ] Upgrade classifier to EfficientNet-B4 / DINOv2
- [ ] Calibrated px → mm contour measurements
- [ ] PDF export (WeasyPrint)
- [ ] PostgreSQL support for multi-node deployment
- [ ] CI/CD (GitHub Actions)
