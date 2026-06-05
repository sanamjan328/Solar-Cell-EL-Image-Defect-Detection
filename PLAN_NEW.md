# Solar EL Defect Inspection Platform — Implementation Plan

This document tracks what has been built, the decisions made along the way,
and what remains to be done.

---

## Architecture Overview

```
data-set/          ← EL2021 dataset (2,624 grayscale PNGs, 12 defect classes)
notebooks/         ← Phase A EDA & training notebooks (completed)
outputs/           ← Trained model weights + run artifacts
src/               ← Python backend (FastAPI + ML pipeline)
frontend/          ← Next.js 15 App Router UI
configs/           ← app.yaml (model paths, thresholds, device)
tests/             ← pytest suite
docker/            ← API Dockerfile
docker-compose.yml ← API + frontend services
```

---

## Phases

### Phase A — Dataset Audit & Baselines ✅

| Notebook | Status | Output |
|---|---|---|
| `01_eda.ipynb` | Done | Class distribution, image stats, label format confirmed binary |
| `02_preprocessing.ipynb` | Done | CLAHE pipeline + Albumentations augmentation |
| `03_classification.ipynb` | Done | EfficientNet-B0 baseline trained |
| `04_detection.ipynb` | Done | YOLOv11-m detection baseline trained |
| `05_evaluation.ipynb` | Done | Error analysis, confusion matrix |

**Key finding:** `labels.csv` is binary (defective / non-defective) at the image
level. The 12 defect classes are defined in the YOLO annotation set, not the CSV.

**Trained artifacts:**
- `outputs/models/classification_baseline_efficientnet_b0.pt`
- `outputs/runs/el2021_detection_baseline/weights/best.pt`

---

### Phase B — Inference Pipeline ✅

**File:** `src/inference/pipeline.py`

Single-image flow: `bytes → CLAHE → classify → YOLO detect → annotate → severity → dict`

- `Pipeline.from_yaml("configs/app.yaml")` — loads both models once at startup
- `pipeline.run(image_bytes, filename)` — returns a result dict consumed by every API route and the chatbot
- Annotated images written to `outputs/uploads/<uuid>_<filename>.jpg` and served at `/static/uploads/`

**Severity scoring** (`src/inference/severity.py`):
- Per-class severity weights (e.g. `short_circuit=10`, `crack=9`, `scratch=3`)
- Blended score: `0.6 × detection_score + 0.4 × classification_score`
- `severity_score` 0–100; `pass_fail = "FAIL" if score > 50 else "PASS"`
- Configurable in `configs/app.yaml` via `severity_*` keys

**Batch processing** (`src/inference/batch.py`): loops `pipeline.run()` over a list of images.

---

### Phase C — Backend API ✅

**File:** `src/api/main.py` — FastAPI app factory with lifespan (DB init + model pre-load).

**Key fix applied:** `load_dotenv()` is called at the very top of `main.py`, before any local imports that read env vars at module level (e.g. `session.py` reads `DATABASE_URL` on import).

#### Routes

| Method | Path | Handler | Description |
|---|---|---|---|
| GET | `/health` | `health.py` | Liveness probe — reports classifier/detector/DB status |
| POST | `/api/inspect` | `inspect.py` | Single-image inspection, persists to DB |
| POST | `/api/batch` | `batch.py` | Multi-image batch, returns aggregate stats |
| POST | `/api/chat` | `chat.py` | Chatbot turn (with or without image) |
| GET | `/api/chat/history` | `chat.py` | Persisted chat messages; filterable by `year`, `month`, `day`, `inspection_id` |
| GET | `/api/history` | `history.py` | Paginated inspection list; filterable by `source`, `pass_fail` |
| DELETE | `/api/history` | `history.py` | Bulk delete inspections by ID list `{"ids":[...]}` |
| GET | `/api/history/{id}` | `history.py` | Full inspection record |
| GET | `/api/reports/{id}` | `reports.py` | Serve HTML inspection report |

#### Database (`src/db/`)

- **`models.py`** — `Inspection` (one row per image) and `ChatMessage` (full chat log linked to inspections)
- **`session.py`** — SQLite by default; swap via `DATABASE_URL` env var for PostgreSQL. Runtime migration for new JSON columns via `PRAGMA table_info`.
- **`crud.py`** — all read/write operations including:
  - `create_inspection`, `get_inspections`, `get_inspection_by_id`, `get_recent_inspections`
  - `delete_inspections(db, ids)` — bulk delete by ID list
  - `get_chat_history(db, year, month, day)` — date-filterable chat history
  - `update_inspection_answer`, `update_inspection_report`
  - `save_chat_message`, `get_chat_messages_for_inspection`

#### Schemas (`src/api/schemas.py`)

- `InspectionRecord` — full ORM row serialisation (Pydantic v2, `from_attributes=True`)
- `HistoryListResponse` — paginated list
- `DeleteInspectionsRequest` / `DeleteInspectionsResponse` — bulk delete contract
- `BatchResponse`, `ChatImageResponse`, `ChatTextResponse`

---

### Phase D — Chatbot Agent ✅

**Files:** `src/chatbot/agent.py`, `src/chatbot/tools.py`, `src/chatbot/memory.py`

#### API

Uses the **OpenAI Chat Completions API** (`client.chat.completions.create`) — universally compatible with all API key types and openai SDK ≥ 1.x.

> **Note:** An earlier version used the Responses API (`client.responses.create`, openai ≥ 2.x). This was changed to Chat Completions to fix 401 authentication errors and broaden key compatibility.

**Model:** `gpt-4o-mini`

#### Two entry points

| Function | Trigger | Behaviour |
|---|---|---|
| `chat_with_image(image_bytes, filename, question, db)` | Image uploaded to chatbot | Runs pipeline → builds vision message with base64 image → calls GPT-4o-mini → persists inspection + chat turns |
| `chat_text_only(message, db)` | Text-only chatbot message | Fetches recent inspection context → calls GPT-4o-mini with tool use → persists chat turns |

#### Tool use (text-only path)

`tools.py` defines four Chat Completions format tools:

| Tool | Purpose |
|---|---|
| `get_inspections_summary` | Aggregate stats: counts, pass rate, avg severity, top classes |
| `get_inspections_by_class` | Filter inspections by defect class name |
| `get_inspections_by_date` | Filter by date range with optional pass/fail filter |
| `get_inspection_detail` | Full record for one inspection by ID |

**Strict mode fix:** All optional parameters use nullable types (`["string", "null"]`) and appear in `required`, as demanded by OpenAI's `strict: true` schema validation.

#### Key validation

`get_client()` detects and rejects:
- Missing key (empty `OPENAI_API_KEY`)
- Placeholder value `sk-...` from `.env.example`
- Extra whitespace (stripped before validation)

---

### Phase E — Contour Analysis ✅

**Files:** `src/analysis/contour_extractor.py`, `src/analysis/distance_measure.py`

- CLAHE → threshold → `cv2.findContours` → bounding-box and area measurements per region
- `AnalysisSummary` / `ContourItem` schema returned in pipeline result and stored in `inspections.analysis_summary` JSON column
- Pixel-based measurements; calibration factor (px→mm) deferred until a physical reference is available

---

### Phase F — Report Generation ✅

**File:** `src/report/generator.py`

- Jinja2 HTML report per inspection
- Served by `GET /api/reports/{id}`
- Report path stored back to the `inspections.report_path` column via `update_inspection_report()`
- PDF export (WeasyPrint) deferred

---

### Phase G — Frontend ✅

**Stack:** Next.js 15 App Router · TypeScript · Tailwind CSS · shadcn/ui · SWR

API calls proxied by Next.js rewrites: `/api/*` → FastAPI at `http://localhost:8000` (dev) / `http://api:8000` (Docker).

#### Pages

| Route | Component(s) | Description |
|---|---|---|
| `/` | `page.tsx` | Landing / redirect |
| `/dashboard` | `DashboardClient`, `SingleImageInspect`, `BatchUploader`, `ResultGallery`, `ResultsTable` | Single-image and batch inspection; result gallery with defect overlay |
| `/chat` | `ChatWindow`, `MessageBubble`, `ChatInput`, `InspectionCard` | AI chatbot with vision upload |
| `/history` | `InspectionTable` | Paginated inspection history with search, filter, multi-select delete |
| `/history/[id]` | `InspectionDetail` | Full inspection detail with annotated image and report download |

#### Shared components

- `PassFailBadge` — PASS/FAIL coloured chip
- `SeverityBar` — 0–100 progress bar with colour gradient
- `ConfidenceChip`, `DefectOverlay` — per-detection UI elements

#### Hooks and API client

- `useInspections(params)` — SWR hook for paginated history; exposes `mutate()` for cache invalidation after delete
- `useChat()` — session-scoped chat state; **no auto-load of past messages** (clean start); `loadHistory({year, month, day})` fetches DB messages on demand; `clearHistory()` wipes the recovered block

#### Key features

**Inspection History — bulk delete**
- Checkbox column per row + select-all header checkbox
- "Delete N selected" button (Trash2 icon, red, appears only when ≥1 row selected)
- `window.confirm` guard before the `DELETE /api/history` call
- SWR `mutate()` refresh after deletion; selected rows highlighted with `bg-accent/20`

**Chat — clean start + date-filtered history recovery**
- Chat page opens empty every time (no automatic history load)
- Collapsible "Recover history" bar with Year / Month / Day selectors
- On "Load": fetches `GET /api/chat/history?year=&month=&day=` and renders recovered messages above current session with a dashed divider
- `×` button clears the recovered block without affecting the current session

---

### Phase H — Docker & Infrastructure ✅

- `docker/api/Dockerfile` — Python API image
- `frontend/Dockerfile` — Next.js production image
- `docker-compose.yml` — `api` (port 8000, `env_file: .env`) + `frontend` (port 3000, `depends_on: api`)
- `docker-compose.override.yml` — hot-reload mounts for development
- **Training is always host-side** (MPS unavailable inside Docker on Apple Silicon)

---

## Bug Fixes Applied

| Issue | Root Cause | Fix |
|---|---|---|
| 401 from OpenAI despite key being set | `load_dotenv()` only in `agent.py`; `session.py` read `DATABASE_URL` before dotenv loaded | `main.py` now calls `load_dotenv()` before all local imports |
| Placeholder key `sk-...` passed empty-check | Non-empty string bypassed `if not api_key:` | `get_client()` explicitly detects and rejects the placeholder value |
| Chat Completions vs Responses API | Code used `client.responses.create()` (openai v2 Responses API); caused 401 on some key types | Switched to `client.chat.completions.create()` universally |
| Tools schema rejected by OpenAI strict mode | Optional params missing from `required`; Responses API tool format used with Chat Completions | All optional params made nullable + added to `required`; tool defs reformatted to Chat Completions structure |
| Cached bad OpenAI client after key fix | `@lru_cache` on `get_client()` preserved stale client across restarts | `@lru_cache` removed; client created fresh per call |
| Duplicate key warning in ResultsTable | Row key used unstable array index | Switched to stable `r.id`-based key |

---

## What Remains

| Item | Priority | Notes |
|---|---|---|
| Upgrade classifier to EfficientNet-B4 or DINOv2 | High | Current B0 baseline is functional but not production-grade |
| Calibrated px→mm measurements | Medium | Need a physical reference card or known cell dimensions |
| PDF export (WeasyPrint) | Low | HTML reports work; PDF deferred |
| PostgreSQL migration | Low | SQLite fine for single-node; add `DATABASE_URL` for Postgres |
| CI/CD pipeline | Low | No GitHub Actions yet |
| Redis/Celery for async batch | Low | Only needed if synchronous processing proves too slow at scale |
