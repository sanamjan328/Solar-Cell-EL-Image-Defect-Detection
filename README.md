# Solar EL Defect Inspection Platform

Full-stack inspection workflow for EL solar-cell images with a dual-model
pipeline, FastAPI backend, Next.js frontend, persisted history/chat, HTML
reports, and contour-based Phase E analysis.

## What is included

- `src/inference/pipeline.py`: CLAHE -> classification -> detection -> contour analysis -> severity
- `src/api/main.py`: FastAPI app with inspect, batch, chat, history, and reports
- `frontend/`: Next.js dashboard, chat, and history views
- `src/report/generator.py`: Jinja2 HTML report generation
- `src/analysis/`: contour extraction and measurement helpers
- `docker-compose.yml`: demo-oriented API + frontend runtime

## Local setup

```bash
uv sync --group notebook --group cv --group ml --group detection --group api --group report --group dev
cp .env.example .env
uv run pytest tests/ -v
uv run uvicorn src.api.main:app --reload --port 8000
```

In another terminal:

```bash
cd frontend
npm install
npm run dev
```

## Docker

```bash
docker compose up --build
```

- API docs: `http://localhost:8000/docs`
- Frontend: `http://localhost:3000`

## Runtime notes

- Training runs on the host with MPS when available.
- Docker is intended for API/frontend runtime, not training.
- `configs/app.yaml` should point at real classifier/detector weights before demo use.
- Contour measurements are pixel-based until a calibration factor is introduced.
