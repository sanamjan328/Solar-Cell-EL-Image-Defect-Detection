# PLAN Update and Review

**Source reviewed:** `/Users/sanamjan/LLMs_projects/solar-system/references-doc/PLAN.md`  
**Review date:** 2026-06-01

## Overall Comment

The original plan is ambitious, well-structured, and portfolio-friendly. It does a good job of connecting computer vision, deep learning, measurement, reporting, and a product-style dashboard into one coherent project. That said, it currently reads like a full production roadmap rather than a realistic execution plan for a single developer working on a MacBook with 16GB RAM.

The biggest improvement opportunity is to make the delivery sequence more practical:

- Start with a narrow, demonstrable MVP.
- Validate the dataset and label structure before locking model choices.
- Defer expensive or optional components until the classification and detection baselines are proven.
- Separate "portfolio demo" goals from "production-grade" goals.

## What Is Strong in the Current Plan

- Clear end-to-end vision from raw data to user-facing inspection output.
- Good separation of project phases.
- Strong emphasis on explainability and measurable outputs.
- Good inclusion of both classical CV and deep learning components.
- Sensible choice of Python, PyTorch, FastAPI, and a lightweight dashboard stack.

## Main Risks and Corrections

### 1. Scope is too broad for the first pass

The current plan combines:

- 12-class classification
- object detection
- segmentation / contour extraction
- physical measurement
- PDF/HTML reporting
- dashboard
- optimization / CoreML export

This is a lot for one project. The safest path is to treat this as three layers:

- **MVP:** classification or detection + basic visualization
- **V2:** contour extraction + measurements + report generation
- **V3:** dashboard polish, batch processing, export, deployment optimization

### 2. Dataset assumptions need validation first

Before building around "12-class classification" and detection together, confirm:

- exact label taxonomy
- whether labels are image-level, box-level, mask-level, or mixed
- class counts and imbalance severity
- whether physical measurement is meaningful from the available annotations and image geometry

If the dataset is weak on localization labels, object detection and contour extraction may need to be framed as derived tasks rather than core tasks.

### 3. Hardware/runtime assumptions should be simplified

For Apple Silicon, the plan should assume:

- training will be memory-constrained
- some third-party models and training recipes may not be equally stable on `mps`
- mixed precision and compilation gains may vary by model and library version

Also, this code snippet in the original plan should be corrected conceptually:

```python
scaler = torch.cuda.amp.GradScaler()
```

That is CUDA-specific and should not be treated as the MPS path. The plan should avoid promising CUDA AMP patterns unless they are explicitly reworked for Apple Silicon support.

### 4. Docker should not be the default local inference path

For an Apple Silicon portfolio app, local development is usually simpler if:

- training runs directly on the host machine
- model inference for the demo also runs on the host machine
- Docker is optional for non-GPU-serving pieces only

Depending on the runtime stack, Docker can complicate MPS-backed inference rather than simplify it.

### 5. Redis/Celery is probably premature

For a first high-quality version, background processing can be handled later. A simpler path is:

- synchronous single-image inspection first
- async job queue only if batch mode is actually needed

This reduces architecture complexity without weakening the portfolio value.

### 6. Physical distance measurement needs explicit calibration rules

Distance-to-edge and area-in-mm only make sense if the plan defines:

- how the cell boundary is detected
- how pixel-to-mm calibration is established
- what assumptions hold for image scale, orientation, and cropping

Without that, these measurements may look precise but be unreliable.

## Recommended Updated Project Strategy

## Phase A — Project Framing and Dataset Validation

**Goal:** confirm the problem formulation before writing modeling code.

Deliverables:

- dataset audit notebook
- label taxonomy summary
- sample visualization sheet
- task feasibility decision:
  - image classification only
  - detection only
  - or classification + detection

Success criteria:

- clear mapping of labels and annotation formats
- class counts known
- train/val/test split strategy documented
- risks logged before model training begins

## Phase B — MVP Modeling

**Recommended MVP:** start with one of these, not both at once.

Option 1:
- image-level defect classification baseline

Option 2:
- object detection baseline if localization labels are already clean and sufficient

Recommended baseline stack:

- `timm` model for classification
- Ultralytics YOLO for detection only if labels are ready
- one strong baseline model first
- one backup model second

Success criteria:

- reproducible training pipeline
- validation metrics tracked
- confusion matrix or PR curves generated
- annotated prediction examples exported

## Phase C — Inspection Output Layer

After the baseline works, add:

- prediction visualization
- defect summary table
- confidence scores
- saved annotated images
- lightweight HTML report

This phase already creates a strong portfolio artifact without needing full contour analysis.

## Phase D — Measurement and Contour Analysis

Only add this phase if:

- detections are accurate enough
- cell boundaries can be estimated reliably
- calibration assumptions are documented

Recommended approach:

- classical CV first
- fallback to promptable segmentation only for hard cases
- clearly label measurements as estimated unless calibration is guaranteed

## Phase E — Dashboard and Productization

Build the UI after the model output schema stabilizes.

Recommended dashboard scope for the first version:

- single image upload
- annotated output image
- defects table
- confidence and class summary
- report download

Defer these unless the earlier phases are solid:

- batch processing
- historical analytics
- Redis/Celery
- Docker Compose orchestration
- PostgreSQL migration

## Recommended Timeline Revision

The original 13-week timeline is possible only if everything goes smoothly. A more realistic version is:

| Phase | Duration | Notes |
|---|---:|---|
| Dataset audit + setup | 1-2 weeks | Validate labels and splits before architecture choices |
| MVP model baseline | 2-3 weeks | Classification or detection first |
| Evaluation + error analysis | 1 week | Hard requirement before adding features |
| Report output + API | 1-2 weeks | Lightweight but demo-ready |
| Contours + measurement | 1-2 weeks | Only if calibration is viable |
| Dashboard | 2 weeks | Keep first version narrow |
| Optimization + cleanup | 1 week | README, tests, packaging, demo polish |

## Architecture Update

The original folder structure is good, but the implementation plan should prioritize this simplified core:

```text
solar-el-defect/
├── data/
├── notebooks/
├── src/
│   ├── data/
│   ├── models/
│   ├── inference/
│   ├── analysis/
│   ├── report/
│   └── api/
├── configs/
├── outputs/
├── tests/
└── README.md
```

Suggested adjustments:

- Add `src/inference/` for end-to-end prediction orchestration.
- Add `src/api/` instead of mixing backend code under dashboard concerns.
- Keep the frontend separate only once API contracts are stable.
- Treat `dashboard/` as optional until the backend prediction flow is reliable.

## Technical Update Recommendations

### Model selection

Keep the plan flexible rather than committing too early to many models.

Recommended approach:

- Pick 1 baseline + 1 stronger candidate per task.
- Do not commit to five classification architectures in the first pass.
- Add advanced models only after benchmarking one conventional baseline.

### Evaluation

Add these review points explicitly:

- failure case gallery
- false-positive / false-negative review
- per-class support counts next to metrics
- calibration confidence notes for physical measurements

### Reproducibility

Add the following to the plan:

- fixed random seeds
- config-driven experiments
- experiment log table
- model artifact naming convention
- saved validation predictions per run

### Reporting

For the first version, prioritize HTML before PDF if time is tight. HTML reports are easier to iterate on and good enough for demo and portfolio usage.

## Recommended MVP Definition

If the goal is to finish a strong portfolio project reliably, define MVP as:

- validated dataset split
- one trained baseline model
- one inference pipeline
- one API endpoint
- one simple UI or notebook demo
- one exported report format

That is already enough to demonstrate:

- data understanding
- model training
- evaluation discipline
- applied CV workflow
- product thinking

## Suggested Success Metrics

Instead of only listing model metrics, track project-level success metrics too:

- reproducible training from config
- inference on one image in under 2 seconds on local hardware
- report generation from one prediction run
- at least 10 reviewed failure cases
- clear README with setup, results, and limitations

## Final Recommendation

The plan should move from "build everything" to "build the smallest convincing end-to-end system, then layer sophistication only where it proves useful." That change will improve execution speed, reduce technical risk, and make the final portfolio piece feel more intentional and credible.

In short:

- Keep the vision.
- Narrow the MVP.
- Validate the dataset before locking the task definition.
- Delay contour, measurement, and distributed app complexity until the model baseline is strong.
- Optimize for a complete, polished demo rather than maximum component count.

## Proposed Next Step

The next document after this should be an implementation checklist with concrete tasks for:

- dataset audit
- split generation
- baseline training
- evaluation report
- inference packaging
- API wiring
- UI/report integration
