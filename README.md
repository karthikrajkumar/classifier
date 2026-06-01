# Canvas Intent Classifier

Non-LLM **ask vs agent** intent service for the **reinvention.ai (r.ai) Canvas BFF**. It classifies each user message and tells Canvas whether to **nudge a mode switch** when someone moves from **journey planning** (Ask) to **implementation** (Agent).

| Mode | User intent | Example |
|------|-------------|---------|
| **ask** | Information, explanation, planning | "What is a journey in Canvas?" |
| **agent** | Execution, mutation, building | "Implement the journey we drafted" |

Inference is **microsecond-scale**, **deterministic**, and **does not call an LLM**.

---

## Table of contents

1. [Product context: journeys and mode nudges](#product-context-journeys-and-mode-nudges)
2. [How classification works](#how-classification-works)
3. [Project structure](#project-structure)
4. [Prerequisites](#prerequisites)
5. [Quick start](#quick-start)
6. [Configuration](#configuration)
7. [Training the model](#training-the-model)
8. [Running the API](#running-the-api)
9. [API reference](#api-reference)
10. [Canvas BFF integration](#canvas-bff-integration)
11. [Testing](#testing)
12. [Docker](#docker)
13. [Deployment](#deployment)
14. [Improving the model](#improving-the-model)
15. [Troubleshooting](#troubleshooting)

---

## Product context: journeys and mode nudges

In r.ai, users work in **Canvas** with two modes:

1. **Ask mode** — chat-first planning: users describe a **journey** (mapped to a **plan**) without executing changes.
2. **Agent mode** — the system **implements** the plan (code, infra, connectors, workflows).

Typical flow:

```
User in Ask mode → creates journey via chat → plan is outlined
       ↓
User says "implement the journey" / "build what we planned"
       ↓
Classifier: confident_agent + current_mode=ask → nudge_to=agent
       ↓
Canvas UI: "Switch to Agent mode to implement?"
```

The classifier only returns a **hint** (`nudge_to`). Canvas owns the actual prompt UX.

**Safety:** Nudges fire only in **confident** zones. Ambiguous messages (`0.35 < P(agent) < 0.65`) never trigger a nudge, so borderline wording does not spam the user.

---

## How classification works

```
User text
    → TF-IDF (word 1–2 grams + char 3–5 grams)
    → Logistic regression (calibrated P(agent))
    → label + zone + optional nudge
```

| Zone | P(agent) | Nudge when `current_mode=ask` |
|------|----------|-------------------------------|
| `confident_ask` | ≤ 0.35 | None |
| `ambiguous` | 0.35 – 0.65 | None |
| `confident_agent` | ≥ 0.65 | `agent` |

Symmetric logic applies when `current_mode=agent` and the message is confidently informational (`nudge_to=ask`).

Default backend: **logistic regression** (`INTENT_CLASSIFIER_BACKEND=logreg`). Optional: calibrated linear SVM (`svm`).

---

## Project structure

```
project-intent/
├── app/
│   ├── main.py                 # FastAPI app factory + legacy routes
│   ├── config.py               # Settings (env: INTENT_*)
│   ├── dependencies.py         # DI: classifier service
│   ├── api/v1/
│   │   ├── router.py
│   │   └── endpoints/
│   │       ├── classify.py     # POST /classify-intent
│   │       └── health.py       # GET /health
│   ├── core/lifespan.py        # Load model once at startup
│   ├── schemas/intent.py       # Pydantic models
│   └── ml/
│       ├── classifier.py       # IntentClassifier (train/predict/nudge)
│       ├── service.py          # Bootstrap load/train + classify()
│       └── data/synthetic.py   # TRAIN_DATA, TEST_DATA, NUDGE_SCENARIOS
├── scripts/
│   ├── train.py                # Fit model → artifacts/
│   └── evaluate.py             # Held-out accuracy + nudge checks
├── tests/
│   ├── test_classifier.py
│   └── test_api.py
├── artifacts/
│   └── intent_model.joblib     # Trained artifact (gitignored)
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── pyproject.toml
├── requirements.txt
├── .env.example
└── README.md
```

**Design choices**

- Model loaded **once** in the lifespan handler (never per request).
- **Artifacts** live under `artifacts/`; ship the `.joblib` file in CI/CD or bake it in Docker.
- **Synthetic data** in `app/ml/data/synthetic.py` until real labeled Canvas logs exist.

---

## Prerequisites

- **Python 3.11+** (3.13 tested)
- pip

If `pip install` hangs on `pkgs.dev.azure.com`, use PyPI explicitly:

```bash
pip install -i https://pypi.org/simple/ -r requirements-dev.txt
```

---

## Quick start

```bash
cd project-intent

# 1. Virtual environment
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -i https://pypi.org/simple/ -r requirements-dev.txt

# 2. Train model
python scripts/train.py

# 3. Evaluate (optional)
python scripts/evaluate.py

# 4. Run API
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open **Swagger UI**: http://127.0.0.1:8000/docs

Or use Make:

```bash
make install train evaluate test run
```

---

## Configuration

Copy `.env.example` to `.env`. All settings use the `INTENT_` prefix (see `app/config.py`).

| Variable | Default | Description |
|----------|---------|-------------|
| `INTENT_MODEL_PATH` | `artifacts/intent_model.joblib` | Path to serialized model |
| `INTENT_AUTO_TRAIN` | `true` | Train from synthetic data if model missing at startup |
| `INTENT_CLASSIFIER_BACKEND` | `logreg` | `logreg` or `svm` |
| `INTENT_AMBIGUOUS_LOW` | `0.35` | Upper bound for confident_ask |
| `INTENT_AMBIGUOUS_HIGH` | `0.65` | Lower bound for confident_agent |
| `INTENT_API_V1_PREFIX` | `/api/v1` | Versioned API prefix |

**Production:** set `INTENT_AUTO_TRAIN=false` and mount or copy a pre-trained `intent_model.joblib`.

---

## Training the model

### Standard training (synthetic journey-aware data)

```bash
python scripts/train.py
# or
python scripts/train.py --output artifacts/intent_model.joblib --model logreg
```

Uses `TRAIN_DATA` from `app/ml/data/synthetic.py` (~93 examples: ask/planning + agent/implementation).

### Evaluation

```bash
python scripts/evaluate.py
python scripts/evaluate.py --retrain          # train fresh, then eval
python scripts/evaluate.py --min-accuracy 0.9
```

Reports:

- Held-out **label** accuracy (`TEST_DATA`)
- **Nudge** scenario accuracy (`NUDGE_SCENARIOS`)

### Programmatic use

```python
from app.ml.classifier import IntentClassifier

clf = IntentClassifier.load("artifacts/intent_model.joblib")
pred = clf.predict("implement the journey we drafted")
nudge = clf.should_nudge(pred, current_mode="ask")  # -> "agent"
```

---

## Running the API

### Development

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### Production (single worker — model is in-memory)

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

Use multiple replicas behind a load balancer rather than multiple workers per process (each worker loads its own copy of the model).

### Health check

```bash
curl http://127.0.0.1:8000/api/v1/health
curl http://127.0.0.1:8000/health   # root alias
```

---

## API reference

### `POST /api/v1/classify-intent` (canonical)

**Request**

```json
{
  "text": "implement our journey now",
  "current_mode": "ask"
}
```

| Field | Type | Description |
|-------|------|-------------|
| `text` | string | User message from Canvas (min length 1) |
| `current_mode` | `"ask"` \| `"agent"` | Current mode toggle |

**Response**

```json
{
  "label": "agent",
  "prob_agent": 0.9219,
  "zone": "confident_agent",
  "nudge_to": "agent"
}
```

| Field | Description |
|-------|-------------|
| `label` | Predicted intent (`ask` or `agent`) |
| `prob_agent` | Calibrated P(agent), 0–1 |
| `zone` | `confident_ask`, `ambiguous`, or `confident_agent` |
| `nudge_to` | Suggested mode, or `null` (no UI prompt) |

### Legacy path

`POST /classify-intent` — same body/response as v1 (for early BFF integrations).

### OpenAPI

- Swagger: `/docs`
- ReDoc: `/redoc`
- Schema: `/openapi.json`

---

## Canvas BFF integration

Call the service **on each user message** (or debounced before submit), passing the **current Canvas mode**.

```typescript
const res = await fetch(`${INTENT_SERVICE_URL}/api/v1/classify-intent`, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    text: userMessage,
    current_mode: canvasMode, // "ask" | "agent"
  }),
});

const { nudge_to, zone, label } = await res.json();

if (nudge_to && nudge_to !== canvasMode) {
  showModeSwitchPrompt({
    targetMode: nudge_to,
    reason: "Your message looks like you want to " +
      (nudge_to === "agent" ? "implement" : "plan or learn more"),
  });
}
```

**Suggested UX copy (ask → agent)**

> You've outlined a journey in Ask mode. Switch to **Agent** to implement it?

**Do not** auto-switch modes; only prompt when `nudge_to` is non-null.

**Latency:** sub-millisecond inference; budget ~1–5 ms end-to-end with HTTP overhead.

---

## Testing

```bash
pytest
pytest -v
pytest tests/test_api.py -k journey
```

| Test file | Covers |
|-----------|--------|
| `tests/test_classifier.py` | Train, predict, nudge rules |
| `tests/test_api.py` | HTTP health + classify + legacy path |

CI gate example:

```bash
python scripts/train.py && python scripts/evaluate.py && pytest
```

### Manual curl

```bash
# Journey implement → nudge agent
curl -s -X POST http://127.0.0.1:8000/api/v1/classify-intent \
  -H "Content-Type: application/json" \
  -d '{"text":"build the journey we created in chat","current_mode":"ask"}'

# Informational → no nudge
curl -s -X POST http://127.0.0.1:8000/api/v1/classify-intent \
  -H "Content-Type: application/json" \
  -d '{"text":"what is a journey in canvas","current_mode":"ask"}'
```

---

## Docker

Build (trains model at image build time):

```bash
docker compose build
docker compose up
```

Service: http://localhost:8000

The Dockerfile runs `scripts/train.py` during build and sets `INTENT_AUTO_TRAIN=false` at runtime.

---

## Deployment

1. **Train** in CI: `python scripts/train.py -o artifacts/intent_model.joblib`
2. **Publish** the `.joblib` artifact (S3, blob store, or baked into image).
3. **Run** the container with `INTENT_AUTO_TRAIN=false` and `INTENT_MODEL_PATH` pointing at the artifact.
4. **Probe** `GET /api/v1/health` — expect `"model_loaded": true`.
5. **Scale** horizontally; keep **1 worker per pod** or accept duplicate memory per worker.

**Resource profile:** small CPU/memory; no GPU; no external inference API.

---

## Improving the model

1. **Collect** real Canvas messages with labels: `0` = ask, `1` = agent.
2. **Append** to `TRAIN_DATA` in `app/ml/data/synthetic.py` (or add `app/ml/data/production.py` and import in `scripts/train.py`).
3. **Retrain:** `python scripts/train.py`
4. **Evaluate:** `python scripts/evaluate.py`
5. **Tune** `INTENT_AMBIGUOUS_LOW` / `INTENT_AMBIGUOUS_HIGH`:
   - Wider band → fewer nudges (safer, quieter UI)
   - Narrow band → more aggressive nudges

Add journey-specific phrases your users actually say (product names, verbs, internal codenames).

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `ModuleNotFoundError: pydantic_settings` | `pip install pydantic-settings` |
| pip hangs on Azure DevOps | `pip install -i https://pypi.org/simple/ ...` |
| `503 Model not loaded` | Check lifespan logs; verify `INTENT_MODEL_PATH` exists or enable `INTENT_AUTO_TRAIN` for dev |
| Docker build fails | Ensure `app/` and `scripts/` are copied; build needs sklearn in image |
| Too many/few nudges | Adjust `INTENT_AMBIGUOUS_LOW` / `INTENT_AMBIGUOUS_HIGH` |
| Wrong journey phrases | Add labeled examples and retrain |

---

## License

Internal reinvention.ai component — align with your org's licensing policy.
