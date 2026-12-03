# Insurance Actuarial Pricing & Risk Engine (`v1.0.0`)

![Version](https://img.shields.io/badge/version-v1.0.0-blue)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![SQLite WAL](https://img.shields.io/badge/SQLite-WAL-003B57?logo=sqlite&logoColor=white)
![Docker Hardened](https://img.shields.io/badge/Docker-NonRoot%20ReadOnly-2496ED?logo=docker&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

Production actuarial underwriting engine implementing log-target (`log1p`/`expm1`) regularized regression optimized for Root Mean Squared Logarithmic Error (RMSLE) across Kaggle S4E12 insurance cohorts (`datasets/insurance_policies.csv`), calibrated 90% prediction intervals, SQLite WAL policy quote archiving, and the original Kaggle LightGBM baseline (`scripts/kaggle_s4e12_baseline.py`).

## Live Demo & Screenshot

![Insurance Actuarial Pricing Workbench](docs/screenshot.png)

![Insurance Actuarial Pricing Interactive Demo](docs/demo.gif)

## Architecture Flow

```mermaid
flowchart LR
    A[(datasets/insurance_policies.csv)] --> B[5-Fold CV Log1p Ridge Trainer]
    B --> C[OOF RMSLE Calibration & Tier Benchmarks]
    B --> D[POST /api/quote Underwriting Calculator]
    D --> E[(SQLite WAL insurance_quotes Ledger)]
    C --> F[Canvas OOF Scatter & Tier Chart UI]
    G[scripts/kaggle_s4e12_baseline.py] --> H[LightGBM K-Fold Submission]
```

## Quick Start

### 1. Local Python CLI & Server

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Populate INSURANCE_API_KEY and SESSION_SECRET in .env
set -a && source .env && set +a

# Run 5-fold CV RMSLE evaluation on policy dataset
python main.py evaluate --csv ./datasets/insurance_policies.csv

# Start live FastAPI Underwriting Workbench
python main.py serve
```

### 2. Hardened Docker & Compose

```bash
cp .env.example .env
docker compose up --build -d
```

Or standalone `docker run`:

```bash
docker build -t insurance-actuarial-pricing:v1.0.0 .
docker run -d \
  --read-only \
  --user 1000:1000 \
  --cap-drop=ALL \
  --tmpfs /tmp:rw,noexec,nosuid,size=64m \
  -v insurance_data:/app/data \
  --env-file .env \
  -p 8081:8081 \
  insurance-actuarial-pricing:v1.0.0
```

### 3. Kubernetes, Render & VM

- Kubernetes manifests: `kubectl apply -f k8s/deployment.yaml`
- Render Blueprint: `render.yaml`
- Ubuntu systemd bootstrap: `deploy/vm/bootstrap.sh`

## Testing

```bash
pytest -v
```
