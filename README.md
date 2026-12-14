# finance-mlops

A local, end-to-end MLOps loop for three-class financial-news sentiment (`bearish`, `bullish`, `neutral`). Ingestion, lineage, orchestration, serving, monitoring, promotion, and retraining run locally via Docker Compose; the fine-tuned transformer model is published at [`iosephuu/finance-sentiment`](https://huggingface.co/iosephuu/finance-sentiment).

```mermaid
flowchart LR
    RSS[Google News RSS] --> PG[(Postgres)]
    Ollama[Host Ollama] --> Labels[Weak labels]
    PG --> Labels --> PG
    PhraseBank[DVC PhraseBank] --> Train[TF-IDF / Transformer training]
    PG --> Train --> Gate[Frozen gold gate]
    Gate --> Registry[MLflow Registry]
    Registry --> API[BentoML API]
    API --> PG
    PG --> Monitor[Evidently + NannyML]
    Monitor --> Prom[Prometheus]
    Prom --> Grafana[Grafana]
    Monitor -->|two breaches| Train
    Dagster[Dagster] --> RSS
    Dagster --> Labels
    Dagster --> Train
    Dagster --> Monitor
```

## Model Performance

All models are scored on the frozen, held-out Financial PhraseBank `Sentences_AllAgree.txt` anchor (`n = 2264`) with zero evaluation leakage.

| Model | Training data | Macro F1 | Bearish F1 | Bullish F1 | Neutral F1 | Accuracy |
|---|---|---:|---:|---:|---:|---:|
| Initial TF-IDF (`word (1,2)`, `C=1`) | `75Agree \ AllAgree` (1,189) | 0.642 | 0.525 | 0.524 | 0.878 | 0.740 |
| Upgraded TF-IDF (`word (1,2) + char_wb (3,5)`, `C=8`) | `75Agree \ AllAgree` (1,189) | 0.705 | 0.570 | 0.652 | 0.894 | 0.793 |
| Initial FinBERT (`yiyanghkust/finbert-pretrain`) | `75Agree \ AllAgree` (1,189) | 0.909 | 0.881 | 0.883 | 0.963 | 0.931 |
| **RoBERTa-large ([`iosephuu/finance-sentiment`](https://huggingface.co/iosephuu/finance-sentiment))** | `66Agree \ AllAgree` (1,952) | **0.983** | **0.979** | **0.981** | **0.988** | **0.985** |

Use the published Hugging Face model directly:

```python
from transformers import pipeline

clf = pipeline("text-classification", model="iosephuu/finance-sentiment", top_k=None)
clf("Company profits beat analyst forecasts")
```

## Start

Requirements: Docker Compose, 25GB free disk, and `data/phrasebank/`. Restore the DVC-versioned dataset after starting MinIO if it is absent:

```bash
docker compose up -d minio createbuckets
uv sync --dev
AWS_ACCESS_KEY_ID=${MINIO_ROOT_USER:-minioadmin} \
AWS_SECRET_ACCESS_KEY=${MINIO_ROOT_PASSWORD:-minioadmin} uv run dvc pull
docker compose up -d --build
```

The final command starts the full stack and bootstraps `finance-sentiment@champion` if the registry is empty. All exposed ports bind to localhost.

| Service | URL | Credentials |
|---|---|---|
| Grafana | http://localhost:3003 | `admin` / `admin` |
| BentoML API | http://localhost:3004 | none, local only |
| Dagster | http://localhost:3002 | none, local only |
| MLflow | http://localhost:5000 | none, local only |
| MinIO | http://localhost:9001 | `minioadmin` / `minioadmin` |
| Prometheus | http://localhost:9090 | none, local only |

Override development credentials through a gitignored `.env`. Do not expose this stack to a network without authentication and real secrets.

## Five-minute demo

```bash
./scripts/demo
./scripts/smoke
```

Example request:

```bash
curl -H 'Content-Type: application/json' \
  -d '{"headlines":["Company profits beat forecasts"]}' \
  http://localhost:3004/predict
```

The response contains the predicted class, confidence, full three-class probabilities, and active MLflow model version. BentoML supports both sklearn (TF-IDF) and transformer (`top_k=None`, batched GPU/CPU) champions and logs predictions through a persistent Postgres connection for monitoring.

## Automated loop

Dagster defines these local schedules:

- RSS ingestion hourly (concurrent per-ticker fetching)
- weak labeling daily at 02:00
- monitoring hourly at `:30`
- TF-IDF challenger training Sundays at 03:00
- additional retraining after two consecutive monitoring breaches

Weak labels require host Ollama and `qwen3:14b`:

```bash
ollama pull qwen3:14b
sudo systemctl stop ollama
OLLAMA_HOST=172.17.0.1:11434 ollama serve
```

This binds Ollama to Docker's host bridge instead of the LAN; use your actual `docker0` address if it differs. If Ollama is unavailable, the daily labeling asset skips without breaking the other schedules.

Retraining combines PhraseBank training rows with three-class weak labels having confidence at least `0.8`, excludes frozen `AllAgree` evaluation rows, and waits for 200 new eligible labels. A challenger becomes `@champion` only when macro-F1 does not regress and bearish F1 is at least `0.525`. BentoML detects the alias change and atomically reloads it.

Evidently measures headline-length and prediction-distribution drift. NannyML estimates multiclass accuracy from stored probabilities and loads whichever model flavor (`sklearn`, `transformers`, or `pyfunc`) holds `@champion`. Prometheus receives serving and pipeline metrics; Grafana provisions the `Finance MLOps` dashboard.

## Transformer fine-tune & Hugging Face publishing

The guaranteed cheap automated path is TF-IDF (`word (1,2) + char_wb (3,5)` + `LogisticRegression(C=8.0, class_weight="balanced")`). On a CUDA GPU, run the pinned `FacebookAI/roberta-large` fine-tune manually:

```bash
uv run --extra finetune python -m finance_mlops.finetune
```

Training uses `Sentences_66Agree \ Sentences_AllAgree` with a stratified 15% clean `75Agree` validation split, dynamic batch padding, AdamW (`lr=1e-5`, `weight_decay=0.01`, cosine schedule, `warmup_ratio=0.15`, `max_grad_norm=1.0`), `label_smoothing=0.05`, and bf16. It logs the model to MLflow with `top_k=None` and registers `@challenger`.

To also publish the gated model and model card to Hugging Face Hub:

```bash
HF_REPO_ID=iosephuu/finance-sentiment uv run --extra finetune python -m finance_mlops.finetune
```

Set `SKIP_MLFLOW=1` to train and publish without a running MLflow server.

## Development

```bash
uv sync --all-extras --dev
./scripts/check
uv run pytest
```

Manual modules remain available:

```bash
uv run --extra ingest python -m finance_mlops.ingest
uv run --extra label --extra ingest python -m finance_mlops.label
uv run --extra baseline python -m finance_mlops.baseline
uv run --extra baseline --extra ingest python -m finance_mlops.retrain
uv run --extra monitor --extra baseline python -m finance_mlops.monitor
```

Configuration uses environment variables: `DATABASE_URL`, `MLFLOW_TRACKING_URI`, `PHRASEBANK_DIR`, `OLLAMA_HOST`, `WEAK_LABEL_MODEL`, `MIN_WEAK_LABEL_CONFIDENCE`, `MIN_NEW_WEAK_LABELS`, `HF_REPO_ID`, `SKIP_MLFLOW`, `FINETUNE_BASE_MODEL`, `FINETUNE_REVISION`, monitoring thresholds, and service credentials.

## Scope

This local v1 deliberately excludes Kubernetes/Argo CD, Label Studio, ONNX, an end-user UI, cloud deployment, and production authentication. `design.md` retains those as possible follow-ups, not required functionality.
