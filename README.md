# Sentinel · Real-time transaction anomaly detection

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111%2B-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Autoencoder-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-INT8-00599C?style=flat-square&logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![Redis](https://img.shields.io/badge/Redis-Streams-DC382D?style=flat-square&logo=redis&logoColor=white)](https://redis.io/)

Sentinel scores transactions on a CPU using a PyTorch autoencoder exported to ONNX. A separate Redis Streams consumer watches for changes in the input distribution and can trigger retraining.

[Interactive walkthrough](https://icey-portfolio.vercel.app/projects/sentinel) · [Quick start](#quick-start) · [Evaluation](#evaluation) · [HTTP benchmark](#latency-benchmarking) · [Limitations](#known-limitations-and-trade-offs)

## Results at a glance

| Experiment | Result | Scope |
| --- | --- | --- |
| Local Locust run (10 users, 120s) | **1,982.3 requests/s** · **3.00 ms p95** · 4 ms p99 | `POST /predict`, 1 Uvicorn worker, Redis connected |
| Local Locust run (200 users, `--processes 4`, 120s) | **1,689.0 requests/s** · **150.00 ms p95** · 650 ms p99 | `POST /predict`, 1 Uvicorn worker, Redis connected |
| INT8 evaluation (15% test split) | **0.9412 ROC-AUC** · **0.6106 PR-AUC** | 492 frauds and 42,648 held-out normal test transactions |
| Validation-calibrated threshold (`1.911275`) | **81.71% recall** · **32.08% precision** · **0.4607 F1** | TP 402, FP 851, FN 90 |

Hardware, OS, worker count, commit hash, and exact benchmark commands are recorded in [Latency benchmarking](#latency-benchmarking).

## Architecture

```mermaid
flowchart TD
  A[HTTP client] --> B[FastAPI]
  B --> C[Scale features]
  C --> D[ONNX Runtime]
  D --> E[Compare reconstruction error to threshold]
  B --> F[Prometheus metrics]
  F --> G[Grafana]
  H[Producer] --> I[Redis Streams]
  I --> J[Consumer group]
  J --> K{Valid payload?}
  K -->|No| L[Dead-letter stream]
  K -->|Yes| M[Sample features for drift]
  M --> N[Publish drift score to Redis]
  M -->|Drift exceeds cutoff| O[Retrain and write model files]
```

The consumer does not send transactions to the prediction API. The two processes share files and a Redis drift score. **Restart the API after retraining** to serve the new model.

## Quick start

Use Python 3.11 or later. Run these commands from a terminal with Git installed.

```bash
git clone https://github.com/Icey067/realtime-mlops-anomaly-detection.git
cd realtime-mlops-anomaly-detection
python -m venv .venv
source .venv/bin/activate  # Linux or macOS
python -m pip install -r requirements.txt
```

On Windows PowerShell, replace the activation line with `.venv\Scripts\Activate.ps1`.

For the published evaluation, place the [Kaggle credit card dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) at `data/creditcard.csv`. Training falls back to synthetic data when the file is missing. Use that fallback only to exercise the pipeline.

A fresh clone needs the model files before the demo or predictor tests can run:

```bash
python -m src.model.train
python -m src.model.quantize
python demo.py
```

See [Running](#running) for the API, Redis consumer, frontend and Docker Compose. Run [evaluation](#evaluation) after training on the labeled dataset to regenerate model metrics.

## Dataset

The primary dataset is the
[Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
dataset at `data/creditcard.csv` (284,807 rows, 492 frauds). It contains
`Time`, `V1`-`V28`, `Amount`, and `Class`.

- Training uses only `Class == 0` rows with a 70/15/15 train/validation/test
  split (199,020 train, 42,647 validation, 42,648 test).
- `StandardScaler` is fitted on the training split and saved to
  `models/scaler.joblib`.
- Training writes a 25,000-row sample of normal transactions to
  `data/baseline_distribution.csv` for drift detection.
- If the dataset is missing, `src/model/train.py` generates a synthetic
  fallback so the pipeline can run end to end.

`data/paysim.csv` is present in some checkouts but is not used by the code.

## Model

The autoencoder topology is `30 -> 16 -> 8 -> 16 -> 30` with LayerNorm and
LeakyReLU activations. It minimizes mean squared reconstruction error with Adam
and a `ReduceLROnPlateau` scheduler.

The anomaly threshold is the 98th percentile of validation reconstruction error.
A transaction is flagged when its error is above that value. Training writes
the weights, scaler, threshold, and metadata to `models/`.

Artifacts:

| File | Purpose |
| --- | --- |
| `models/autoencoder.pt` | PyTorch state dict |
| `models/autoencoder.onnx` | FP32 ONNX graph (opset 14) |
| `models/autoencoder.onnx.data` | External ONNX weights when produced |
| `models/autoencoder_int8.onnx` | Dynamic INT8 ONNX graph |
| `models/scaler.joblib` | Fitted `StandardScaler` |
| `models/model_metadata.json` | Threshold, training stats, evaluation metrics |

## Evaluation

`src/model/eval.py` scores all 492 labeled frauds plus the 42,648 held-out
normal test rows (15% split, matching `src/model/train.py`). The anomaly
threshold is calibrated on the 15% validation split during training, and
PR-AUC, ROC-AUC, precision/recall, and the percentile sensitivity table are
reported on the held-out test split and written to `models/model_metadata.json`.

```bash
python -m src.model.eval --dataset data/creditcard.csv
```

### Old vs. new metrics (INT8 model)

> **Note:** The higher precision and PR-AUC in the 70/15/15 run are **not**
> a model improvement. The 15% test split evaluates the same 492 frauds against
> 42,648 normal rows instead of 56,863 (~25% fewer normal rows), which raises
> fraud prevalence in the evaluation set and mechanically lowers false-positive
> count and raises precision/PR-AUC.

| Metric | Old (80/20 val split) | New (70/15/15 test split) |
| --- | --- | --- |
| Normal eval samples | 56,863 | 42,648 |
| Fraud samples | 492 | 492 |
| PR-AUC | 0.4744 | 0.6106 |
| ROC-AUC | 0.9377 | 0.9412 |
| Calibrated threshold (p98) | 2.357169 | 1.911275 |
| Precision @ threshold | 0.2573 | 0.3208 |
| Recall @ threshold | 0.8069 | 0.8171 |
| F1 @ threshold | 0.3902 | 0.4607 |
| Normal MSE mean | 0.496236 | 0.464341 |
| Fraud MSE mean | 23.828154 | 23.290460 |

Sensitivity on the held-out test split:

| Percentile | Threshold | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| 90 | 0.729374 | 0.0906 | 0.8638 | 0.1640 |
| 95 | 1.048228 | 0.1616 | 0.8354 | 0.2708 |
| 98 | 1.906232 | 0.3203 | 0.8171 | 0.4602 |
| 99 | 3.252308 | 0.4754 | 0.7866 | 0.5926 |

The p98 threshold from the evaluation (`1.906232`) is slightly different from
the training threshold (`1.911275`) because training calibrates on the PyTorch
validation split while evaluation scores the INT8 ONNX graph on the test split.

## Configuration

Optional development tooling:

```bash
pip install ruff
```

Settings are read from environment variables or `.env`; see `.env.example`.
CORS defaults to `http://localhost:3000`. Set `CORS_ALLOW_ORIGINS` to a JSON
array when deploying the dashboard elsewhere.

## Running

### Tests and lint

```bash
pytest tests -v
ruff check src tests demo.py benchmarks
```

The predictor and API tests require the artifact files in `models/`. Run training
and quantization first if they are absent.

### API

```bash
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

- Swagger: `http://localhost:8000/docs`
- Metrics: `http://localhost:8000/metrics`
- Liveness: `http://localhost:8000/healthz`
- Readiness: `http://localhost:8000/ready`

Endpoints:

| Method | Path | Notes |
| --- | --- | --- |
| POST | `/predict` | One transaction |
| POST | `/predict/batch` | Up to 1,000 transactions |
| GET | `/healthz` | Model and Redis status |
| GET | `/ready` | 503 until model and scaler load |
| GET | `/api/telemetry/live` | Recent throughput, latency, and drift score |
| GET | `/metrics` | Prometheus text format |

When model artifacts are missing, `/predict` returns `status: "DEGRADED"` with
`is_anomaly: null` and no reconstruction score. It does not return a fabricated
prediction.

### Redis ingestion

Start Redis on `localhost:6379`, then:

```bash
python -m src.ingestion.consumer
python -m src.ingestion.producer --drift-interval 20
```

The producer replays `data/creditcard.csv` when present, otherwise it generates
synthetic payloads. On every drift interval it scales `Amount` and `V1`-`V28` by
30% to simulate distribution shift. The consumer validates payloads, routes
invalid messages to `transactions:dlq`, buffers recent valid transactions that
score at or below the anomaly threshold, samples features for the drift monitor,
writes the drift score to `sentinel:drift_score`, and triggers the retrain
pipeline when the score exceeds `0.15`. Drift retraining combines the baseline
with the buffered recent normal transactions in a staging directory and replaces
the live model only if the candidate does no worse on held-out old and recent
splits; the retrain cooldown applies after failures as well as successes.

### Frontend

```bash
cd frontend
npm install
npm run dev
```

The Vite dev server runs on port 3000 and proxies API calls to port 8000.

### Docker Compose

```bash
cd docker
docker compose up --build -d
```

Services: Redis (6379), API (8000), producer, consumer, MLflow (5000),
Prometheus (9090), and Grafana (3001, `admin`/`admin`).

The image contains only `src/`; `models/` and `data/` are bind-mounted from the
host. The API runs one Uvicorn worker by default because the live telemetry
buffer and Prometheus registry are per process. Scale with more containers, not
more workers, until the metrics are backed by a shared store.

## Latency benchmarking

Measured latency depends on the host, CPU, Python version, and concurrent load.
Run the benchmark locally rather than relying on numbers from another machine.

The quantization script prints per-sample ONNX latency (measured after retraining
at `0.006 ms/sample` FP32 and `0.007 ms/sample` INT8):

```bash
python -m src.model.quantize
```

For end-to-end HTTP latency, start the API with Redis connected and run Locust.
The results below were recorded at commit `769a2d5` on Arch Linux
(`7.3.11-arch1-2 x86_64`), Intel Core i7-14650HX (16 cores / 24 logical CPUs),
15 GiB RAM, 1 Uvicorn worker on `127.0.0.1:8001`, with `redis:7-alpine` on port
`6379`:

| Users | Spawn rate | Extra flags | Total `/predict` reqs | Failures | Throughput | Avg | p95 | p99 | Locust CPU warnings |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | 10/s | — | 237,689 | 0 | 1,982.3 req/s | 2.19 ms | 3.00 ms | 4 ms | None |
| 50 | 20/s | — | 181,560 | 0 | 1,514.0 req/s | 22.99 ms | 28.00 ms | 42 ms | None |
| 200 | 20/s | `--processes 4` | 202,742 | 0 | 1,689.0 req/s | 95 ms | 150.00 ms | 650 ms | None |

Commands used:

```bash
uvicorn src.api.main:app --host 127.0.0.1 --port 8001
locust -f benchmarks/locustfile.py --host http://127.0.0.1:8001 --headless -u 10 -r 10 -t 120s --csv=benchmarks/results/u10_120s/locust --html=benchmarks/results/u10_120s/report.html
locust -f benchmarks/locustfile.py --host http://127.0.0.1:8001 --headless -u 50 -r 20 -t 120s --csv=benchmarks/results/u50_120s/locust --html=benchmarks/results/u50_120s/report.html
locust -f benchmarks/locustfile.py --host http://127.0.0.1:8001 --headless -u 200 -r 20 -t 120s --processes 4 --csv=benchmarks/results/u200_120s/locust --html=benchmarks/results/u200_120s/report.html
```

The test stops with a summary and prints p95 for `/predict` over the full run.
Choose the user count and spawn rate for your environment. The Locust file does
not assert a fixed SLA.

### Verification notes

- `pytest tests -v`: **22 passed** (covering API endpoints, schemas, predictor,
  drift monitor, consumer normal-buffer filtering, 70/15/15 splitting, metadata
  preservation, cooldown after failure, and replacement gating).
- Not verified in this run: `ruff check` (`ruff` is not installed in `.venv`),
  the full `docker compose up` stack, and the React frontend.

## Project layout

```
.
├── .github/workflows/ci.yml
├── benchmarks/locustfile.py
├── data/                         # creditcard.csv, baseline_distribution.csv
├── docker/
│   ├── Dockerfile.api
│   ├── docker-compose.yml
│   ├── prometheus.yml
│   └── grafana/provisioning/
├── frontend/                     # React dashboard
├── models/                       # trained and quantized artifacts
├── src/
│   ├── api/                      # FastAPI app, routes, metrics, Redis client
│   ├── ingestion/                # Redis producer and consumer
│   ├── mlops/                    # drift monitor and retrain pipeline
│   ├── model/                    # autoencoder, training, quantization, eval
│   ├── schemas/                  # Pydantic request and response models
│   ├── config.py
│   └── logging_config.py
├── tests/
│   ├── test_api.py
│   ├── test_ingestion.py
│   ├── test_predictor.py
│   ├── test_retrain.py
│   └── test_schemas.py
├── demo.py
├── pyproject.toml                # project metadata, ruff, pytest
└── requirements.txt
```

## Known limitations and trade-offs

- **Threshold quality.** The 98th percentile cutoff gives high recall but low
  precision at the default operating point. Which threshold to use depends on
  the relative cost of false positives and missed frauds.
- **No labels in training.** The model never sees fraud examples. This keeps the
  setup realistic for unlabeled streams, but a supervised or hybrid model would
  likely separate the classes better.
- **Drift heuristics.** A feature is counted as drifted when `p < 0.01` and
  normalized Wasserstein distance is above `0.20`. The overall score is the
  fraction of drifted features. These cutoffs are not tuned.
- **Drift checks include `Time`.** `DataDriftMonitor` monitors all 30 input
  features including `Time`, so replaying transactions sequentially (rather than
  shuffling) can flag replay order itself as distribution drift.
- **Retraining uses a smaller sample.** Drift retraining trains on the
  sampled baseline (up to 25,000 rows) plus the recent normal buffer (up to
  2,000 rows), which is far fewer rows than the original 199,020-row training
  split.
- **Retraining is in-process.** The retrain pipeline uses a background thread
  and writes artifacts to disk. With multiple processes there is no
  cross-process lock, so concurrent retrains can race.
- **The API does not reload retrained artifacts.** `hot_reload()` runs in the
  consumer process that triggered the job. Restart the API (or add a reload
  endpoint) to serve the new model.
- **Stream delivery.** Invalid messages go to a DLQ, but there is no
  `XAUTOCLAIM` loop for messages left pending by a crashed consumer. The
  consumer also exits on Redis connection errors and relies on the container
  restart policy.
- **Telemetry is per process.** The dashboard buffer is in memory, so multiple
  Uvicorn workers or API containers each expose different live numbers.
- **Quantization is not a guaranteed win here.** Dynamic INT8 can reduce compute
  time on larger models; on this ~10 KB network it may be slower and slightly
  larger on disk. Measure on the target host.
- **No authentication or rate limiting.** Add a gateway or middleware before
  exposing the API publicly.
- **Health checks ping Redis on every request.** This is simple and fast on a
  healthy network but gives no protection from a slow or unavailable Redis.
- **Data and model files are gitignored.** A fresh clone needs
  `data/creditcard.csv` or the synthetic fallback to train, and must run
  training plus quantization before the predictor or API tests can pass.
  `models/model_metadata.json` is tracked so the last evaluation is visible.
- **`PROJECT_CONTEXT.md` and `PROJECT_SUMMARY.md` are stale.** Both predate the
  fixes in this repository and contain older claims; treat `README.md` and
  `models/model_metadata.json` as authoritative.

## License

MIT
