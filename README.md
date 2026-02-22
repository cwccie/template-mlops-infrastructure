# template-mlops-infrastructure

MLOps template for infrastructure ML pipelines: metrics ingestion from Prometheus,
feature engineering, model training, experiment tracking, model serving, and monitoring.

## Architecture

```
+-------------------+     +---------------------+     +------------------+
|   Data Ingestion  |     | Feature Engineering |     |     Training     |
|                   |     |                     |     |                  |
| prometheus_client +---->+ transformers        +---->+ trainer          |
| collectors        |     | pipeline            |     | experiment       |
| storage           |     | selector            |     | hyperparams      |
+-------------------+     +---------------------+     +--------+---------+
                                                               |
                          +---------------------+              |
                          |     Monitoring      |              v
                          |                     |     +--------+---------+
                          | drift_detector      |<----+     Serving      |
                          | performance         |     |                  |
                          | alerts              |     | model_server     |
                          +---------------------+     | registry         |
                                                      | api              |
                                                      +------------------+

Data Flow:
  Prometheus --> Collectors --> Feature Store --> Feature Pipeline
  --> Model Training --> Model Registry --> Model Server --> REST API
  --> Monitoring (drift, performance, alerts) --> feedback loop
```

## Installation

```bash
pip install template-mlops-infrastructure
```

### Development

```bash
git clone https://github.com/cwccie/template-mlops-infrastructure.git
cd template-mlops-infrastructure
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```

## CLI Usage

```bash
# Collect and store infrastructure metrics
mlops-infra ingest --metric cpu_usage --duration 3600

# Build a feature pipeline
mlops-infra features --config features.yaml

# Train a model
mlops-infra train --algorithm linear_regression --experiment my_experiment

# Start model server (mock)
mlops-infra serve --model my_model --version 1

# Run monitoring checks
mlops-infra monitor --checks drift,performance

# Model registry operations
mlops-infra registry list
mlops-infra registry promote --model my_model --version 1 --stage production
```

## Components

### Data Ingestion

- **PrometheusClient** -- Query interface for Prometheus metrics (mock implementation
  for development and testing).
- **Metric Collectors** -- Standardized collectors for CPU, memory, network, error
  rates, and latency percentiles.
- **Feature Store** -- Save, load, and version features with metadata tracking.

### Feature Engineering

- **Transformers** -- RollingStats, LagFeatures, DiffFeatures, RatioFeatures.
- **Pipeline** -- Chain transformers with a fit/transform pattern and serializable config.
- **Selector** -- Variance threshold, correlation filter, importance-based selection.

### Training

- **Trainer** -- Train models with configurable algorithms (linear regression,
  decision tree stubs using numpy).
- **Experiment Tracker** -- Log parameters, metrics, and artifacts with an
  MLflow-compatible interface.
- **Hyperparameter Search** -- Grid search and random search over parameter spaces.

### Serving

- **Model Server** -- Versioned model loading with predict and health check endpoints.
- **Model Registry** -- Register, promote (staging to production), list versions.
- **REST API** -- Route handlers for predict, health, and model info endpoints.

### Monitoring

- **Drift Detector** -- PSI (Population Stability Index) and KS test for data drift.
- **Performance Monitor** -- Accuracy, MAE, RMSE tracking with degradation alerting.
- **Alert Rules** -- Threshold-based, trend-based, and anomaly-based alerting.

## Docker

```bash
docker-compose up -d
```

Services: api, trainer, prometheus, grafana, mlflow (mock).

## License

MIT License. Copyright 2026 Corey Wade.
