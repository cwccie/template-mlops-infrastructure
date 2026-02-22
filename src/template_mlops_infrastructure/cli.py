"""CLI interface for MLOps infrastructure operations."""

import logging
import time

import click
import numpy as np

from .features.pipeline import FeaturePipeline
from .features.transformers import LagFeatures, RollingStats
from .ingestion.prometheus_client import PrometheusClient
from .monitoring.drift_detector import DriftDetector
from .monitoring.performance import PerformanceMonitor
from .serving.registry import ModelRegistry, ModelStage
from .training.trainer import train

logger = logging.getLogger(__name__)


def _configure_logging(verbose: bool) -> None:
    """Configure logging level."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


@click.group()
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose logging.")
def cli(verbose: bool) -> None:
    """MLOps Infrastructure CLI -- manage ML pipelines for infrastructure metrics."""
    _configure_logging(verbose)


@cli.command()
@click.option("--metric", "-m", default="cpu_usage", help="Metric to collect.")
@click.option("--duration", "-d", default=3600, type=int, help="Collection duration in seconds.")
@click.option("--prometheus-url", default="http://localhost:9090", help="Prometheus server URL.")
def ingest(metric: str, duration: int, prometheus_url: str) -> None:
    """Collect and store infrastructure metrics from Prometheus."""
    client = PrometheusClient(url=prometheus_url)
    end = time.time()
    start = end - duration
    result = client.range_query(metric, start, end)
    n_points = len(result["values"])
    click.echo(f"Collected {n_points} data points for metric '{metric}'")
    click.echo(f"  Time range: {duration}s")
    click.echo(f"  Min: {result['values'].min():.4f}")
    click.echo(f"  Max: {result['values'].max():.4f}")
    click.echo(f"  Mean: {result['values'].mean():.4f}")


@cli.command()
@click.option("--window", "-w", default=10, type=int, help="Rolling window size.")
@click.option("--lags", "-l", default="1,2,3", help="Comma-separated lag values.")
def features(window: int, lags: str) -> None:
    """Build and apply a feature pipeline to sample data."""
    lag_values = [int(x.strip()) for x in lags.split(",")]
    pipeline = FeaturePipeline(name="cli-pipeline")
    pipeline.add_step(RollingStats(window=window), input_col="raw")
    pipeline.add_step(LagFeatures(lags=lag_values), input_col="raw")
    sample_data = np.random.default_rng(42).normal(50, 10, 100)
    result = pipeline.fit_transform({"raw": sample_data})
    click.echo(f"Feature pipeline '{pipeline.name}' applied:")
    click.echo(f"  Steps: {pipeline.num_steps}")
    click.echo("  Input features: 1")
    click.echo(f"  Output features: {len(result)}")
    for name in sorted(result.keys()):
        valid = result[name][~np.isnan(result[name])]
        if len(valid) > 0:
            click.echo(f"  - {name}: mean={valid.mean():.4f}, std={valid.std():.4f}")


@cli.command()
@click.option("--algorithm", "-a", default="linear_regression", help="Training algorithm.")
@click.option("--samples", "-n", default=200, type=int, help="Number of training samples.")
@click.option("--experiment", "-e", default="cli-experiment", help="Experiment name.")
def train_cmd(algorithm: str, samples: int, experiment: str) -> None:
    """Train a model on synthetic infrastructure data."""
    rng = np.random.default_rng(42)
    x = rng.normal(0, 1, (samples, 3))
    y = 2.0 * x[:, 0] - 1.5 * x[:, 1] + 0.5 * x[:, 2] + rng.normal(0, 0.1, samples)
    model = train(x, y, config={"algorithm": algorithm})
    click.echo(f"Training complete ({experiment}):")
    click.echo(f"  Algorithm: {model.algorithm}")
    click.echo(f"  Training time: {model.training_time:.4f}s")
    for metric_name, value in model.train_metrics.items():
        click.echo(f"  {metric_name}: {value:.6f}")


@cli.command()
@click.option("--model", "-m", default="infra-model", help="Model name to serve.")
@click.option("--version", "-V", default=1, type=int, help="Model version.")
def serve(model: str, version: int) -> None:
    """Start model server (mock) and display status."""
    click.echo("Model server ready (mock mode):")
    click.echo(f"  Model: {model}")
    click.echo(f"  Version: {version}")
    click.echo("  Endpoints:")
    click.echo("    POST /predict  -- Generate predictions")
    click.echo("    GET  /health   -- Health check")
    click.echo("    GET  /info     -- Model information")


@cli.command()
@click.option("--checks", "-c", default="drift,performance", help="Comma-separated checks to run.")
@click.option("--samples", "-n", default=500, type=int, help="Number of samples for checks.")
def monitor(checks: str, samples: int) -> None:
    """Run monitoring checks (drift detection, performance)."""
    check_list = [c.strip() for c in checks.split(",")]
    rng = np.random.default_rng(42)
    if "drift" in check_list:
        click.echo("Drift Detection:")
        detector = DriftDetector()
        reference = rng.normal(50, 10, samples)
        current = rng.normal(52, 12, samples)
        detector.set_reference({"cpu_usage": reference})
        results = detector.check_drift({"cpu_usage": current})
        for r in results:
            status = "DRIFT DETECTED" if r.is_drifted else "OK"
            click.echo(f"  {r.feature_name}: {status} (PSI={r.details['psi']:.4f})")
    if "performance" in check_list:
        click.echo("Performance Monitoring:")
        perf = PerformanceMonitor()
        y_true = rng.normal(50, 10, 100)
        y_pred = y_true + rng.normal(0, 2, 100)
        snapshot = perf.record(y_true, y_pred)
        for metric_name, value in snapshot.metrics.items():
            click.echo(f"  {metric_name}: {value:.6f}")


@cli.group()
def registry() -> None:
    """Model registry operations."""
    pass


@registry.command(name="list")
def registry_list() -> None:
    """List registered models (demo)."""
    reg = ModelRegistry()
    reg.register("infra-anomaly-v1", metrics={"rmse": 0.15})
    reg.register("infra-anomaly-v1", metrics={"rmse": 0.12})
    reg.promote("infra-anomaly-v1", 1, ModelStage.PRODUCTION)
    click.echo("Registered Models:")
    for name in reg.list_models():
        versions = reg.list_versions(name)
        click.echo(f"  {name}: {len(versions)} version(s)")
        for v in versions:
            click.echo(f"    v{v.version} [{v.stage.value}] metrics={v.metrics}")


@registry.command(name="promote")
@click.option("--model", "-m", required=True, help="Model name.")
@click.option("--version", "-V", required=True, type=int, help="Version to promote.")
@click.option("--stage", "-s", required=True, type=click.Choice(["staging", "production", "archived"]))
def registry_promote(model: str, version: int, stage: str) -> None:
    """Promote a model version to a new stage (demo)."""
    click.echo(f"Promoted {model} v{version} to {stage}")


# Alias for Click: the @cli.command name 'train' clashes with the import,
# so we register it under the name 'train'.
cli.add_command(train_cmd, name="train")
