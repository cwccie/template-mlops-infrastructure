"""Metric collectors for common infrastructure metrics."""

import logging
import time
from typing import Any, Dict, List, Optional

import numpy as np

from .prometheus_client import PrometheusClient

logger = logging.getLogger(__name__)


MetricRecord = Dict[str, Any]


def _make_records(
    timestamps: np.ndarray,
    values: np.ndarray,
    metric_name: str,
    labels: Optional[Dict[str, str]] = None,
) -> List[MetricRecord]:
    """Convert arrays into a list of standardized metric records."""
    base_labels = labels or {}
    records: List[MetricRecord] = []
    for ts, val in zip(timestamps.tolist(), values.tolist()):
        records.append({
            "metric": metric_name,
            "timestamp": ts,
            "value": val,
            "labels": dict(base_labels),
        })
    return records


def cpu_usage(
    client: PrometheusClient,
    duration: float = 3600.0,
    step: float = 15.0,
    instance: Optional[str] = None,
) -> List[MetricRecord]:
    """Collect CPU usage percentage over a time window.

    Args:
        client: PrometheusClient instance.
        duration: Lookback window in seconds.
        step: Query resolution step in seconds.
        instance: Optional instance label filter.

    Returns:
        List of metric records with 'metric', 'timestamp', 'value', 'labels'.
    """
    end = time.time()
    start = end - duration
    query = 'rate(node_cpu_seconds_total{mode="idle"}[5m]) * 100'
    result = client.range_query(query, start, end, step)
    labels = {"instance": instance} if instance else {}
    records = _make_records(result["timestamps"], result["values"], "cpu_usage", labels)
    logger.info("Collected %d cpu_usage records", len(records))
    return records


def memory_usage(
    client: PrometheusClient,
    duration: float = 3600.0,
    step: float = 15.0,
    instance: Optional[str] = None,
) -> List[MetricRecord]:
    """Collect memory usage percentage over a time window.

    Args:
        client: PrometheusClient instance.
        duration: Lookback window in seconds.
        step: Query resolution step in seconds.
        instance: Optional instance label filter.

    Returns:
        List of metric records.
    """
    end = time.time()
    start = end - duration
    query = "(1 - node_memory_MemAvailable_bytes / node_memory_MemTotal_bytes) * 100"
    result = client.range_query(query, start, end, step)
    labels = {"instance": instance} if instance else {}
    records = _make_records(result["timestamps"], result["values"], "memory_usage", labels)
    logger.info("Collected %d memory_usage records", len(records))
    return records


def network_throughput(
    client: PrometheusClient,
    duration: float = 3600.0,
    step: float = 15.0,
    instance: Optional[str] = None,
) -> List[MetricRecord]:
    """Collect network throughput (bytes/sec) over a time window.

    Args:
        client: PrometheusClient instance.
        duration: Lookback window in seconds.
        step: Query resolution step in seconds.
        instance: Optional instance label filter.

    Returns:
        List of metric records.
    """
    end = time.time()
    start = end - duration
    query = "rate(node_network_receive_bytes_total[5m])"
    result = client.range_query(query, start, end, step)
    labels = {"instance": instance} if instance else {}
    records = _make_records(result["timestamps"], result["values"], "network_throughput", labels)
    logger.info("Collected %d network_throughput records", len(records))
    return records


def error_rates(
    client: PrometheusClient,
    duration: float = 3600.0,
    step: float = 15.0,
) -> List[MetricRecord]:
    """Collect HTTP error rates (5xx) over a time window.

    Args:
        client: PrometheusClient instance.
        duration: Lookback window in seconds.
        step: Query resolution step in seconds.

    Returns:
        List of metric records.
    """
    end = time.time()
    start = end - duration
    query = 'rate(http_requests_total{status=~"5.."}[5m])'
    result = client.range_query(query, start, end, step)
    records = _make_records(result["timestamps"], result["values"], "error_rate")
    logger.info("Collected %d error_rate records", len(records))
    return records


def latency_percentiles(
    client: PrometheusClient,
    duration: float = 3600.0,
    step: float = 15.0,
    percentiles: Optional[List[float]] = None,
) -> Dict[str, List[MetricRecord]]:
    """Collect latency percentiles over a time window.

    Args:
        client: PrometheusClient instance.
        duration: Lookback window in seconds.
        step: Query resolution step in seconds.
        percentiles: List of percentile values (e.g. [0.5, 0.9, 0.99]).

    Returns:
        Dictionary mapping percentile labels to lists of metric records.
    """
    if percentiles is None:
        percentiles = [0.5, 0.9, 0.99]
    end = time.time()
    start = end - duration
    all_records: Dict[str, List[MetricRecord]] = {}
    for p in percentiles:
        query = f'histogram_quantile({p}, rate(http_request_duration_seconds_bucket[5m]))'
        result = client.range_query(query, start, end, step)
        label = f"p{int(p * 100)}"
        records = _make_records(
            result["timestamps"],
            result["values"],
            f"latency_{label}",
            {"percentile": str(p)},
        )
        all_records[label] = records
        logger.info("Collected %d latency_%s records", len(records), label)
    return all_records
