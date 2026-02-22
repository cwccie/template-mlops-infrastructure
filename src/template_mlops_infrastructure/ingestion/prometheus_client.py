"""Prometheus query interface (mock implementation)."""

import logging
import time
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class PrometheusClient:
    """Mock Prometheus client for querying infrastructure metrics.

    Provides a development-friendly interface that generates realistic
    synthetic data matching Prometheus query patterns.
    """

    def __init__(self, url: str = "http://localhost:9090", timeout: int = 30):
        self._url = url
        self._timeout = timeout
        logger.info("Initialized PrometheusClient targeting %s", url)

    @property
    def url(self) -> str:
        """Return the configured Prometheus URL."""
        return self._url

    def instant_query(self, query: str, time_val: Optional[float] = None) -> Dict[str, Any]:
        """Execute an instant query against Prometheus.

        Args:
            query: PromQL query string.
            time_val: Evaluation timestamp (epoch seconds). Defaults to now.

        Returns:
            Dictionary with 'status', 'query', 'timestamp', and 'value' keys.
        """
        ts = time_val or time.time()
        value = self._generate_mock_value(query)
        logger.debug("Instant query: %s at %f -> %f", query, ts, value)
        return {
            "status": "success",
            "query": query,
            "timestamp": ts,
            "value": value,
        }

    def range_query(
        self,
        query: str,
        start: float,
        end: float,
        step: float = 15.0,
    ) -> Dict[str, Any]:
        """Execute a range query against Prometheus.

        Args:
            query: PromQL query string.
            start: Start timestamp (epoch seconds).
            end: End timestamp (epoch seconds).
            step: Query resolution step in seconds.

        Returns:
            Dictionary with 'status', 'query', 'timestamps' (numpy array),
            and 'values' (numpy array) keys.
        """
        num_points = max(1, int((end - start) / step))
        timestamps = np.linspace(start, end, num_points)
        values = self._generate_mock_series(query, num_points)
        logger.debug("Range query: %s, %d points", query, num_points)
        return {
            "status": "success",
            "query": query,
            "timestamps": timestamps,
            "values": values,
        }

    def metric_names(self) -> List[str]:
        """Return available metric names.

        Returns:
            List of metric name strings.
        """
        names = [
            "node_cpu_seconds_total",
            "node_memory_MemTotal_bytes",
            "node_memory_MemAvailable_bytes",
            "node_network_receive_bytes_total",
            "node_network_transmit_bytes_total",
            "http_requests_total",
            "http_request_duration_seconds",
            "http_response_status",
        ]
        logger.debug("Returning %d metric names", len(names))
        return names

    def label_values(self, label_name: str) -> List[str]:
        """Return values for a given label.

        Args:
            label_name: The label to query values for.

        Returns:
            List of label value strings.
        """
        label_map: Dict[str, List[str]] = {
            "instance": ["node-1:9100", "node-2:9100", "node-3:9100"],
            "job": ["node-exporter", "prometheus", "api-server"],
            "method": ["GET", "POST", "PUT", "DELETE"],
            "status": ["200", "201", "400", "404", "500"],
        }
        values = label_map.get(label_name, [])
        logger.debug("Label values for %s: %d values", label_name, len(values))
        return values

    def _generate_mock_value(self, query: str) -> float:
        """Generate a single mock metric value based on query pattern."""
        rng = np.random.default_rng(hash(query) % (2**31))
        if "cpu" in query.lower():
            return float(rng.uniform(10.0, 90.0))
        if "memory" in query.lower() or "mem" in query.lower():
            return float(rng.uniform(1e9, 16e9))
        if "network" in query.lower():
            return float(rng.uniform(1e6, 1e9))
        if "error" in query.lower() or "status" in query.lower():
            return float(rng.uniform(0.0, 50.0))
        if "duration" in query.lower() or "latency" in query.lower():
            return float(rng.uniform(0.001, 2.0))
        return float(rng.uniform(0.0, 100.0))

    def _generate_mock_series(self, query: str, num_points: int) -> np.ndarray:
        """Generate a mock time series based on query pattern."""
        rng = np.random.default_rng(hash(query) % (2**31))
        base = self._generate_mock_value(query)
        noise = rng.normal(0, base * 0.1, num_points)
        trend = np.linspace(0, base * 0.05, num_points)
        series = base + noise + trend
        return np.clip(series, 0, None)
