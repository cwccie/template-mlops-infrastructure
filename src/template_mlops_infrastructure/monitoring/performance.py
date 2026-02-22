"""Model performance monitoring over time."""

import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class PerformanceSnapshot:
    """A snapshot of model performance at a point in time."""

    timestamp: float
    metrics: Dict[str, float]
    n_samples: int
    model_name: str = ""
    model_version: int = 0


class PerformanceMonitor:
    """Track model performance metrics over time and detect degradation."""

    def __init__(
        self,
        degradation_threshold: float = 0.1,
        window_size: int = 10,
    ):
        """Initialize performance monitor.

        Args:
            degradation_threshold: Fractional change that triggers a degradation alert.
            window_size: Number of recent snapshots to consider for trend detection.
        """
        self.degradation_threshold = degradation_threshold
        self.window_size = window_size
        self._history: List[PerformanceSnapshot] = []
        self._baseline_metrics: Optional[Dict[str, float]] = None

    def set_baseline(self, metrics: Dict[str, float]) -> None:
        """Set baseline performance metrics.

        Args:
            metrics: Dictionary of baseline metric values.
        """
        self._baseline_metrics = dict(metrics)
        logger.info("Performance baseline set: %s", metrics)

    def record(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_name: str = "",
        model_version: int = 0,
    ) -> PerformanceSnapshot:
        """Record a performance snapshot.

        Computes accuracy (for classification), MAE, RMSE, and R-squared.

        Args:
            y_true: True values.
            y_pred: Predicted values.
            model_name: Name of the model.
            model_version: Version of the model.

        Returns:
            PerformanceSnapshot with computed metrics.
        """
        metrics: Dict[str, float] = {}
        residuals = y_true - y_pred
        metrics["mae"] = float(np.mean(np.abs(residuals)))
        metrics["rmse"] = float(np.sqrt(np.mean(residuals**2)))
        ss_res = float(np.sum(residuals**2))
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        metrics["r_squared"] = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        if np.all(np.isin(y_true, [0, 1])):
            pred_classes = (y_pred >= 0.5).astype(int)
            metrics["accuracy"] = float(np.mean(pred_classes == y_true.astype(int)))
        snapshot = PerformanceSnapshot(
            timestamp=time.time(),
            metrics=metrics,
            n_samples=len(y_true),
            model_name=model_name,
            model_version=model_version,
        )
        self._history.append(snapshot)
        logger.info("Recorded performance snapshot: MAE=%.4f, RMSE=%.4f", metrics["mae"], metrics["rmse"])
        return snapshot

    def check_degradation(self) -> Dict[str, Any]:
        """Check for performance degradation against baseline.

        Returns:
            Dictionary with degradation status and details.
        """
        if self._baseline_metrics is None:
            return {"status": "no_baseline", "degraded": False, "details": {}}
        if not self._history:
            return {"status": "no_data", "degraded": False, "details": {}}
        recent = self._history[-self.window_size :]
        avg_metrics: Dict[str, float] = {}
        for key in self._baseline_metrics:
            values = [s.metrics.get(key, 0.0) for s in recent if key in s.metrics]
            if values:
                avg_metrics[key] = float(np.mean(values))
        degraded_metrics: Dict[str, Dict[str, float]] = {}
        for key, baseline_val in self._baseline_metrics.items():
            if key not in avg_metrics:
                continue
            current_val = avg_metrics[key]
            if baseline_val == 0:
                continue
            if key in ("r_squared", "accuracy"):
                change = (baseline_val - current_val) / abs(baseline_val)
            else:
                change = (current_val - baseline_val) / abs(baseline_val)
            if change > self.degradation_threshold:
                degraded_metrics[key] = {
                    "baseline": baseline_val,
                    "current": current_val,
                    "change_pct": change * 100,
                }
        is_degraded = len(degraded_metrics) > 0
        if is_degraded:
            logger.warning("Performance degradation detected: %s", list(degraded_metrics.keys()))
        return {
            "status": "degraded" if is_degraded else "healthy",
            "degraded": is_degraded,
            "details": degraded_metrics,
            "current_metrics": avg_metrics,
        }

    def get_history(self, last_n: Optional[int] = None) -> List[PerformanceSnapshot]:
        """Get performance history.

        Args:
            last_n: Number of recent snapshots to return. None for all.

        Returns:
            List of PerformanceSnapshot objects.
        """
        if last_n is None:
            return list(self._history)
        return list(self._history[-last_n:])

    def get_trend(self, metric: str) -> Dict[str, Any]:
        """Compute trend for a specific metric.

        Args:
            metric: Metric name to analyze.

        Returns:
            Dictionary with trend direction, slope, and values.
        """
        values = [s.metrics.get(metric) for s in self._history if metric in s.metrics]
        if len(values) < 2:
            return {"metric": metric, "direction": "insufficient_data", "slope": 0.0, "values": values}
        arr = np.array(values, dtype=np.float64)
        x = np.arange(len(arr), dtype=np.float64)
        slope = float(np.polyfit(x, arr, 1)[0])
        direction = "improving" if slope < 0 else "degrading" if slope > 0 else "stable"
        if metric in ("r_squared", "accuracy"):
            direction = "improving" if slope > 0 else "degrading" if slope < 0 else "stable"
        return {"metric": metric, "direction": direction, "slope": slope, "values": values}
