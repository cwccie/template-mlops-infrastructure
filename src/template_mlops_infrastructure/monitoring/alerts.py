"""Alert rules: threshold-based, trend-based, and anomaly-based."""

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class AlertSeverity(str, Enum):
    """Alert severity levels."""

    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class AlertStatus(str, Enum):
    """Alert status."""

    FIRING = "firing"
    RESOLVED = "resolved"


@dataclass
class Alert:
    """A triggered alert."""

    rule_name: str
    severity: AlertSeverity
    status: AlertStatus
    message: str
    timestamp: float
    value: float
    threshold: float
    details: Dict[str, Any] = field(default_factory=dict)


class ThresholdRule:
    """Alert when a metric exceeds a static threshold."""

    def __init__(
        self,
        name: str,
        metric: str,
        threshold: float,
        comparison: str = "gt",
        severity: AlertSeverity = AlertSeverity.WARNING,
    ):
        """Initialize threshold rule.

        Args:
            name: Rule name.
            metric: Metric name to monitor.
            threshold: Threshold value.
            comparison: Comparison operator ('gt', 'lt', 'gte', 'lte').
            severity: Alert severity when triggered.
        """
        self.name = name
        self.metric = metric
        self.threshold = threshold
        self.comparison = comparison
        self.severity = severity

    def evaluate(self, value: float) -> Optional[Alert]:
        """Evaluate the rule against a value.

        Args:
            value: Current metric value.

        Returns:
            Alert if triggered, None otherwise.
        """
        triggered = False
        if self.comparison == "gt" and value > self.threshold:
            triggered = True
        elif self.comparison == "lt" and value < self.threshold:
            triggered = True
        elif self.comparison == "gte" and value >= self.threshold:
            triggered = True
        elif self.comparison == "lte" and value <= self.threshold:
            triggered = True
        if triggered:
            return Alert(
                rule_name=self.name,
                severity=self.severity,
                status=AlertStatus.FIRING,
                message=f"{self.metric} ({value:.4f}) {self.comparison} threshold ({self.threshold:.4f})",
                timestamp=time.time(),
                value=value,
                threshold=self.threshold,
            )
        return None


class TrendRule:
    """Alert when a metric degrades over N consecutive periods."""

    def __init__(
        self,
        name: str,
        metric: str,
        periods: int = 3,
        direction: str = "increasing",
        severity: AlertSeverity = AlertSeverity.WARNING,
    ):
        """Initialize trend rule.

        Args:
            name: Rule name.
            metric: Metric name.
            periods: Number of consecutive periods for trend detection.
            direction: Trend direction to alert on ('increasing' or 'decreasing').
            severity: Alert severity.
        """
        self.name = name
        self.metric = metric
        self.periods = periods
        self.direction = direction
        self.severity = severity

    def evaluate(self, values: List[float]) -> Optional[Alert]:
        """Evaluate the rule against a sequence of values.

        Args:
            values: List of metric values over time (oldest first).

        Returns:
            Alert if trend detected, None otherwise.
        """
        if len(values) < self.periods:
            return None
        recent = values[-self.periods :]
        if self.direction == "increasing":
            is_trend = all(recent[i] > recent[i - 1] for i in range(1, len(recent)))
        else:
            is_trend = all(recent[i] < recent[i - 1] for i in range(1, len(recent)))
        if is_trend:
            return Alert(
                rule_name=self.name,
                severity=self.severity,
                status=AlertStatus.FIRING,
                message=f"{self.metric} has been {self.direction} for {self.periods} consecutive periods",
                timestamp=time.time(),
                value=recent[-1],
                threshold=0.0,
                details={"recent_values": recent},
            )
        return None


class AnomalyRule:
    """Alert when a metric deviates significantly from historical patterns."""

    def __init__(
        self,
        name: str,
        metric: str,
        z_threshold: float = 3.0,
        min_samples: int = 10,
        severity: AlertSeverity = AlertSeverity.WARNING,
    ):
        """Initialize anomaly rule.

        Args:
            name: Rule name.
            metric: Metric name.
            z_threshold: Z-score threshold for anomaly detection.
            min_samples: Minimum historical samples required.
            severity: Alert severity.
        """
        self.name = name
        self.metric = metric
        self.z_threshold = z_threshold
        self.min_samples = min_samples
        self.severity = severity

    def evaluate(self, value: float, history: List[float]) -> Optional[Alert]:
        """Evaluate the rule against a value and its history.

        Args:
            value: Current metric value.
            history: Historical values for computing stats.

        Returns:
            Alert if anomaly detected, None otherwise.
        """
        if len(history) < self.min_samples:
            return None
        arr = np.array(history, dtype=np.float64)
        mean = float(np.mean(arr))
        std = float(np.std(arr))
        if std == 0:
            return None
        z_score = (value - mean) / std
        if abs(z_score) >= self.z_threshold:
            return Alert(
                rule_name=self.name,
                severity=self.severity,
                status=AlertStatus.FIRING,
                message=f"{self.metric} anomaly detected (z-score={z_score:.2f}, value={value:.4f})",
                timestamp=time.time(),
                value=value,
                threshold=self.z_threshold,
                details={"z_score": z_score, "mean": mean, "std": std},
            )
        return None


class AlertManager:
    """Manages alert rules and tracks alert history."""

    def __init__(self):
        self._threshold_rules: List[ThresholdRule] = []
        self._trend_rules: List[TrendRule] = []
        self._anomaly_rules: List[AnomalyRule] = []
        self._alert_history: List[Alert] = []
        self._handlers: List[Callable[[Alert], None]] = []
        logger.info("AlertManager initialized")

    def add_threshold_rule(self, rule: ThresholdRule) -> None:
        """Add a threshold-based alert rule."""
        self._threshold_rules.append(rule)

    def add_trend_rule(self, rule: TrendRule) -> None:
        """Add a trend-based alert rule."""
        self._trend_rules.append(rule)

    def add_anomaly_rule(self, rule: AnomalyRule) -> None:
        """Add an anomaly-based alert rule."""
        self._anomaly_rules.append(rule)

    def add_handler(self, handler: Callable[[Alert], None]) -> None:
        """Add an alert handler function."""
        self._handlers.append(handler)

    def evaluate_threshold(self, metric: str, value: float) -> List[Alert]:
        """Evaluate all threshold rules for a metric.

        Args:
            metric: Metric name.
            value: Current metric value.

        Returns:
            List of triggered alerts.
        """
        alerts = []
        for rule in self._threshold_rules:
            if rule.metric == metric:
                alert = rule.evaluate(value)
                if alert:
                    alerts.append(alert)
                    self._alert_history.append(alert)
                    self._notify(alert)
        return alerts

    def evaluate_trend(self, metric: str, values: List[float]) -> List[Alert]:
        """Evaluate all trend rules for a metric.

        Args:
            metric: Metric name.
            values: Historical metric values.

        Returns:
            List of triggered alerts.
        """
        alerts = []
        for rule in self._trend_rules:
            if rule.metric == metric:
                alert = rule.evaluate(values)
                if alert:
                    alerts.append(alert)
                    self._alert_history.append(alert)
                    self._notify(alert)
        return alerts

    def evaluate_anomaly(self, metric: str, value: float, history: List[float]) -> List[Alert]:
        """Evaluate all anomaly rules for a metric.

        Args:
            metric: Metric name.
            value: Current metric value.
            history: Historical metric values.

        Returns:
            List of triggered alerts.
        """
        alerts = []
        for rule in self._anomaly_rules:
            if rule.metric == metric:
                alert = rule.evaluate(value, history)
                if alert:
                    alerts.append(alert)
                    self._alert_history.append(alert)
                    self._notify(alert)
        return alerts

    def get_history(self, last_n: Optional[int] = None) -> List[Alert]:
        """Get alert history.

        Args:
            last_n: Number of recent alerts. None for all.

        Returns:
            List of Alert objects.
        """
        if last_n is None:
            return list(self._alert_history)
        return list(self._alert_history[-last_n:])

    def _notify(self, alert: Alert) -> None:
        """Notify all handlers of an alert."""
        for handler in self._handlers:
            try:
                handler(alert)
            except Exception:
                logger.exception("Alert handler failed for %s", alert.rule_name)
