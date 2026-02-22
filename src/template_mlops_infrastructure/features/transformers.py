"""Feature transformers for infrastructure metrics."""

import logging
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class RollingStats:
    """Compute rolling statistics over a sliding window.

    Calculates mean, std, min, and max over a configurable window size.
    """

    def __init__(self, window: int = 10, stats: Optional[List[str]] = None):
        """Initialize RollingStats transformer.

        Args:
            window: Window size for rolling computation.
            stats: List of statistics to compute. Defaults to all.
        """
        self.window = window
        self.stats = stats or ["mean", "std", "min", "max"]

    def transform(self, data: np.ndarray) -> Dict[str, np.ndarray]:
        """Apply rolling statistics to input data.

        Args:
            data: 1D numpy array of values.

        Returns:
            Dictionary mapping stat names to numpy arrays.
        """
        n = len(data)
        results: Dict[str, np.ndarray] = {}
        for stat in self.stats:
            output = np.full(n, np.nan)
            for i in range(self.window - 1, n):
                window_data = data[i - self.window + 1 : i + 1]
                if stat == "mean":
                    output[i] = np.mean(window_data)
                elif stat == "std":
                    output[i] = np.std(window_data)
                elif stat == "min":
                    output[i] = np.min(window_data)
                elif stat == "max":
                    output[i] = np.max(window_data)
            results[stat] = output
        logger.debug("RollingStats(window=%d): computed %s", self.window, self.stats)
        return results

    def get_config(self) -> Dict:
        """Return serializable configuration."""
        return {"type": "RollingStats", "window": self.window, "stats": self.stats}


class LagFeatures:
    """Generate lagged versions of a time series.

    Creates features t-1, t-2, ..., t-n for a given input series.
    """

    def __init__(self, lags: Optional[List[int]] = None):
        """Initialize LagFeatures transformer.

        Args:
            lags: List of lag values. Defaults to [1, 2, 3].
        """
        self.lags = lags or [1, 2, 3]

    def transform(self, data: np.ndarray) -> Dict[str, np.ndarray]:
        """Apply lag transformation to input data.

        Args:
            data: 1D numpy array of values.

        Returns:
            Dictionary mapping lag labels to numpy arrays.
        """
        results: Dict[str, np.ndarray] = {}
        for lag in self.lags:
            lagged = np.full(len(data), np.nan)
            if lag < len(data):
                lagged[lag:] = data[:-lag] if lag > 0 else data
            results[f"lag_{lag}"] = lagged
        logger.debug("LagFeatures: created %d lag features", len(self.lags))
        return results

    def get_config(self) -> Dict:
        """Return serializable configuration."""
        return {"type": "LagFeatures", "lags": self.lags}


class DiffFeatures:
    """Compute first and second differences of a time series."""

    def __init__(self, orders: Optional[List[int]] = None):
        """Initialize DiffFeatures transformer.

        Args:
            orders: Difference orders to compute. Defaults to [1, 2].
        """
        self.orders = orders or [1, 2]

    def transform(self, data: np.ndarray) -> Dict[str, np.ndarray]:
        """Apply differencing to input data.

        Args:
            data: 1D numpy array of values.

        Returns:
            Dictionary mapping order labels to numpy arrays.
        """
        results: Dict[str, np.ndarray] = {}
        for order in self.orders:
            diff = data.copy()
            for _ in range(order):
                diff_result = np.full(len(diff), np.nan)
                diff_result[1:] = np.diff(diff)
                diff = diff_result
            results[f"diff_{order}"] = diff
        logger.debug("DiffFeatures: computed orders %s", self.orders)
        return results

    def get_config(self) -> Dict:
        """Return serializable configuration."""
        return {"type": "DiffFeatures", "orders": self.orders}


class RatioFeatures:
    """Compute ratios between two metric series."""

    def __init__(self, epsilon: float = 1e-10):
        """Initialize RatioFeatures transformer.

        Args:
            epsilon: Small value to avoid division by zero.
        """
        self.epsilon = epsilon

    def transform(self, numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
        """Compute ratio of numerator to denominator.

        Args:
            numerator: Numerator values.
            denominator: Denominator values.

        Returns:
            Numpy array of ratio values.
        """
        safe_denom = np.where(np.abs(denominator) < self.epsilon, self.epsilon, denominator)
        ratio = numerator / safe_denom
        logger.debug("RatioFeatures: computed ratio (len=%d)", len(ratio))
        return ratio

    def get_config(self) -> Dict:
        """Return serializable configuration."""
        return {"type": "RatioFeatures", "epsilon": self.epsilon}
