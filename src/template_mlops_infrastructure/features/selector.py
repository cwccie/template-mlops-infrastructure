"""Feature selection methods."""

import logging
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class VarianceThreshold:
    """Remove features with variance below a threshold."""

    def __init__(self, threshold: float = 0.01):
        """Initialize with variance threshold.

        Args:
            threshold: Minimum variance to retain a feature.
        """
        self.threshold = threshold
        self._variances: Optional[Dict[str, float]] = None

    def fit(self, features: Dict[str, np.ndarray]) -> "VarianceThreshold":
        """Compute variance for each feature.

        Args:
            features: Dictionary mapping feature names to numpy arrays.

        Returns:
            Self for method chaining.
        """
        self._variances = {}
        for name, data in features.items():
            valid = data[~np.isnan(data)]
            self._variances[name] = float(np.var(valid)) if len(valid) > 0 else 0.0
        logger.info("Computed variances for %d features", len(self._variances))
        return self

    def transform(self, features: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Remove low-variance features.

        Args:
            features: Dictionary mapping feature names to numpy arrays.

        Returns:
            Filtered dictionary with only high-variance features.

        Raises:
            RuntimeError: If not fitted.
        """
        if self._variances is None:
            raise RuntimeError("Must call fit() before transform().")
        selected = {}
        for name, data in features.items():
            if name in self._variances and self._variances[name] >= self.threshold:
                selected[name] = data
        logger.info("Variance threshold: %d -> %d features", len(features), len(selected))
        return selected

    def get_selected_features(self) -> List[str]:
        """Return names of features passing the threshold."""
        if self._variances is None:
            return []
        return [name for name, var in self._variances.items() if var >= self.threshold]


class CorrelationFilter:
    """Remove features highly correlated with each other."""

    def __init__(self, threshold: float = 0.95):
        """Initialize with correlation threshold.

        Args:
            threshold: Maximum absolute correlation allowed between features.
        """
        self.threshold = threshold
        self._to_drop: List[str] = []

    def fit(self, features: Dict[str, np.ndarray]) -> "CorrelationFilter":
        """Identify correlated features to drop.

        Args:
            features: Dictionary mapping feature names to numpy arrays.

        Returns:
            Self for method chaining.
        """
        names = list(features.keys())
        n = len(names)
        self._to_drop = []
        dropped_set: set = set()
        for i in range(n):
            if names[i] in dropped_set:
                continue
            for j in range(i + 1, n):
                if names[j] in dropped_set:
                    continue
                data_i = features[names[i]]
                data_j = features[names[j]]
                mask = ~(np.isnan(data_i) | np.isnan(data_j))
                if np.sum(mask) < 3:
                    continue
                corr = np.abs(np.corrcoef(data_i[mask], data_j[mask])[0, 1])
                if corr >= self.threshold:
                    self._to_drop.append(names[j])
                    dropped_set.add(names[j])
        logger.info("Correlation filter: identified %d features to drop", len(self._to_drop))
        return self

    def transform(self, features: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Remove correlated features.

        Args:
            features: Dictionary mapping feature names to numpy arrays.

        Returns:
            Filtered dictionary.
        """
        return {name: data for name, data in features.items() if name not in self._to_drop}


class ImportanceSelector:
    """Select features based on importance scores (mock implementation)."""

    def __init__(self, top_k: int = 10):
        """Initialize with number of top features to keep.

        Args:
            top_k: Number of features to select.
        """
        self.top_k = top_k
        self._importances: Optional[Dict[str, float]] = None

    def fit(self, features: Dict[str, np.ndarray], target: Optional[np.ndarray] = None) -> "ImportanceSelector":
        """Compute mock feature importances.

        Uses variance as a proxy for importance in this mock implementation.

        Args:
            features: Dictionary mapping feature names to numpy arrays.
            target: Optional target array (unused in mock).

        Returns:
            Self for method chaining.
        """
        self._importances = {}
        for name, data in features.items():
            valid = data[~np.isnan(data)]
            self._importances[name] = float(np.var(valid)) if len(valid) > 0 else 0.0
        logger.info("Computed importances for %d features", len(self._importances))
        return self

    def transform(self, features: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Select top-k features by importance.

        Args:
            features: Dictionary mapping feature names to numpy arrays.

        Returns:
            Filtered dictionary with top-k features.

        Raises:
            RuntimeError: If not fitted.
        """
        if self._importances is None:
            raise RuntimeError("Must call fit() before transform().")
        sorted_features = sorted(self._importances.items(), key=lambda x: x[1], reverse=True)
        top_names = {name for name, _ in sorted_features[: self.top_k]}
        selected = {name: data for name, data in features.items() if name in top_names}
        logger.info("Importance selector: %d -> %d features", len(features), len(selected))
        return selected

    def get_importances(self) -> Dict[str, float]:
        """Return computed feature importances."""
        return dict(self._importances) if self._importances else {}
