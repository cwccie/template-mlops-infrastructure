"""Model training interface."""

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class TrainedModel:
    """Container for a trained model with metadata."""

    algorithm: str
    parameters: Dict[str, Any]
    coefficients: Optional[np.ndarray] = None
    intercept: float = 0.0
    train_metrics: Dict[str, float] = field(default_factory=dict)
    training_time: float = 0.0
    feature_names: list = field(default_factory=list)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Generate predictions from the trained model.

        Args:
            x: Input feature array (n_samples, n_features).

        Returns:
            Numpy array of predictions.
        """
        if self.coefficients is None:
            return np.zeros(x.shape[0])
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        return x @ self.coefficients + self.intercept


def _mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute mean squared error."""
    return float(np.mean((y_true - y_pred) ** 2))


def _mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute mean absolute error."""
    return float(np.mean(np.abs(y_true - y_pred)))


def _r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute R-squared coefficient of determination."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def train_linear_regression(x: np.ndarray, y: np.ndarray) -> TrainedModel:
    """Train a linear regression model using the normal equation.

    Args:
        x: Feature array (n_samples, n_features).
        y: Target array (n_samples,).

    Returns:
        TrainedModel with fitted coefficients.
    """
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    x_bias = np.column_stack([np.ones(x.shape[0]), x])
    try:
        theta = np.linalg.lstsq(x_bias, y, rcond=None)[0]
    except np.linalg.LinAlgError:
        logger.warning("Singular matrix in linear regression, using pseudo-inverse")
        theta = np.linalg.pinv(x_bias) @ y
    intercept = theta[0]
    coefficients = theta[1:]
    return TrainedModel(
        algorithm="linear_regression",
        parameters={},
        coefficients=coefficients,
        intercept=float(intercept),
    )


def train_decision_tree_stub(x: np.ndarray, y: np.ndarray, max_depth: int = 3) -> TrainedModel:
    """Train a simple decision tree stub using mean predictions.

    This is a simplified mock that uses feature-based mean splitting
    rather than a full tree implementation.

    Args:
        x: Feature array (n_samples, n_features).
        y: Target array (n_samples,).
        max_depth: Maximum tree depth (controls split granularity).

    Returns:
        TrainedModel with stub parameters.
    """
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    n_features = x.shape[1]
    best_feature = 0
    best_threshold = float(np.median(x[:, 0]))
    if n_features > 1:
        correlations = []
        for i in range(n_features):
            corr = np.abs(np.corrcoef(x[:, i], y)[0, 1])
            correlations.append(corr if not np.isnan(corr) else 0.0)
        best_feature = int(np.argmax(correlations))
        best_threshold = float(np.median(x[:, best_feature]))
    left_mask = x[:, best_feature] <= best_threshold
    right_mask = ~left_mask
    left_mean = float(np.mean(y[left_mask])) if np.any(left_mask) else float(np.mean(y))
    right_mean = float(np.mean(y[right_mask])) if np.any(right_mask) else float(np.mean(y))
    coefficients = np.array([best_feature, best_threshold, left_mean, right_mean])
    return TrainedModel(
        algorithm="decision_tree_stub",
        parameters={"max_depth": max_depth, "best_feature": best_feature, "threshold": best_threshold},
        coefficients=coefficients,
        intercept=0.0,
    )


def train(
    x: np.ndarray,
    y: np.ndarray,
    config: Optional[Dict[str, Any]] = None,
) -> TrainedModel:
    """Train a model using the specified algorithm.

    Args:
        x: Feature array (n_samples, n_features).
        y: Target array (n_samples,).
        config: Training configuration with 'algorithm' key.
            Supported: 'linear_regression', 'decision_tree'.

    Returns:
        TrainedModel instance.
    """
    if config is None:
        config = {}
    algorithm = config.get("algorithm", "linear_regression")
    start_time = time.time()
    if algorithm == "linear_regression":
        model = train_linear_regression(x, y)
    elif algorithm == "decision_tree":
        max_depth = config.get("max_depth", 3)
        model = train_decision_tree_stub(x, y, max_depth=max_depth)
    else:
        logger.warning("Unknown algorithm %s, defaulting to linear_regression", algorithm)
        model = train_linear_regression(x, y)
    model.training_time = time.time() - start_time
    y_pred = model.predict(x)
    model.train_metrics = {
        "mse": _mean_squared_error(y, y_pred),
        "mae": _mean_absolute_error(y, y_pred),
        "r_squared": _r_squared(y, y_pred),
    }
    logger.info(
        "Trained %s model in %.3fs (MSE=%.4f, R2=%.4f)",
        algorithm,
        model.training_time,
        model.train_metrics["mse"],
        model.train_metrics["r_squared"],
    )
    return model
