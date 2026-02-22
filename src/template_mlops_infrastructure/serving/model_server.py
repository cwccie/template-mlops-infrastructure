"""Model serving interface with versioned model loading."""

import logging
import time
from typing import Any, Dict, List, Optional

import numpy as np

from ..training.trainer import TrainedModel

logger = logging.getLogger(__name__)


class ModelServer:
    """Model serving interface with versioned model management.

    Supports loading, serving, and health checking of trained models.
    """

    def __init__(self, server_name: str = "mlops-model-server"):
        self._server_name = server_name
        self._models: Dict[str, Dict[int, TrainedModel]] = {}
        self._active_model: Optional[str] = None
        self._active_version: Optional[int] = None
        self._start_time = time.time()
        self._request_count = 0
        logger.info("ModelServer '%s' initialized", server_name)

    def load_model(self, name: str, version: int, model: TrainedModel) -> None:
        """Load a model into the server.

        Args:
            name: Model name.
            version: Model version number.
            model: TrainedModel instance.
        """
        if name not in self._models:
            self._models[name] = {}
        self._models[name][version] = model
        if self._active_model is None:
            self._active_model = name
            self._active_version = version
        logger.info("Loaded model %s v%d", name, version)

    def set_active(self, name: str, version: int) -> None:
        """Set the active model for serving.

        Args:
            name: Model name.
            version: Model version number.

        Raises:
            KeyError: If model/version not found.
        """
        if name not in self._models or version not in self._models[name]:
            raise KeyError(f"Model {name} v{version} not found")
        self._active_model = name
        self._active_version = version
        logger.info("Active model set to %s v%d", name, version)

    def predict(self, data: np.ndarray) -> Dict[str, Any]:
        """Generate predictions using the active model.

        Args:
            data: Input feature array.

        Returns:
            Dictionary with 'predictions', 'model', 'version', and 'timestamp'.

        Raises:
            RuntimeError: If no model is loaded.
        """
        if self._active_model is None or self._active_version is None:
            raise RuntimeError("No active model. Load a model first.")
        model = self._models[self._active_model][self._active_version]
        self._request_count += 1
        predictions = model.predict(data)
        logger.debug("Prediction request %d: %d samples", self._request_count, len(data))
        return {
            "predictions": predictions.tolist(),
            "model": self._active_model,
            "version": self._active_version,
            "timestamp": time.time(),
        }

    def health_check(self) -> Dict[str, Any]:
        """Return server health status.

        Returns:
            Dictionary with health information.
        """
        return {
            "status": "healthy",
            "server_name": self._server_name,
            "uptime_seconds": time.time() - self._start_time,
            "models_loaded": sum(len(versions) for versions in self._models.values()),
            "active_model": self._active_model,
            "active_version": self._active_version,
            "total_requests": self._request_count,
        }

    def list_models(self) -> List[Dict[str, Any]]:
        """List all loaded models.

        Returns:
            List of model info dictionaries.
        """
        models = []
        for name, versions in self._models.items():
            for version, model in versions.items():
                models.append({
                    "name": name,
                    "version": version,
                    "algorithm": model.algorithm,
                    "is_active": name == self._active_model and version == self._active_version,
                })
        return models
