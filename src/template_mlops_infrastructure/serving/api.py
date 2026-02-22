"""REST API route handlers (logic only, no framework dependency)."""

import logging
import time
from typing import Any, Dict, Optional

import numpy as np

from .model_server import ModelServer
from .registry import ModelRegistry

logger = logging.getLogger(__name__)


class APIHandler:
    """Route handler logic for the model serving API.

    Provides predict, health, and model info endpoints as plain
    Python methods (no web framework coupling).
    """

    def __init__(self, server: ModelServer, registry: ModelRegistry):
        self._server = server
        self._registry = registry
        logger.info("APIHandler initialized")

    def predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Handle a prediction request.

        Args:
            payload: Dictionary with 'data' key containing a list of
                feature vectors (list of lists of numbers).

        Returns:
            Response dictionary with predictions or error.
        """
        if "data" not in payload:
            return {"error": "Missing 'data' field in request", "status": 400}
        try:
            data = np.array(payload["data"], dtype=np.float64)
        except (ValueError, TypeError) as exc:
            return {"error": f"Invalid data format: {exc}", "status": 400}
        try:
            result = self._server.predict(data)
            return {"predictions": result["predictions"], "model": result["model"], "version": result["version"], "status": 200}
        except RuntimeError as exc:
            return {"error": str(exc), "status": 503}

    def health(self) -> Dict[str, Any]:
        """Handle a health check request.

        Returns:
            Health status dictionary.
        """
        check = self._server.health_check()
        return {
            "status": 200,
            "health": check,
            "timestamp": time.time(),
        }

    def model_info(self, name: Optional[str] = None) -> Dict[str, Any]:
        """Handle a model info request.

        Args:
            name: Optional model name filter. If None, returns all models.

        Returns:
            Model information dictionary.
        """
        if name:
            versions = self._registry.list_versions(name)
            if not versions:
                return {"error": f"Model '{name}' not found", "status": 404}
            return {
                "status": 200,
                "model": name,
                "versions": [
                    {
                        "version": v.version,
                        "stage": v.stage.value,
                        "metrics": v.metrics,
                        "created_at": v.created_at,
                    }
                    for v in versions
                ],
            }
        models = self._registry.list_models()
        return {
            "status": 200,
            "models": models,
            "count": len(models),
        }

    def list_loaded_models(self) -> Dict[str, Any]:
        """List models currently loaded in the server.

        Returns:
            Dictionary with loaded model information.
        """
        models = self._server.list_models()
        return {
            "status": 200,
            "loaded_models": models,
            "count": len(models),
        }
