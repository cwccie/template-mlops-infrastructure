"""Model registry for versioned model management."""

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class ModelStage(str, Enum):
    """Model lifecycle stages."""

    NONE = "none"
    STAGING = "staging"
    PRODUCTION = "production"
    ARCHIVED = "archived"


@dataclass
class ModelVersion:
    """A versioned model entry in the registry."""

    name: str
    version: int
    stage: ModelStage = ModelStage.NONE
    description: str = ""
    created_at: float = 0.0
    updated_at: float = 0.0
    metrics: Dict[str, float] = field(default_factory=dict)
    parameters: Dict[str, Any] = field(default_factory=dict)
    artifact_path: str = ""
    tags: Dict[str, str] = field(default_factory=dict)


class ModelRegistry:
    """In-memory model registry with stage promotion.

    Supports registering models, promoting through stages
    (none -> staging -> production -> archived), and querying versions.
    """

    def __init__(self):
        self._registry: Dict[str, Dict[int, ModelVersion]] = {}
        self._version_counters: Dict[str, int] = {}
        logger.info("ModelRegistry initialized")

    def register(
        self,
        name: str,
        description: str = "",
        metrics: Optional[Dict[str, float]] = None,
        parameters: Optional[Dict[str, Any]] = None,
        artifact_path: str = "",
        tags: Optional[Dict[str, str]] = None,
    ) -> ModelVersion:
        """Register a new model version.

        Args:
            name: Model name.
            description: Version description.
            metrics: Training/evaluation metrics.
            parameters: Model parameters.
            artifact_path: Path to model artifact.
            tags: Additional tags.

        Returns:
            The created ModelVersion.
        """
        if name not in self._registry:
            self._registry[name] = {}
            self._version_counters[name] = 0
        self._version_counters[name] += 1
        version = self._version_counters[name]
        now = time.time()
        mv = ModelVersion(
            name=name,
            version=version,
            description=description,
            created_at=now,
            updated_at=now,
            metrics=metrics or {},
            parameters=parameters or {},
            artifact_path=artifact_path,
            tags=tags or {},
        )
        self._registry[name][version] = mv
        logger.info("Registered %s v%d", name, version)
        return mv

    def promote(self, name: str, version: int, stage: ModelStage) -> ModelVersion:
        """Promote a model version to a new stage.

        If promoting to production, any existing production version
        is moved to archived.

        Args:
            name: Model name.
            version: Version number.
            stage: Target stage.

        Returns:
            Updated ModelVersion.

        Raises:
            KeyError: If model/version not found.
        """
        if name not in self._registry or version not in self._registry[name]:
            raise KeyError(f"Model {name} v{version} not found")
        if stage == ModelStage.PRODUCTION:
            for v, mv in self._registry[name].items():
                if mv.stage == ModelStage.PRODUCTION and v != version:
                    mv.stage = ModelStage.ARCHIVED
                    mv.updated_at = time.time()
                    logger.info("Archived %s v%d (replaced by v%d)", name, v, version)
        mv = self._registry[name][version]
        mv.stage = stage
        mv.updated_at = time.time()
        logger.info("Promoted %s v%d to %s", name, version, stage.value)
        return mv

    def get_version(self, name: str, version: int) -> Optional[ModelVersion]:
        """Get a specific model version.

        Args:
            name: Model name.
            version: Version number.

        Returns:
            ModelVersion or None if not found.
        """
        if name not in self._registry:
            return None
        return self._registry[name].get(version)

    def get_production_version(self, name: str) -> Optional[ModelVersion]:
        """Get the current production version of a model.

        Args:
            name: Model name.

        Returns:
            Production ModelVersion or None.
        """
        if name not in self._registry:
            return None
        for mv in self._registry[name].values():
            if mv.stage == ModelStage.PRODUCTION:
                return mv
        return None

    def list_versions(self, name: str) -> List[ModelVersion]:
        """List all versions of a model.

        Args:
            name: Model name.

        Returns:
            List of ModelVersion objects.
        """
        if name not in self._registry:
            return []
        return list(self._registry[name].values())

    def list_models(self) -> List[str]:
        """List all registered model names.

        Returns:
            List of model name strings.
        """
        return list(self._registry.keys())

    def get_metadata(self, name: str, version: int) -> Optional[Dict[str, Any]]:
        """Get metadata for a model version.

        Args:
            name: Model name.
            version: Version number.

        Returns:
            Metadata dictionary or None.
        """
        mv = self.get_version(name, version)
        if mv is None:
            return None
        return {
            "name": mv.name,
            "version": mv.version,
            "stage": mv.stage.value,
            "description": mv.description,
            "created_at": mv.created_at,
            "updated_at": mv.updated_at,
            "metrics": mv.metrics,
            "parameters": mv.parameters,
            "artifact_path": mv.artifact_path,
            "tags": mv.tags,
        }

    def delete_version(self, name: str, version: int) -> bool:
        """Delete a model version.

        Args:
            name: Model name.
            version: Version number.

        Returns:
            True if deleted, False if not found.
        """
        if name not in self._registry or version not in self._registry[name]:
            return False
        del self._registry[name][version]
        if not self._registry[name]:
            del self._registry[name]
            del self._version_counters[name]
        logger.info("Deleted %s v%d", name, version)
        return True
