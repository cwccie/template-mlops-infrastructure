"""Feature store interface for saving and loading features."""

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class FeatureStore:
    """File-based feature store with versioning and metadata tracking.

    Features are stored as numpy arrays with associated metadata
    (name, version, shape, dtype, creation time, custom tags).
    """

    def __init__(self, base_path: str = "./feature_store"):
        self._base_path = Path(base_path)
        self._base_path.mkdir(parents=True, exist_ok=True)
        self._metadata_file = self._base_path / "metadata.json"
        self._metadata = self._load_metadata()
        logger.info("FeatureStore initialized at %s", self._base_path)

    def _load_metadata(self) -> Dict[str, Any]:
        """Load metadata from disk or initialize empty."""
        if self._metadata_file.exists():
            with open(self._metadata_file) as f:
                return json.load(f)
        return {"features": {}}

    def _save_metadata(self) -> None:
        """Persist metadata to disk."""
        with open(self._metadata_file, "w") as f:
            json.dump(self._metadata, f, indent=2)

    def save(
        self,
        name: str,
        version: str,
        data: np.ndarray,
        tags: Optional[Dict[str, str]] = None,
    ) -> str:
        """Save a feature array with metadata.

        Args:
            name: Feature name.
            version: Version string (e.g. "1.0").
            data: Numpy array of feature data.
            tags: Optional metadata tags.

        Returns:
            Storage key string (name/version).
        """
        key = f"{name}/{version}"
        feature_dir = self._base_path / name / version
        feature_dir.mkdir(parents=True, exist_ok=True)
        data_path = feature_dir / "data.npy"
        np.save(str(data_path), data)
        meta = {
            "name": name,
            "version": version,
            "shape": list(data.shape),
            "dtype": str(data.dtype),
            "created_at": time.time(),
            "tags": tags or {},
        }
        self._metadata["features"][key] = meta
        self._save_metadata()
        logger.info("Saved feature %s (shape=%s)", key, data.shape)
        return key

    def load(self, name: str, version: str) -> np.ndarray:
        """Load a feature array by name and version.

        Args:
            name: Feature name.
            version: Version string.

        Returns:
            Numpy array of feature data.

        Raises:
            FileNotFoundError: If the feature does not exist.
        """
        data_path = self._base_path / name / version / "data.npy"
        if not data_path.exists():
            raise FileNotFoundError(f"Feature {name}/{version} not found at {data_path}")
        data = np.load(str(data_path))
        logger.info("Loaded feature %s/%s (shape=%s)", name, version, data.shape)
        return data

    def list_features(self) -> List[Dict[str, Any]]:
        """List all available features with metadata.

        Returns:
            List of metadata dictionaries.
        """
        return list(self._metadata["features"].values())

    def get_metadata(self, name: str, version: str) -> Optional[Dict[str, Any]]:
        """Get metadata for a specific feature.

        Args:
            name: Feature name.
            version: Version string.

        Returns:
            Metadata dictionary or None if not found.
        """
        key = f"{name}/{version}"
        return self._metadata["features"].get(key)

    def delete(self, name: str, version: str) -> bool:
        """Delete a feature and its metadata.

        Args:
            name: Feature name.
            version: Version string.

        Returns:
            True if deleted, False if not found.
        """
        key = f"{name}/{version}"
        if key not in self._metadata["features"]:
            return False
        feature_dir = self._base_path / name / version
        data_path = feature_dir / "data.npy"
        if data_path.exists():
            data_path.unlink()
        if feature_dir.exists():
            feature_dir.rmdir()
        del self._metadata["features"][key]
        self._save_metadata()
        logger.info("Deleted feature %s", key)
        return True
