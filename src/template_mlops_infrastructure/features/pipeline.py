"""Feature pipeline for chaining transformers."""

import json
import logging
from typing import Any, Dict, List, Union

import numpy as np

from .transformers import DiffFeatures, LagFeatures, RollingStats

logger = logging.getLogger(__name__)

TransformerType = Union[RollingStats, LagFeatures, DiffFeatures]


class FeaturePipeline:
    """Chain multiple feature transformers with a fit/transform interface.

    Supports serializable configuration for reproducible pipelines.
    """

    def __init__(self, name: str = "default"):
        """Initialize an empty feature pipeline.

        Args:
            name: Pipeline name for identification.
        """
        self.name = name
        self._steps: List[Dict[str, Any]] = []
        self._transformers: List[TransformerType] = []
        self._fitted = False

    def add_step(self, transformer: TransformerType, input_col: str = "raw") -> "FeaturePipeline":
        """Add a transformer step to the pipeline.

        Args:
            transformer: A transformer instance.
            input_col: Name of the input column/key to apply this transformer to.

        Returns:
            Self for method chaining.
        """
        self._transformers.append(transformer)
        self._steps.append({
            "config": transformer.get_config(),
            "input_col": input_col,
        })
        logger.info(
            "Added step %s (input=%s) to pipeline %s",
            transformer.get_config()["type"],
            input_col,
            self.name,
        )
        return self

    def fit(self, data: Dict[str, np.ndarray]) -> "FeaturePipeline":
        """Fit the pipeline (placeholder for stateful transformers).

        Args:
            data: Dictionary mapping column names to numpy arrays.

        Returns:
            Self for method chaining.
        """
        self._fitted = True
        logger.info("Pipeline %s fitted with %d columns", self.name, len(data))
        return self

    def transform(self, data: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Apply all transformer steps to the input data.

        Args:
            data: Dictionary mapping column names to numpy arrays.

        Returns:
            Dictionary with original data plus all generated features.

        Raises:
            RuntimeError: If pipeline has not been fitted.
        """
        if not self._fitted:
            raise RuntimeError("Pipeline must be fitted before transform. Call fit() first.")
        result = dict(data)
        for transformer, step in zip(self._transformers, self._steps):
            input_col = step["input_col"]
            if input_col not in result:
                logger.warning("Input column %s not found, skipping step", input_col)
                continue
            input_data = result[input_col]
            output = transformer.transform(input_data)
            if isinstance(output, dict):
                prefix = transformer.get_config()["type"].lower()
                for key, values in output.items():
                    result[f"{prefix}_{key}"] = values
            else:
                prefix = transformer.get_config()["type"].lower()
                result[f"{prefix}_output"] = output
        logger.info("Pipeline %s transform: %d input cols -> %d output cols", self.name, len(data), len(result))
        return result

    def fit_transform(self, data: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Fit and transform in a single call.

        Args:
            data: Dictionary mapping column names to numpy arrays.

        Returns:
            Transformed data dictionary.
        """
        return self.fit(data).transform(data)

    def get_config(self) -> Dict[str, Any]:
        """Return the full pipeline configuration.

        Returns:
            Serializable dictionary of pipeline configuration.
        """
        return {
            "name": self.name,
            "steps": self._steps,
        }

    def to_json(self) -> str:
        """Serialize pipeline config to JSON string."""
        return json.dumps(self.get_config(), indent=2)

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "FeaturePipeline":
        """Create a pipeline from a configuration dictionary.

        Args:
            config: Pipeline configuration dictionary.

        Returns:
            Configured FeaturePipeline instance.
        """
        pipeline = cls(name=config.get("name", "default"))
        transformer_map = {
            "RollingStats": RollingStats,
            "LagFeatures": LagFeatures,
            "DiffFeatures": DiffFeatures,
        }
        for step in config.get("steps", []):
            step_config = step["config"]
            t_type = step_config["type"]
            if t_type not in transformer_map:
                logger.warning("Unknown transformer type: %s", t_type)
                continue
            params = {k: v for k, v in step_config.items() if k != "type"}
            transformer = transformer_map[t_type](**params)
            pipeline.add_step(transformer, input_col=step.get("input_col", "raw"))
        return pipeline

    @property
    def num_steps(self) -> int:
        """Return the number of steps in the pipeline."""
        return len(self._steps)

    @property
    def is_fitted(self) -> bool:
        """Return whether the pipeline has been fitted."""
        return self._fitted
