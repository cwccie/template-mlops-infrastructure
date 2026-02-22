"""Experiment tracking with an MLflow-compatible interface."""

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class Run:
    """A single experiment run."""

    run_id: str
    experiment_name: str
    status: str = "RUNNING"
    start_time: float = 0.0
    end_time: float = 0.0
    parameters: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, float] = field(default_factory=dict)
    artifacts: Dict[str, str] = field(default_factory=dict)
    tags: Dict[str, str] = field(default_factory=dict)


class ExperimentTracker:
    """In-memory experiment tracker with an MLflow-compatible interface.

    Tracks parameters, metrics, and artifacts across experiment runs.
    """

    def __init__(self):
        self._experiments: Dict[str, List[Run]] = {}
        self._active_run: Optional[Run] = None
        self._run_counter = 0
        logger.info("ExperimentTracker initialized")

    def create_experiment(self, name: str) -> str:
        """Create a new experiment.

        Args:
            name: Experiment name.

        Returns:
            Experiment name as identifier.
        """
        if name not in self._experiments:
            self._experiments[name] = []
            logger.info("Created experiment: %s", name)
        return name

    def start_run(self, experiment_name: str, tags: Optional[Dict[str, str]] = None) -> Run:
        """Start a new run in an experiment.

        Args:
            experiment_name: Name of the experiment.
            tags: Optional tags for the run.

        Returns:
            The created Run object.

        Raises:
            RuntimeError: If a run is already active.
        """
        if self._active_run is not None:
            raise RuntimeError("A run is already active. Call end_run() first.")
        self.create_experiment(experiment_name)
        self._run_counter += 1
        run = Run(
            run_id=f"run_{self._run_counter:04d}",
            experiment_name=experiment_name,
            start_time=time.time(),
            tags=tags or {},
        )
        self._active_run = run
        logger.info("Started run %s in experiment %s", run.run_id, experiment_name)
        return run

    def end_run(self, status: str = "COMPLETED") -> Optional[Run]:
        """End the active run.

        Args:
            status: Final run status.

        Returns:
            The completed Run object, or None if no run was active.
        """
        if self._active_run is None:
            logger.warning("No active run to end")
            return None
        self._active_run.status = status
        self._active_run.end_time = time.time()
        self._experiments[self._active_run.experiment_name].append(self._active_run)
        run = self._active_run
        self._active_run = None
        logger.info("Ended run %s with status %s", run.run_id, status)
        return run

    def log_param(self, key: str, value: Any) -> None:
        """Log a parameter to the active run.

        Args:
            key: Parameter name.
            value: Parameter value.

        Raises:
            RuntimeError: If no run is active.
        """
        if self._active_run is None:
            raise RuntimeError("No active run. Call start_run() first.")
        self._active_run.parameters[key] = value
        logger.debug("Logged param: %s=%s", key, value)

    def log_params(self, params: Dict[str, Any]) -> None:
        """Log multiple parameters to the active run.

        Args:
            params: Dictionary of parameter name-value pairs.
        """
        for key, value in params.items():
            self.log_param(key, value)

    def log_metric(self, key: str, value: float) -> None:
        """Log a metric to the active run.

        Args:
            key: Metric name.
            value: Metric value.

        Raises:
            RuntimeError: If no run is active.
        """
        if self._active_run is None:
            raise RuntimeError("No active run. Call start_run() first.")
        self._active_run.metrics[key] = value
        logger.debug("Logged metric: %s=%f", key, value)

    def log_metrics(self, metrics: Dict[str, float]) -> None:
        """Log multiple metrics to the active run.

        Args:
            metrics: Dictionary of metric name-value pairs.
        """
        for key, value in metrics.items():
            self.log_metric(key, value)

    def log_artifact(self, key: str, path: str) -> None:
        """Log an artifact path to the active run.

        Args:
            key: Artifact name.
            path: Path to the artifact.

        Raises:
            RuntimeError: If no run is active.
        """
        if self._active_run is None:
            raise RuntimeError("No active run. Call start_run() first.")
        self._active_run.artifacts[key] = path
        logger.debug("Logged artifact: %s=%s", key, path)

    def get_run(self, run_id: str) -> Optional[Run]:
        """Get a run by ID.

        Args:
            run_id: The run identifier.

        Returns:
            Run object or None if not found.
        """
        for runs in self._experiments.values():
            for run in runs:
                if run.run_id == run_id:
                    return run
        return None

    def list_runs(self, experiment_name: str) -> List[Run]:
        """List all runs in an experiment.

        Args:
            experiment_name: Experiment name.

        Returns:
            List of Run objects.
        """
        return list(self._experiments.get(experiment_name, []))

    def get_best_run(self, experiment_name: str, metric: str, minimize: bool = True) -> Optional[Run]:
        """Get the best run by a specific metric.

        Args:
            experiment_name: Experiment name.
            metric: Metric name to optimize.
            minimize: If True, lower is better.

        Returns:
            Best Run object or None.
        """
        runs = self.list_runs(experiment_name)
        valid_runs = [r for r in runs if metric in r.metrics]
        if not valid_runs:
            return None
        if minimize:
            return min(valid_runs, key=lambda r: r.metrics[metric])
        return max(valid_runs, key=lambda r: r.metrics[metric])

    @property
    def active_run(self) -> Optional[Run]:
        """Return the currently active run."""
        return self._active_run
