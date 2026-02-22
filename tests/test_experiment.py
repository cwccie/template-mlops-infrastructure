"""Tests for experiment tracking."""

import pytest

from template_mlops_infrastructure.training.experiment import ExperimentTracker


class TestExperimentTracker:
    def test_create_experiment(self):
        tracker = ExperimentTracker()
        name = tracker.create_experiment("test-exp")
        assert name == "test-exp"

    def test_start_and_end_run(self):
        tracker = ExperimentTracker()
        run = tracker.start_run("test-exp")
        assert run.status == "RUNNING"
        assert tracker.active_run is not None
        ended = tracker.end_run()
        assert ended.status == "COMPLETED"
        assert tracker.active_run is None

    def test_log_params_and_metrics(self):
        tracker = ExperimentTracker()
        run = tracker.start_run("test-exp")
        tracker.log_param("lr", 0.01)
        tracker.log_params({"batch_size": 32, "epochs": 10})
        tracker.log_metric("loss", 0.5)
        tracker.log_metrics({"accuracy": 0.95, "f1": 0.92})
        assert run.parameters["lr"] == 0.01
        assert run.parameters["batch_size"] == 32
        assert run.metrics["loss"] == 0.5
        assert run.metrics["accuracy"] == 0.95
        tracker.end_run()

    def test_log_artifact(self):
        tracker = ExperimentTracker()
        tracker.start_run("test-exp")
        tracker.log_artifact("model", "/path/to/model.pkl")
        assert tracker.active_run.artifacts["model"] == "/path/to/model.pkl"
        tracker.end_run()

    def test_no_active_run_raises(self):
        tracker = ExperimentTracker()
        with pytest.raises(RuntimeError, match="No active run"):
            tracker.log_param("key", "value")
        with pytest.raises(RuntimeError, match="No active run"):
            tracker.log_metric("key", 0.0)
        with pytest.raises(RuntimeError, match="No active run"):
            tracker.log_artifact("key", "path")

    def test_double_start_raises(self):
        tracker = ExperimentTracker()
        tracker.start_run("exp1")
        with pytest.raises(RuntimeError, match="already active"):
            tracker.start_run("exp2")
        tracker.end_run()

    def test_list_runs(self):
        tracker = ExperimentTracker()
        tracker.start_run("exp")
        tracker.log_metric("loss", 0.5)
        tracker.end_run()
        tracker.start_run("exp")
        tracker.log_metric("loss", 0.3)
        tracker.end_run()
        runs = tracker.list_runs("exp")
        assert len(runs) == 2

    def test_get_best_run(self):
        tracker = ExperimentTracker()
        tracker.start_run("exp")
        tracker.log_metric("loss", 0.5)
        tracker.end_run()
        tracker.start_run("exp")
        tracker.log_metric("loss", 0.3)
        tracker.end_run()
        tracker.start_run("exp")
        tracker.log_metric("loss", 0.8)
        tracker.end_run()
        best = tracker.get_best_run("exp", "loss", minimize=True)
        assert best is not None
        assert best.metrics["loss"] == 0.3

    def test_get_run_by_id(self):
        tracker = ExperimentTracker()
        run = tracker.start_run("exp")
        tracker.end_run()
        found = tracker.get_run(run.run_id)
        assert found is not None
        assert found.run_id == run.run_id
