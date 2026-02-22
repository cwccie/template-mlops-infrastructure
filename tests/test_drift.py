"""Tests for drift detection."""

import numpy as np

from template_mlops_infrastructure.monitoring.drift_detector import (
    DriftDetector,
    ks_test,
    population_stability_index,
)


class TestPSI:
    def test_identical_distributions(self):
        rng = np.random.default_rng(42)
        data = rng.normal(0, 1, 1000)
        psi = population_stability_index(data, data)
        assert psi < 0.1

    def test_shifted_distributions(self):
        rng = np.random.default_rng(42)
        reference = rng.normal(0, 1, 1000)
        current = rng.normal(3, 1, 1000)
        psi = population_stability_index(reference, current)
        assert psi > 0.25

    def test_moderate_shift(self):
        rng = np.random.default_rng(42)
        reference = rng.normal(0, 1, 1000)
        current = rng.normal(0.5, 1.2, 1000)
        psi = population_stability_index(reference, current)
        assert psi > 0.0

    def test_empty_arrays(self):
        psi = population_stability_index(np.array([]), np.array([1.0, 2.0]))
        assert psi == 0.0


class TestKSTest:
    def test_identical_distributions(self):
        rng = np.random.default_rng(42)
        data = rng.normal(0, 1, 500)
        ks_stat, p_value = ks_test(data, data)
        assert ks_stat == 0.0
        assert p_value >= 0.05

    def test_different_distributions(self):
        rng = np.random.default_rng(42)
        ref = rng.normal(0, 1, 500)
        cur = rng.normal(5, 1, 500)
        ks_stat, p_value = ks_test(ref, cur)
        assert ks_stat > 0.5


class TestDriftDetector:
    def test_no_drift(self):
        rng = np.random.default_rng(42)
        detector = DriftDetector(psi_threshold=0.25)
        reference = rng.normal(50, 10, 1000)
        detector.set_reference({"cpu": reference})
        current = rng.normal(50, 10, 1000)
        results = detector.check_drift({"cpu": current})
        assert len(results) == 1
        assert not results[0].is_drifted

    def test_drift_detected(self):
        rng = np.random.default_rng(42)
        detector = DriftDetector(psi_threshold=0.25)
        reference = rng.normal(50, 10, 1000)
        detector.set_reference({"cpu": reference})
        current = rng.normal(80, 20, 1000)
        results = detector.check_drift({"cpu": current})
        assert len(results) == 1
        assert results[0].is_drifted

    def test_missing_reference(self):
        detector = DriftDetector()
        results = detector.check_drift({"unknown": np.array([1.0, 2.0])})
        assert len(results) == 0

    def test_check_single_feature(self):
        rng = np.random.default_rng(42)
        detector = DriftDetector()
        detector.set_reference({"f1": rng.normal(0, 1, 500)})
        result = detector.check_feature("f1", rng.normal(0, 1, 500))
        assert result is not None
        assert result.feature_name == "f1"
