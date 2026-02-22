"""Tests for feature transformers."""

import numpy as np

from template_mlops_infrastructure.features.transformers import (
    DiffFeatures,
    LagFeatures,
    RatioFeatures,
    RollingStats,
)


class TestRollingStats:
    def test_basic_output_shape(self, sample_series):
        t = RollingStats(window=5)
        result = t.transform(sample_series)
        assert len(result) == 4
        for key in ["mean", "std", "min", "max"]:
            assert key in result
            assert len(result[key]) == len(sample_series)

    def test_nan_prefix(self, sample_series):
        t = RollingStats(window=10)
        result = t.transform(sample_series)
        assert np.all(np.isnan(result["mean"][:9]))
        assert not np.isnan(result["mean"][9])

    def test_rolling_mean_correctness(self):
        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        t = RollingStats(window=3, stats=["mean"])
        result = t.transform(data)
        assert np.isclose(result["mean"][2], 2.0)
        assert np.isclose(result["mean"][4], 4.0)

    def test_custom_stats(self, sample_series):
        t = RollingStats(window=5, stats=["min", "max"])
        result = t.transform(sample_series)
        assert len(result) == 2
        assert "min" in result
        assert "max" in result

    def test_get_config(self):
        t = RollingStats(window=7, stats=["mean"])
        config = t.get_config()
        assert config["type"] == "RollingStats"
        assert config["window"] == 7
        assert config["stats"] == ["mean"]


class TestLagFeatures:
    def test_basic_output(self, sample_series):
        t = LagFeatures(lags=[1, 2, 3])
        result = t.transform(sample_series)
        assert len(result) == 3
        for lag in [1, 2, 3]:
            assert f"lag_{lag}" in result

    def test_lag_values_correct(self):
        data = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        t = LagFeatures(lags=[1, 2])
        result = t.transform(data)
        assert np.isclose(result["lag_1"][1], 10.0)
        assert np.isclose(result["lag_1"][4], 40.0)
        assert np.isclose(result["lag_2"][2], 10.0)

    def test_nan_prefix(self):
        data = np.array([1.0, 2.0, 3.0, 4.0])
        t = LagFeatures(lags=[2])
        result = t.transform(data)
        assert np.isnan(result["lag_2"][0])
        assert np.isnan(result["lag_2"][1])
        assert not np.isnan(result["lag_2"][2])


class TestDiffFeatures:
    def test_first_difference(self):
        data = np.array([1.0, 3.0, 6.0, 10.0])
        t = DiffFeatures(orders=[1])
        result = t.transform(data)
        assert "diff_1" in result
        assert np.isclose(result["diff_1"][1], 2.0)
        assert np.isclose(result["diff_1"][2], 3.0)
        assert np.isclose(result["diff_1"][3], 4.0)

    def test_second_difference(self):
        data = np.array([1.0, 3.0, 6.0, 10.0])
        t = DiffFeatures(orders=[2])
        result = t.transform(data)
        assert "diff_2" in result
        valid = result["diff_2"][~np.isnan(result["diff_2"])]
        assert len(valid) > 0


class TestRatioFeatures:
    def test_basic_ratio(self):
        a = np.array([10.0, 20.0, 30.0])
        b = np.array([2.0, 5.0, 10.0])
        t = RatioFeatures()
        result = t.transform(a, b)
        assert np.isclose(result[0], 5.0)
        assert np.isclose(result[1], 4.0)
        assert np.isclose(result[2], 3.0)

    def test_division_by_zero_protection(self):
        a = np.array([10.0, 20.0])
        b = np.array([0.0, 0.0])
        t = RatioFeatures(epsilon=1e-10)
        result = t.transform(a, b)
        assert np.all(np.isfinite(result))
