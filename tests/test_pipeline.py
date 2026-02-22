"""Tests for feature pipeline."""

import json

import pytest

from template_mlops_infrastructure.features.pipeline import FeaturePipeline
from template_mlops_infrastructure.features.transformers import (
    DiffFeatures,
    LagFeatures,
    RollingStats,
)


class TestFeaturePipeline:
    def test_empty_pipeline(self):
        p = FeaturePipeline(name="empty")
        assert p.num_steps == 0
        assert not p.is_fitted

    def test_add_steps(self):
        p = FeaturePipeline()
        p.add_step(RollingStats(window=5), input_col="raw")
        p.add_step(LagFeatures(lags=[1, 2]), input_col="raw")
        assert p.num_steps == 2

    def test_fit_transform(self, sample_series):
        p = FeaturePipeline(name="test")
        p.add_step(RollingStats(window=5, stats=["mean"]), input_col="raw")
        result = p.fit_transform({"raw": sample_series})
        assert "raw" in result
        assert "rollingstats_mean" in result
        assert p.is_fitted

    def test_transform_without_fit_raises(self, sample_series):
        p = FeaturePipeline()
        p.add_step(RollingStats(window=5), input_col="raw")
        with pytest.raises(RuntimeError, match="fitted"):
            p.transform({"raw": sample_series})

    def test_chaining_multiple_transformers(self, sample_series):
        p = FeaturePipeline(name="chain")
        p.add_step(RollingStats(window=5, stats=["mean", "std"]), input_col="raw")
        p.add_step(LagFeatures(lags=[1, 2]), input_col="raw")
        p.add_step(DiffFeatures(orders=[1]), input_col="raw")
        result = p.fit_transform({"raw": sample_series})
        assert "rollingstats_mean" in result
        assert "rollingstats_std" in result
        assert "lagfeatures_lag_1" in result
        assert "lagfeatures_lag_2" in result
        assert "difffeatures_diff_1" in result
        assert len(result) >= 6

    def test_method_chaining(self):
        p = FeaturePipeline()
        result = p.add_step(RollingStats(window=3), input_col="raw")
        assert result is p

    def test_serialization(self):
        p = FeaturePipeline(name="serialize-test")
        p.add_step(RollingStats(window=7, stats=["mean"]), input_col="raw")
        p.add_step(LagFeatures(lags=[1, 3, 5]), input_col="raw")
        config = p.get_config()
        assert config["name"] == "serialize-test"
        assert len(config["steps"]) == 2
        json_str = p.to_json()
        parsed = json.loads(json_str)
        assert parsed["name"] == "serialize-test"

    def test_from_config(self, sample_series):
        config = {
            "name": "restored",
            "steps": [
                {"config": {"type": "RollingStats", "window": 5, "stats": ["mean"]}, "input_col": "raw"},
                {"config": {"type": "LagFeatures", "lags": [1, 2]}, "input_col": "raw"},
            ],
        }
        p = FeaturePipeline.from_config(config)
        assert p.name == "restored"
        assert p.num_steps == 2
        result = p.fit_transform({"raw": sample_series})
        assert "rollingstats_mean" in result
        assert "lagfeatures_lag_1" in result
