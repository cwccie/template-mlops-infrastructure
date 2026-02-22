"""Tests for model registry."""

import pytest

from template_mlops_infrastructure.serving.registry import (
    ModelRegistry,
    ModelStage,
)


class TestModelRegistry:
    def test_register_model(self):
        reg = ModelRegistry()
        mv = reg.register("test-model", description="first version", metrics={"rmse": 0.15})
        assert mv.name == "test-model"
        assert mv.version == 1
        assert mv.stage == ModelStage.NONE
        assert mv.metrics["rmse"] == 0.15

    def test_auto_increment_version(self):
        reg = ModelRegistry()
        v1 = reg.register("model-a")
        v2 = reg.register("model-a")
        v3 = reg.register("model-a")
        assert v1.version == 1
        assert v2.version == 2
        assert v3.version == 3

    def test_promote_to_staging(self):
        reg = ModelRegistry()
        reg.register("model-a")
        mv = reg.promote("model-a", 1, ModelStage.STAGING)
        assert mv.stage == ModelStage.STAGING

    def test_promote_to_production_archives_previous(self):
        reg = ModelRegistry()
        reg.register("model-a")
        reg.register("model-a")
        reg.promote("model-a", 1, ModelStage.PRODUCTION)
        reg.promote("model-a", 2, ModelStage.PRODUCTION)
        v1 = reg.get_version("model-a", 1)
        v2 = reg.get_version("model-a", 2)
        assert v1.stage == ModelStage.ARCHIVED
        assert v2.stage == ModelStage.PRODUCTION

    def test_get_production_version(self):
        reg = ModelRegistry()
        reg.register("model-a")
        reg.register("model-a")
        reg.promote("model-a", 2, ModelStage.PRODUCTION)
        prod = reg.get_production_version("model-a")
        assert prod is not None
        assert prod.version == 2

    def test_list_versions(self):
        reg = ModelRegistry()
        reg.register("model-a")
        reg.register("model-a")
        reg.register("model-b")
        versions = reg.list_versions("model-a")
        assert len(versions) == 2

    def test_list_models(self):
        reg = ModelRegistry()
        reg.register("model-a")
        reg.register("model-b")
        models = reg.list_models()
        assert "model-a" in models
        assert "model-b" in models

    def test_get_metadata(self):
        reg = ModelRegistry()
        reg.register("model-a", description="test", metrics={"rmse": 0.1}, tags={"env": "dev"})
        meta = reg.get_metadata("model-a", 1)
        assert meta is not None
        assert meta["description"] == "test"
        assert meta["tags"]["env"] == "dev"

    def test_delete_version(self):
        reg = ModelRegistry()
        reg.register("model-a")
        reg.register("model-a")
        assert reg.delete_version("model-a", 1)
        assert reg.get_version("model-a", 1) is None
        assert reg.get_version("model-a", 2) is not None

    def test_promote_nonexistent_raises(self):
        reg = ModelRegistry()
        with pytest.raises(KeyError):
            reg.promote("nonexistent", 1, ModelStage.PRODUCTION)

    def test_delete_nonexistent(self):
        reg = ModelRegistry()
        assert not reg.delete_version("nonexistent", 1)
