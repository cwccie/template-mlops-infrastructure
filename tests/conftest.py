"""Shared test fixtures."""

import numpy as np
import pytest


@pytest.fixture
def rng():
    """Deterministic random number generator."""
    return np.random.default_rng(42)


@pytest.fixture
def sample_series(rng):
    """Generate a sample time series."""
    return rng.normal(50, 10, 100)


@pytest.fixture
def sample_features(rng):
    """Generate sample feature arrays."""
    return {
        "cpu": rng.normal(50, 10, 100),
        "memory": rng.normal(70, 5, 100),
        "network": rng.normal(1e6, 1e5, 100),
    }


@pytest.fixture
def training_data(rng):
    """Generate sample training data."""
    x = rng.normal(0, 1, (200, 3))
    y = 2.0 * x[:, 0] - 1.5 * x[:, 1] + 0.5 * x[:, 2] + rng.normal(0, 0.1, 200)
    return x, y
