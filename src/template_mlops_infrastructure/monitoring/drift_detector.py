"""Data drift detection using PSI and KS test."""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class DriftResult:
    """Result of a drift detection check."""

    feature_name: str
    method: str
    statistic: float
    threshold: float
    is_drifted: bool
    details: Dict[str, float]


def population_stability_index(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
    epsilon: float = 1e-4,
) -> float:
    """Calculate Population Stability Index (PSI).

    PSI measures the shift in distribution between a reference and
    current dataset.

    Args:
        reference: Reference (baseline) distribution values.
        current: Current (production) distribution values.
        n_bins: Number of bins for histogram.
        epsilon: Small value to avoid log(0).

    Returns:
        PSI value. Interpretation:
        - PSI < 0.1: No significant shift
        - 0.1 <= PSI < 0.25: Moderate shift
        - PSI >= 0.25: Significant shift
    """
    ref_clean = reference[~np.isnan(reference)]
    cur_clean = current[~np.isnan(current)]
    if len(ref_clean) == 0 or len(cur_clean) == 0:
        return 0.0
    breakpoints = np.linspace(
        min(ref_clean.min(), cur_clean.min()),
        max(ref_clean.max(), cur_clean.max()),
        n_bins + 1,
    )
    ref_counts, _ = np.histogram(ref_clean, bins=breakpoints)
    cur_counts, _ = np.histogram(cur_clean, bins=breakpoints)
    ref_pct = ref_counts / len(ref_clean) + epsilon
    cur_pct = cur_counts / len(cur_clean) + epsilon
    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return float(psi)


def ks_test(reference: np.ndarray, current: np.ndarray) -> Tuple[float, float]:
    """Perform a two-sample Kolmogorov-Smirnov test.

    Args:
        reference: Reference distribution values.
        current: Current distribution values.

    Returns:
        Tuple of (ks_statistic, approximate_p_value).
    """
    ref_clean = np.sort(reference[~np.isnan(reference)])
    cur_clean = np.sort(current[~np.isnan(current)])
    if len(ref_clean) == 0 or len(cur_clean) == 0:
        return 0.0, 1.0
    all_values = np.concatenate([ref_clean, cur_clean])
    all_values = np.sort(np.unique(all_values))
    ref_cdf = np.searchsorted(ref_clean, all_values, side="right") / len(ref_clean)
    cur_cdf = np.searchsorted(cur_clean, all_values, side="right") / len(cur_clean)
    ks_stat = float(np.max(np.abs(ref_cdf - cur_cdf)))
    n = len(ref_clean) * len(cur_clean) / (len(ref_clean) + len(cur_clean))
    p_value = float(np.exp(-2.0 * n * ks_stat**2)) if n > 0 else 1.0
    return ks_stat, p_value


class DriftDetector:
    """Monitor data drift across multiple features."""

    def __init__(self, psi_threshold: float = 0.25, ks_threshold: float = 0.05):
        """Initialize drift detector.

        Args:
            psi_threshold: PSI threshold for flagging drift.
            ks_threshold: KS test p-value threshold for flagging drift.
        """
        self.psi_threshold = psi_threshold
        self.ks_threshold = ks_threshold
        self._reference_data: Dict[str, np.ndarray] = {}

    def set_reference(self, features: Dict[str, np.ndarray]) -> None:
        """Set reference distributions for drift comparison.

        Args:
            features: Dictionary mapping feature names to reference arrays.
        """
        self._reference_data = dict(features)
        logger.info("Set reference data for %d features", len(features))

    def check_drift(self, current_features: Dict[str, np.ndarray]) -> List[DriftResult]:
        """Check for drift across all features.

        Args:
            current_features: Dictionary mapping feature names to current arrays.

        Returns:
            List of DriftResult objects for each feature checked.
        """
        results: List[DriftResult] = []
        for name, current in current_features.items():
            if name not in self._reference_data:
                logger.warning("No reference data for feature %s, skipping", name)
                continue
            reference = self._reference_data[name]
            psi = population_stability_index(reference, current)
            ks_stat, ks_pvalue = ks_test(reference, current)
            is_drifted = psi >= self.psi_threshold or ks_pvalue < self.ks_threshold
            result = DriftResult(
                feature_name=name,
                method="psi+ks",
                statistic=psi,
                threshold=self.psi_threshold,
                is_drifted=is_drifted,
                details={
                    "psi": psi,
                    "ks_statistic": ks_stat,
                    "ks_p_value": ks_pvalue,
                },
            )
            results.append(result)
            if is_drifted:
                logger.warning("Drift detected for feature %s (PSI=%.4f, KS p=%.4f)", name, psi, ks_pvalue)
        return results

    def check_feature(self, name: str, current: np.ndarray) -> Optional[DriftResult]:
        """Check drift for a single feature.

        Args:
            name: Feature name.
            current: Current feature values.

        Returns:
            DriftResult or None if no reference exists.
        """
        results = self.check_drift({name: current})
        return results[0] if results else None
