"""Hyperparameter search: grid search and random search."""

import itertools
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


SearchResult = Dict[str, Any]


def grid_search(
    train_fn: Callable[[Dict[str, Any]], float],
    param_grid: Dict[str, List[Any]],
    minimize: bool = True,
) -> Tuple[Dict[str, Any], float, List[SearchResult]]:
    """Exhaustive grid search over parameter space.

    Args:
        train_fn: Function that takes a parameter dict and returns a score.
        param_grid: Dictionary mapping parameter names to lists of values.
        minimize: If True, lower score is better.

    Returns:
        Tuple of (best_params, best_score, all_results).
    """
    keys = list(param_grid.keys())
    values = list(param_grid.values())
    combinations = list(itertools.product(*values))
    logger.info("Grid search: %d combinations", len(combinations))
    all_results: List[SearchResult] = []
    best_params: Dict[str, Any] = {}
    best_score: Optional[float] = None
    for combo in combinations:
        params = dict(zip(keys, combo))
        score = train_fn(params)
        all_results.append({"params": params, "score": score})
        if best_score is None:
            best_score = score
            best_params = params
        elif minimize and score < best_score:
            best_score = score
            best_params = params
        elif not minimize and score > best_score:
            best_score = score
            best_params = params
    logger.info("Grid search complete. Best score: %f", best_score if best_score is not None else float("nan"))
    return best_params, best_score if best_score is not None else float("nan"), all_results


def random_search(
    train_fn: Callable[[Dict[str, Any]], float],
    param_distributions: Dict[str, Any],
    n_iter: int = 20,
    minimize: bool = True,
    seed: Optional[int] = None,
) -> Tuple[Dict[str, Any], float, List[SearchResult]]:
    """Random search over parameter space.

    Args:
        train_fn: Function that takes a parameter dict and returns a score.
        param_distributions: Dictionary mapping parameter names to either:
            - A list of discrete values to sample from.
            - A tuple (low, high) for uniform float sampling.
        n_iter: Number of random parameter combinations to try.
        minimize: If True, lower score is better.
        seed: Random seed for reproducibility.

    Returns:
        Tuple of (best_params, best_score, all_results).
    """
    rng = np.random.default_rng(seed)
    logger.info("Random search: %d iterations", n_iter)
    all_results: List[SearchResult] = []
    best_params: Dict[str, Any] = {}
    best_score: Optional[float] = None
    for i in range(n_iter):
        params: Dict[str, Any] = {}
        for key, dist in param_distributions.items():
            if isinstance(dist, list):
                idx = rng.integers(0, len(dist))
                params[key] = dist[idx]
            elif isinstance(dist, tuple) and len(dist) == 2:
                params[key] = float(rng.uniform(dist[0], dist[1]))
            else:
                params[key] = dist
        score = train_fn(params)
        all_results.append({"params": params, "score": score})
        if best_score is None:
            best_score = score
            best_params = params
        elif minimize and score < best_score:
            best_score = score
            best_params = params
        elif not minimize and score > best_score:
            best_score = score
            best_params = params
        logger.debug("Iteration %d: score=%f", i + 1, score)
    logger.info("Random search complete. Best score: %f", best_score if best_score is not None else float("nan"))
    return best_params, best_score if best_score is not None else float("nan"), all_results
