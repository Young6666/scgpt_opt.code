from __future__ import annotations

from statistics import mean, median
from typing import Iterable

import numpy as np


def compute_prefix_score_curves(score_matrix: list[list[float]] | np.ndarray) -> tuple[list[list[float]], list[float]]:
    matrix = np.asarray(score_matrix, dtype=float)
    if matrix.size == 0:
        return [], []

    prefix_totals = matrix.cumsum(axis=1)
    denominators = np.arange(1, matrix.shape[1] + 1, dtype=float)
    sentence_curves = prefix_totals / denominators
    document_curve = sentence_curves.mean(axis=0)
    return sentence_curves.tolist(), document_curve.astype(float).tolist()


def check_recent_score_convergence(
    scores: list[float] | np.ndarray,
    window_size: int,
    delta: float,
) -> dict[str, bool | float | int]:
    if window_size < 1:
        raise ValueError("window_size must be at least 1.")
    if delta < 0:
        raise ValueError("delta must be non-negative.")

    curve = np.asarray(scores, dtype=float)
    if curve.size < window_size:
        return {
            "converged": False,
            "sample_count": int(curve.size),
            "window_size": int(window_size),
            "delta": float(delta),
            "window_min": float("nan"),
            "window_max": float("nan"),
            "window_range": float("nan"),
        }

    window = curve[-window_size:]
    if not np.all(np.isfinite(window)):
        return {
            "converged": False,
            "sample_count": int(curve.size),
            "window_size": int(window_size),
            "delta": float(delta),
            "window_min": float("nan"),
            "window_max": float("nan"),
            "window_range": float("nan"),
        }

    window_min = float(window.min())
    window_max = float(window.max())
    window_range = float(window_max - window_min)
    return {
        "converged": window_range <= delta,
        "sample_count": int(curve.size),
        "window_size": int(window_size),
        "delta": float(delta),
        "window_min": window_min,
        "window_max": window_max,
        "window_range": window_range,
    }


def find_stability_band_saturation_point(
    scores: list[float] | np.ndarray,
    tail_size: int = 3,
    abs_tol: float = 0.02,
    rel_tol: float = 0.10,
) -> dict[str, float | int]:
    curve = np.asarray(scores, dtype=float)
    if curve.size == 0:
        return {
            "sample_count": 0,
            "plateau_score": float("nan"),
            "tolerance": float("nan"),
            "score_at_saturation": float("nan"),
            "curve_range": float("nan"),
        }

    tail = curve[-min(tail_size, curve.size):]
    plateau_score = float(np.mean(tail))
    curve_range = float(curve.max() - curve.min()) if curve.size else 0.0
    tolerance = float(max(abs_tol, rel_tol * curve_range))

    for idx in range(curve.size):
        if np.all(np.abs(curve[idx:] - plateau_score) <= tolerance):
            return {
                "sample_count": idx + 1,
                "plateau_score": plateau_score,
                "tolerance": tolerance,
                "score_at_saturation": float(curve[idx]),
                "curve_range": curve_range,
            }

    return {
        "sample_count": int(curve.size),
        "plateau_score": plateau_score,
        "tolerance": tolerance,
        "score_at_saturation": float(curve[-1]),
        "curve_range": curve_range,
    }


def find_kneedle_saturation_point(scores: list[float] | np.ndarray) -> dict[str, float | int]:
    curve = np.asarray(scores, dtype=float)
    if curve.size == 0:
        return {"sample_count": 0, "distance": float("nan")}
    if curve.size == 1 or np.allclose(curve, curve[0]):
        return {"sample_count": 1, "distance": 0.0}

    envelope = np.maximum.accumulate(curve)
    spread = float(envelope.max() - envelope.min())
    if spread == 0.0:
        return {"sample_count": 1, "distance": 0.0}

    normalized_curve = (envelope - envelope.min()) / spread
    normalized_counts = np.linspace(0.0, 1.0, curve.size)
    distances = normalized_curve - normalized_counts
    best_index = int(np.argmax(distances))
    return {
        "sample_count": best_index + 1,
        "distance": float(distances[best_index]),
    }


def describe_sample_counts(values: Iterable[int]) -> dict[str, float | int]:
    values = list(values)
    if not values:
        return {
            "count": 0,
            "min": 0,
            "max": 0,
            "mean": float("nan"),
            "median": float("nan"),
        }
    return {
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "mean": float(mean(values)),
        "median": float(median(values)),
    }
