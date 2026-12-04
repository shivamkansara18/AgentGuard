"""Fail-closed runtime alert decisions."""

from __future__ import annotations

import math
from typing import Any


def decide_alert(
    probability: float | None,
    *,
    warning_threshold: float,
    review_threshold: float,
    ood: bool = False,
    model_available: bool = True,
    schema_valid: bool = True,
    sufficient_context: bool = True,
) -> dict[str, Any]:
    """Return an explicit alert or unknown state; never substitute a heuristic."""
    if not (0 <= warning_threshold <= review_threshold <= 1):
        raise ValueError("thresholds must satisfy 0 <= warning <= review <= 1")
    if not model_available:
        return {
            "decision": "unknown",
            "predicted_failure": None,
            "reason": "MODEL_UNAVAILABLE",
            "human_review_recommended": False,
        }
    if not schema_valid:
        return {
            "decision": "unknown",
            "predicted_failure": None,
            "reason": "SCHEMA_MISMATCH",
            "human_review_recommended": False,
        }
    if not sufficient_context:
        return {
            "decision": "unknown",
            "predicted_failure": None,
            "reason": "INSUFFICIENT_CONTEXT",
            "human_review_recommended": False,
        }
    if probability is None:
        return {
            "decision": "unknown",
            "predicted_failure": None,
            "reason": "MISSING_SCORE",
            "human_review_recommended": False,
        }
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("probability must be finite and within [0, 1]")
    if ood:
        return {
            "decision": "unknown",
            "predicted_failure": None,
            "reason": "OOD",
            "human_review_recommended": probability >= review_threshold,
        }
    if probability >= review_threshold:
        return {
            "decision": "request_review",
            "predicted_failure": 1,
            "reason": None,
            "human_review_recommended": True,
        }
    if probability >= warning_threshold:
        return {
            "decision": "warn",
            "predicted_failure": 1,
            "reason": None,
            "human_review_recommended": False,
        }
    return {
        "decision": "no_alert",
        "predicted_failure": 0,
        "reason": None,
        "human_review_recommended": False,
    }
