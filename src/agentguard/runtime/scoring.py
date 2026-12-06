"""Hash-verified, JSON-only loading and scoring for the local runtime model."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from struct import Struct
from typing import Any

from agentguard.data.schema import Event
from agentguard.features.builder import FEATURE_NAMES, FeatureRow, PrefixStream
from agentguard.features.embeddings import EmbeddingCache, TextEncoder
from agentguard.features.preprocessing import FeaturePreprocessor
from agentguard.runtime.policy import decide_alert

_FLOAT32 = Struct("<f")


class ScoringUnavailable(RuntimeError):
    """Raised when a configured scoring artifact or score cannot be used."""


@dataclass(frozen=True, slots=True)
class RuntimePrediction:
    calibrated_risk: float
    ood: bool
    status: str
    recommendation: str
    reasons: tuple[dict[str, Any], ...]
    model_version: str
    feature_version: str
    uncertainty: None = None
    ood_causes: tuple[str, ...] = ()


class RuntimeScorer:
    """Score observable prefixes with a hash-verified linear model artifact."""

    def __init__(
        self,
        *,
        model_version: str,
        feature_version: str,
        preprocessor: FeaturePreprocessor,
        coefficients: tuple[float, ...],
        intercept: float,
        temperature: float,
        warning_threshold: float,
        review_threshold: float,
        embedding_columns: tuple[int, ...],
        observed_columns: tuple[int, ...],
        embedding_center: tuple[float, ...],
        embedding_scale: tuple[float, ...],
        distance_threshold: float,
        missing_rate_threshold: float,
        embedding_cache: EmbeddingCache | None = None,
    ) -> None:
        if not coefficients or len(embedding_columns) != len(embedding_center):
            raise ValueError("runtime model dimensions are invalid")
        if len(embedding_columns) != len(embedding_scale):
            raise ValueError("OOD embedding scales do not match model columns")
        if any(value <= 0 or not math.isfinite(value) for value in embedding_scale):
            raise ValueError("OOD embedding scales must be finite and positive")
        if not 0 <= warning_threshold <= review_threshold <= 1:
            raise ValueError("runtime thresholds are invalid")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("runtime calibration temperature is invalid")
        self.model_version = model_version
        self.feature_version = feature_version
        self.preprocessor = preprocessor
        self.coefficients = coefficients
        self.intercept = intercept
        self.temperature = temperature
        self.warning_threshold = warning_threshold
        self.review_threshold = review_threshold
        self.embedding_columns = embedding_columns
        self.observed_columns = observed_columns
        self.embedding_center = embedding_center
        self.embedding_scale = embedding_scale
        self.distance_threshold = distance_threshold
        self.missing_rate_threshold = missing_rate_threshold
        self.embedding_cache = embedding_cache

    @classmethod
    def from_artifacts(
        cls,
        *,
        model_dir: Path,
        features_dir: Path,
        encoder: TextEncoder | None = None,
        cache_entries: int = 4096,
    ) -> RuntimeScorer:
        """Load only local JSON artifacts after verifying their manifest hashes."""
        baseline_manifest_path = model_dir / "baseline-manifest.json"
        baseline_manifest = _read_object(baseline_manifest_path)
        feature_manifest_path = features_dir / "feature-manifest.json"
        feature_manifest = _read_object(feature_manifest_path)
        if _sha256(feature_manifest_path) != baseline_manifest.get(
            "source_feature_manifest_sha256"
        ):
            raise ValueError("runtime source feature manifest hash does not match")
        schema_reference = feature_manifest.get("feature_schema")
        if not isinstance(schema_reference, dict):
            raise TypeError("feature manifest has no schema reference")
        schema_path = _manifest_path(features_dir, schema_reference)
        schema_hash = _sha256(schema_path)
        if schema_hash != schema_reference.get(
            "sha256"
        ) or schema_hash != baseline_manifest.get("source_feature_schema_sha256"):
            raise ValueError("runtime feature schema hash does not match")
        schema = _read_object(schema_path)
        preprocessor = FeaturePreprocessor.from_schema_dict(schema)

        model_reference = baseline_manifest.get("runtime_model")
        if (
            not isinstance(model_reference, dict)
            or model_reference.get("format") != "json"
        ):
            raise ValueError("baseline manifest has no safe JSON runtime model")
        model_path = _manifest_path(model_dir, model_reference)
        if _sha256(model_path) != model_reference.get("sha256"):
            raise ValueError("runtime model artifact hash does not match")
        model = _read_object(model_path)
        if (
            model.get("format_version") != "1"
            or model.get("model") != "logistic_regression"
        ):
            raise ValueError("unsupported runtime model artifact")
        classes = model.get("classes")
        coefficient_rows = model.get("coefficients")
        intercepts = model.get("intercept")
        input_dimension = model.get("input_dimension")
        if (
            classes != [0, 1]
            or not isinstance(coefficient_rows, list)
            or len(coefficient_rows) != 1
            or not isinstance(coefficient_rows[0], list)
            or not isinstance(intercepts, list)
            or len(intercepts) != 1
            or not isinstance(input_dimension, int)
            or isinstance(input_dimension, bool)
        ):
            raise ValueError("runtime logistic model fields are invalid")
        coefficients = _finite_numbers(coefficient_rows[0], "coefficients")
        if len(coefficients) != input_dimension:
            raise ValueError("runtime coefficient count does not match input dimension")
        intercept = _finite_numbers(intercepts, "intercept")[0]

        report_reference = baseline_manifest.get("report")
        if not isinstance(report_reference, dict):
            raise TypeError("baseline manifest has no report reference")
        report_path = _manifest_path(model_dir, report_reference)
        if _sha256(report_path) != report_reference.get("sha256"):
            raise ValueError("baseline report hash does not match")
        report = _read_object(report_path)
        calibration = _nested_object(report, "calibration", "models")
        logistic_calibration = calibration.get("logistic_regression")
        if not isinstance(logistic_calibration, dict):
            raise TypeError("baseline report has no logistic calibration")
        thresholds = _nested_object(logistic_calibration, "thresholds")
        warning_threshold = _finite_number(
            _nested_object(thresholds, "warning").get("probability"),
            "warning threshold",
        )
        review_threshold = _finite_number(
            _nested_object(thresholds, "review").get("probability"),
            "review threshold",
        )
        temperature = _finite_number(
            logistic_calibration.get("temperature"), "temperature"
        )

        calibration_artifacts = baseline_manifest.get("calibration_artifacts")
        if not isinstance(calibration_artifacts, dict):
            raise TypeError("baseline manifest has no calibration artifacts")
        detector_reference = calibration_artifacts.get("ood_detector")
        if not isinstance(detector_reference, dict):
            raise TypeError("baseline manifest has no OOD detector")
        detector_path = _manifest_path(model_dir, detector_reference)
        if _sha256(detector_path) != detector_reference.get("sha256"):
            raise ValueError("OOD detector hash does not match")
        detector = _read_object(detector_path)
        embedding_columns = _integers(
            detector.get("embedding_columns"), "embedding columns"
        )
        observed_columns = _integers(
            detector.get("observed_columns"), "observed columns"
        )
        embedding_center = _finite_numbers(
            detector.get("embedding_center"), "embedding center"
        )
        embedding_scale = _finite_numbers(
            detector.get("embedding_scale"), "embedding scale"
        )
        version_material = (
            model_reference["sha256"]
            + schema_hash
            + report_reference["sha256"]
            + detector_reference["sha256"]
        )
        model_version = (
            "logistic_regression@"
            + hashlib.sha256(version_material.encode("ascii")).hexdigest()[:16]
        )
        cache = (
            EmbeddingCache(encoder, max_entries=cache_entries)
            if encoder is not None
            else None
        )
        scorer = cls(
            model_version=model_version,
            feature_version=preprocessor.schema.version,
            preprocessor=preprocessor,
            coefficients=coefficients,
            intercept=intercept,
            temperature=temperature,
            warning_threshold=warning_threshold,
            review_threshold=review_threshold,
            embedding_columns=embedding_columns,
            observed_columns=observed_columns,
            embedding_center=embedding_center,
            embedding_scale=embedding_scale,
            distance_threshold=_finite_number(
                detector.get("embedding_distance_threshold"),
                "embedding distance threshold",
            ),
            missing_rate_threshold=_finite_number(
                detector.get("missing_feature_rate_threshold"),
                "missing feature rate threshold",
            ),
            embedding_cache=cache,
        )
        schema_check_row = FeatureRow(
            run_id="schema-check",
            prefix_index=1,
            event_id="schema-check",
            event_kind="environment",
            tool_family=None,
            values=(0.0,) * len(FEATURE_NAMES),
            observed=(False,) * len(FEATURE_NAMES),
            task_embedding=None,
            action_embedding=None,
            observation_embedding=None,
        )
        schema_vector = scorer.preprocessor.vectorize(
            scorer.preprocessor.transform(schema_check_row)
        )
        if len(schema_vector) != input_dimension:
            raise ValueError(
                "runtime model input dimension does not match feature schema"
            )
        if any(
            index < 0 or index >= input_dimension
            for index in (*embedding_columns, *observed_columns)
        ):
            raise ValueError("OOD detector column index is outside model input")
        if len(observed_columns) == 0:
            raise ValueError("OOD detector has no observed-feature columns")
        return scorer

    def score(
        self,
        *,
        run_id: str,
        task_text: str,
        events: Sequence[Event],
    ) -> RuntimePrediction:
        """Rebuild the causal prefix from persisted observable events."""
        stream = PrefixStream(
            run_id=run_id,
            task_text=task_text,
            embedding_cache=self.embedding_cache,
        )
        latest: FeatureRow | None = None
        for event in events:
            latest = stream.push(event)
        if latest is None:
            raise ScoringUnavailable("at least one event is required for scoring")
        processed = self.preprocessor.transform(latest)
        vector = self.preprocessor.vectorize(processed)
        if len(vector) != len(self.coefficients):
            raise ScoringUnavailable("feature vector does not match runtime model")
        raw_probability = _sigmoid(
            math.fsum(
                coefficient * value
                for coefficient, value in zip(self.coefficients, vector, strict=True)
            )
            + self.intercept
        )
        probability = _sigmoid(_logit(raw_probability) / self.temperature)
        distance = math.sqrt(
            math.fsum(
                ((vector[column] - center) / scale) ** 2
                for column, center, scale in zip(
                    self.embedding_columns,
                    self.embedding_center,
                    self.embedding_scale,
                    strict=True,
                )
            )
            / len(self.embedding_columns)
        )
        missing_rate = _missing_feature_rate(vector, self.observed_columns)
        ood_causes = tuple(
            name
            for name, value, cutoff in (
                ("embedding_distance", distance, self.distance_threshold),
                ("missing_feature_rate", missing_rate, self.missing_rate_threshold),
            )
            if value > cutoff
        )
        is_ood = bool(ood_causes)
        decision = decide_alert(
            probability,
            warning_threshold=self.warning_threshold,
            review_threshold=self.review_threshold,
            ood=is_ood,
        )
        reasons = [
            {"code": code, "event_ids": [latest.event_id]} for code in _evidence(latest)
        ]
        if is_ood:
            reasons.append({"code": "OOD", "event_ids": [latest.event_id]})
            reasons.extend(
                {"code": f"OOD_{cause.upper()}", "event_ids": [latest.event_id]}
                for cause in ood_causes
            )
        recommendations = {
            "no_alert": "CONTINUE",
            "warn": "WARN",
            "request_review": "REQUEST_REVIEW",
            "unknown": "REQUEST_REVIEW"
            if decision["human_review_recommended"]
            else "ABSTAIN",
        }
        return RuntimePrediction(
            calibrated_risk=probability,
            ood=is_ood,
            status="abstain" if is_ood else "ok",
            recommendation=recommendations[decision["decision"]],
            reasons=tuple(reasons),
            model_version=self.model_version,
            feature_version=self.feature_version,
            ood_causes=ood_causes,
        )


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path.name} must contain a JSON object")
    return value


def _manifest_path(directory: Path, reference: Mapping[str, Any]) -> Path:
    filename = reference.get("path")
    if not isinstance(filename, str):
        raise TypeError("manifest artifact path must be a string")
    path = (directory / filename).resolve()
    try:
        path.relative_to(directory.resolve())
    except ValueError as error:
        raise ValueError("manifest artifact path escapes its directory") from error
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _nested_object(value: Mapping[str, Any], *keys: str) -> dict[str, Any]:
    current: Mapping[str, Any] = value
    for key in keys:
        child = current.get(key)
        if not isinstance(child, dict):
            raise TypeError(f"artifact field {key} must be an object")
        current = child
    return dict(current)


def _missing_feature_rate(
    vector: Sequence[float], observed_columns: Sequence[int]
) -> float:
    # The offline detector fits and compares mask rates using NumPy float32.
    # Round both operations the same way to preserve equality with saved cutoffs.
    observed_mean = math.fsum(vector[column] for column in observed_columns) / len(
        observed_columns
    )
    observed_mean_float32 = _FLOAT32.unpack(_FLOAT32.pack(observed_mean))[0]
    return _FLOAT32.unpack(_FLOAT32.pack(1.0 - observed_mean_float32))[0]


def _finite_numbers(value: object, name: str) -> tuple[float, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a non-empty numeric array")
    numbers = tuple(_finite_number(item, name) for item in value)
    return numbers


def _finite_number(value: object, name: str) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _integers(value: object, name: str) -> tuple[int, ...]:
    if (
        not isinstance(value, list)
        or not value
        or not all(
            isinstance(item, int) and not isinstance(item, bool) for item in value
        )
    ):
        raise ValueError(f"{name} must be a non-empty integer array")
    return tuple(value)


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


def _logit(probability: float) -> float:
    clipped = min(max(probability, 1e-12), 1 - 1e-12)
    return math.log(clipped / (1.0 - clipped))


def _evidence(row: FeatureRow) -> tuple[str, ...]:
    reasons: list[str] = []
    feature_values = dict(zip(FEATURE_NAMES, row.values, strict=True))
    feature_masks = dict(zip(FEATURE_NAMES, row.observed, strict=True))
    if (
        feature_masks["consecutive_error_count"]
        and feature_values["consecutive_error_count"] >= 2.0
    ):
        reasons.append("REPEATED_TOOL_ERROR")
    if (
        feature_masks["recent_action_repeat_rate"]
        and feature_values["recent_action_repeat_rate"] >= 0.5
    ):
        reasons.append("ACTION_LOOP")
    if (
        feature_masks["task_observation_cosine"]
        and feature_values["task_observation_cosine"] <= 0.0
    ):
        reasons.append("LOW_TASK_ALIGNMENT")
    if any(
        embedding is None
        for embedding in (
            row.task_embedding,
            row.action_embedding,
            row.observation_embedding,
        )
    ):
        reasons.append("MISSING_CONTEXT")
    return tuple(reasons)
