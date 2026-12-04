"""Train-only categorical vocabularies and robust numeric normalization."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import isfinite, log1p

from agentguard.features.builder import FEATURE_NAMES, FeatureRow
from agentguard.features.categories import CATEGORY_NAMES, UNKNOWN_CATEGORY
from agentguard.features.embeddings import EMBEDDING_DIMENSION, TextEmbedding

_LOG1P_FEATURES = frozenset(
    {
        "prefix_event_count",
        "tool_call_count",
        "tool_result_count",
        "known_tool_result_count",
        "error_count",
        "timeout_count",
        "consecutive_error_count",
        "recent_unique_tool_count",
        "current_action_text_chars",
        "current_observation_text_chars",
    }
)


@dataclass(frozen=True, slots=True)
class FeatureSchema:
    numeric_features: tuple[str, ...]
    numeric_transforms: tuple[str, ...]
    numeric_medians: tuple[float, ...]
    numeric_scales: tuple[float, ...]
    numeric_observed_counts: tuple[int, ...]
    categorical_features: tuple[str, ...]
    categorical_vocabularies: tuple[tuple[str, ...], ...]
    embedding_features: tuple[str, ...] = (
        "task_embedding",
        "action_embedding",
        "observation_embedding",
    )
    embedding_dimension: int = EMBEDDING_DIMENSION
    version: str = "1.0"

    def __post_init__(self) -> None:
        numeric_lengths = {
            len(self.numeric_features),
            len(self.numeric_transforms),
            len(self.numeric_medians),
            len(self.numeric_scales),
            len(self.numeric_observed_counts),
        }
        if numeric_lengths != {len(FEATURE_NAMES)}:
            raise ValueError("numeric schema fields do not match FEATURE_NAMES")
        if len(self.categorical_features) != len(self.categorical_vocabularies):
            raise ValueError("categorical schema fields and vocabularies differ")
        if any(
            not vocabulary or vocabulary[0] != UNKNOWN_CATEGORY
            for vocabulary in self.categorical_vocabularies
        ):
            raise ValueError(
                "each categorical vocabulary must reserve index 0 for <UNK>"
            )
        if any(scale <= 0 or not isfinite(scale) for scale in self.numeric_scales):
            raise ValueError("numeric scales must be finite and positive")
        if any(not isfinite(value) for value in self.numeric_medians):
            raise ValueError("numeric medians must be finite")
        if any(count < 0 for count in self.numeric_observed_counts):
            raise ValueError("observed counts cannot be negative")

    def to_dict(self) -> dict[str, object]:
        return {
            "version": self.version,
            "numeric": {
                "features": list(self.numeric_features),
                "transforms": list(self.numeric_transforms),
                "scaling": "median_iqr",
                "medians": list(self.numeric_medians),
                "scales": list(self.numeric_scales),
                "training_observed_counts": list(self.numeric_observed_counts),
                "missing_value": {"value": 0.0, "observed_mask": False},
            },
            "categorical": {
                "features": list(self.categorical_features),
                "vocabularies": {
                    name: list(vocabulary)
                    for name, vocabulary in zip(
                        self.categorical_features,
                        self.categorical_vocabularies,
                        strict=True,
                    )
                },
                "unknown_category": UNKNOWN_CATEGORY,
                "unknown_index": 0,
            },
            "embeddings": {
                "features": list(self.embedding_features),
                "dimension": self.embedding_dimension,
                "missing_value": None,
            },
        }


@dataclass(frozen=True, slots=True)
class ProcessedFeatureRow:
    run_id: str
    prefix_index: int
    event_id: str
    numeric_values: tuple[float, ...]
    numeric_observed: tuple[bool, ...]
    categorical_ids: tuple[int, ...]
    categorical_observed: tuple[bool, ...]
    task_embedding: TextEmbedding | None
    action_embedding: TextEmbedding | None
    observation_embedding: TextEmbedding | None


class FeaturePreprocessor:
    """Fit robust scalers and categorical vocabularies from training rows only."""

    def __init__(self) -> None:
        self._schema: FeatureSchema | None = None
        self._category_ids: dict[str, dict[str, int]] = {}

    @classmethod
    def from_schema_dict(cls, payload: Mapping[str, object]) -> FeaturePreprocessor:
        """Create a transform-only preprocessor from a verified feature schema."""
        numeric = _mapping(payload.get("numeric"), "numeric")
        categorical = _mapping(payload.get("categorical"), "categorical")
        embeddings = _mapping(payload.get("embeddings"), "embeddings")
        numeric_features = _strings(numeric.get("features"), "numeric.features")
        transforms = _strings(numeric.get("transforms"), "numeric.transforms")
        medians = _numbers(numeric.get("medians"), "numeric.medians")
        scales = _numbers(numeric.get("scales"), "numeric.scales")
        observed_counts = _integers(
            numeric.get("training_observed_counts"),
            "numeric.training_observed_counts",
        )
        categorical_features = _strings(
            categorical.get("features"), "categorical.features"
        )
        raw_vocabularies = _mapping(
            categorical.get("vocabularies"), "categorical.vocabularies"
        )
        vocabularies = tuple(
            _strings(raw_vocabularies.get(name), f"categorical.vocabularies.{name}")
            for name in categorical_features
        )
        embedding_features = _strings(embeddings.get("features"), "embeddings.features")
        dimension = embeddings.get("dimension")
        version = payload.get("version")
        if (
            not isinstance(dimension, int)
            or isinstance(dimension, bool)
            or not isinstance(version, str)
        ):
            raise TypeError("feature schema version or embedding dimension is invalid")
        if version != "1.0":
            raise ValueError(f"unsupported feature schema version: {version}")
        expected_embeddings = (
            "task_embedding",
            "action_embedding",
            "observation_embedding",
        )
        expected_transforms = tuple(
            "log1p" if name in _LOG1P_FEATURES else "identity" for name in FEATURE_NAMES
        )
        if (
            numeric_features != FEATURE_NAMES
            or transforms != expected_transforms
            or categorical_features != CATEGORY_NAMES
            or embedding_features != expected_embeddings
            or dimension != EMBEDDING_DIMENSION
        ):
            raise ValueError("feature schema names are incompatible with this version")

        preprocessor = cls()
        preprocessor._schema = FeatureSchema(
            numeric_features=numeric_features,
            numeric_transforms=transforms,
            numeric_medians=medians,
            numeric_scales=scales,
            numeric_observed_counts=observed_counts,
            categorical_features=categorical_features,
            categorical_vocabularies=vocabularies,
            embedding_features=embedding_features,
            embedding_dimension=dimension,
            version=version,
        )
        preprocessor._category_ids = {
            name: {category: index for index, category in enumerate(vocabulary)}
            for name, vocabulary in zip(categorical_features, vocabularies, strict=True)
        }
        return preprocessor

    @property
    def schema(self) -> FeatureSchema:
        if self._schema is None:
            raise RuntimeError("feature preprocessor has not been fit")
        return self._schema

    def fit(self, training_rows: Iterable[FeatureRow]) -> FeaturePreprocessor:
        rows = tuple(training_rows)
        if not rows:
            raise ValueError("training_rows must not be empty")

        values_by_feature: list[list[float]] = [[] for _ in FEATURE_NAMES]
        category_values = {name: set[str]() for name in CATEGORY_NAMES}
        for row in rows:
            for index, value in enumerate(row.values):
                if row.observed[index]:
                    values_by_feature[index].append(
                        _transform_value(FEATURE_NAMES[index], value)
                    )
            category_values["event_kind"].add(row.event_kind)
            if row.tool_family is not None:
                category_values["tool_family"].add(row.tool_family)

        medians: list[float] = []
        scales: list[float] = []
        observed_counts: list[int] = []
        for feature_values in values_by_feature:
            observed_counts.append(len(feature_values))
            if feature_values:
                median = _quantile(feature_values, 0.5)
                scale = _quantile(feature_values, 0.75) - _quantile(
                    feature_values, 0.25
                )
                medians.append(median)
                scales.append(scale if scale > 1e-12 else 1.0)
            else:
                medians.append(0.0)
                scales.append(1.0)

        vocabularies = tuple(
            (UNKNOWN_CATEGORY, *sorted(category_values[name] - {UNKNOWN_CATEGORY}))
            for name in CATEGORY_NAMES
        )
        self._schema = FeatureSchema(
            numeric_features=FEATURE_NAMES,
            numeric_transforms=tuple(
                "log1p" if name in _LOG1P_FEATURES else "identity"
                for name in FEATURE_NAMES
            ),
            numeric_medians=tuple(medians),
            numeric_scales=tuple(scales),
            numeric_observed_counts=tuple(observed_counts),
            categorical_features=CATEGORY_NAMES,
            categorical_vocabularies=vocabularies,
        )
        self._category_ids = {
            name: {category: index for index, category in enumerate(vocabulary)}
            for name, vocabulary in zip(CATEGORY_NAMES, vocabularies, strict=True)
        }
        return self

    def transform(self, row: FeatureRow) -> ProcessedFeatureRow:
        schema = self.schema
        numeric_values = tuple(
            (
                (_transform_value(name, value) - schema.numeric_medians[index])
                / schema.numeric_scales[index]
                if row.observed[index]
                else 0.0
            )
            for index, (name, value) in enumerate(
                zip(schema.numeric_features, row.values, strict=True)
            )
        )
        categorical = tuple(getattr(row, name) for name in schema.categorical_features)
        categorical_ids = tuple(
            self._category_ids[name].get(value, 0) if value is not None else 0
            for name, value in zip(
                schema.categorical_features, categorical, strict=True
            )
        )
        categorical_observed = tuple(value is not None for value in categorical)
        return ProcessedFeatureRow(
            run_id=row.run_id,
            prefix_index=row.prefix_index,
            event_id=row.event_id,
            numeric_values=numeric_values,
            numeric_observed=row.observed,
            categorical_ids=categorical_ids,
            categorical_observed=categorical_observed,
            task_embedding=row.task_embedding,
            action_embedding=row.action_embedding,
            observation_embedding=row.observation_embedding,
        )

    def vectorize(self, row: ProcessedFeatureRow) -> tuple[float, ...]:
        """Return the dense model input in the training artifact's column order."""
        schema = self.schema
        if (
            len(row.numeric_values) != len(schema.numeric_features)
            or len(row.numeric_observed) != len(schema.numeric_features)
            or len(row.categorical_ids) != len(schema.categorical_features)
            or len(row.categorical_observed) != len(schema.categorical_features)
        ):
            raise ValueError("processed feature row does not match the model schema")
        values = [
            *row.numeric_values,
            *(float(value) for value in row.numeric_observed),
        ]
        for index, vocabulary in enumerate(schema.categorical_vocabularies):
            category_id = row.categorical_ids[index]
            if not 0 <= category_id < len(vocabulary):
                raise ValueError("processed categorical ID is outside its vocabulary")
            values.extend(
                1.0 if position == category_id else 0.0
                for position in range(len(vocabulary))
            )
            values.append(float(row.categorical_observed[index]))
        for embedding in (
            row.task_embedding,
            row.action_embedding,
            row.observation_embedding,
        ):
            if embedding is None:
                values.extend([0.0] * schema.embedding_dimension)
                values.append(0.0)
            else:
                if len(embedding.vector) != schema.embedding_dimension:
                    raise ValueError("embedding dimension does not match the schema")
                values.extend(embedding.vector)
                values.append(1.0)
        if not all(isfinite(value) for value in values):
            raise ValueError("model input vector contains non-finite values")
        return tuple(values)


def _transform_value(name: str, value: float) -> float:
    if not isfinite(value):
        raise ValueError(f"feature {name} must be finite")
    if name in _LOG1P_FEATURES:
        if value < 0:
            raise ValueError(f"count feature {name} cannot be negative")
        return log1p(value)
    return value


def _quantile(values: list[float], quantile: float) -> float:
    if not values:
        raise ValueError("cannot compute a quantile from no values")
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{name} must be an object with string keys")
    return value


def _strings(value: object, name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{name} must be a string array")
    return tuple(value)


def _numbers(value: object, name: str) -> tuple[float, ...]:
    if not isinstance(value, list) or not all(
        isinstance(item, (int, float)) and not isinstance(item, bool) and isfinite(item)
        for item in value
    ):
        raise ValueError(f"{name} must be a finite numeric array")
    return tuple(float(item) for item in value)


def _integers(value: object, name: str) -> tuple[int, ...]:
    if not isinstance(value, list) or not all(
        isinstance(item, int) and not isinstance(item, bool) for item in value
    ):
        raise ValueError(f"{name} must be an integer array")
    return tuple(value)
