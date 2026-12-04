"""Load and validate persisted feature artifacts for baseline experiments."""

from __future__ import annotations

import gzip
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from agentguard.data.normalize import read_jsonl, sha256_file
from agentguard.data.pipeline import verify_split_files
from agentguard.data.schema import Outcome

ALL_SPLITS = ("train", "validation", "calibration", "test")


@dataclass(frozen=True, slots=True)
class FeatureDataset:
    """Model inputs plus the metadata needed for run-weighted evaluation."""

    features: NDArray[np.float32]
    labels: NDArray[np.int8]
    label_observed: NDArray[np.bool_]
    run_ids: tuple[str, ...]
    group_ids: tuple[str, ...]
    event_ids: tuple[str, ...]
    prefix_indices: NDArray[np.int64]
    trace_lengths: NDArray[np.int64]
    feature_names: tuple[str, ...]

    @property
    def nonterminal_mask(self) -> NDArray[np.bool_]:
        return self.label_observed & (self.prefix_indices < self.trace_lengths)


@dataclass(frozen=True, slots=True)
class FeatureArtifacts:
    """Verified split data and metadata shared by one training run."""

    splits: dict[str, FeatureDataset]
    feature_manifest: dict[str, Any]
    split_manifest: dict[str, Any]
    schema: dict[str, Any]
    feature_manifest_sha256: str
    schema_sha256: str


def load_feature_artifacts(
    *,
    splits_dir: Path,
    features_dir: Path,
) -> FeatureArtifacts:
    """Verify source and generated hashes, lineage, labels, and input shapes."""
    split_manifest_path = splits_dir / "split-manifest.json"
    feature_manifest_path = features_dir / "feature-manifest.json"
    split_manifest = _read_object(split_manifest_path)
    feature_manifest = _read_object(feature_manifest_path)
    if feature_manifest.get("format_version") != "1":
        raise ValueError("unsupported feature artifact format")
    if feature_manifest.get("preprocessor_fit_split") != "train":
        raise ValueError("feature preprocessing must be fit on train only")

    split_manifest_hash = sha256_file(split_manifest_path)
    if feature_manifest.get("source_split_manifest_sha256") != split_manifest_hash:
        raise ValueError("source split manifest hash does not match feature manifest")
    group_by = split_manifest.get("group_by")
    if group_by not in {"repository", "task"}:
        raise ValueError("split manifest has an unsupported group_by value")
    if feature_manifest.get("group_by") != group_by:
        raise ValueError("feature and source split grouping strategies differ")
    split_details = split_manifest.get("splits")
    feature_split_details = feature_manifest.get("splits")
    if (
        not isinstance(split_details, dict)
        or set(split_details) != set(ALL_SPLITS)
        or not isinstance(feature_split_details, dict)
        or set(feature_split_details) != set(ALL_SPLITS)
    ):
        raise ValueError("both manifests must contain all four data splits")

    split_paths = {name: splits_dir / f"{name}.jsonl" for name in ALL_SPLITS}
    for split_name, source_path in split_paths.items():
        source_details = split_details[split_name]
        artifact_details = feature_split_details[split_name]
        if not isinstance(source_details, dict) or not isinstance(
            artifact_details, dict
        ):
            raise TypeError(f"{split_name} manifest entries must be objects")
        if sha256_file(source_path) != source_details.get("sha256"):
            raise ValueError(f"{split_name} source split hash does not match")
        artifact_path = _manifest_child(features_dir, artifact_details.get("path"))
        if sha256_file(artifact_path) != artifact_details.get("sha256"):
            raise ValueError(f"{split_name} feature artifact hash does not match")
    verify_split_files(list(split_paths.values()), group_by=group_by)

    schema_details = feature_manifest.get("feature_schema")
    if not isinstance(schema_details, dict):
        raise TypeError("feature schema manifest entry must be an object")
    schema_path = _manifest_child(features_dir, schema_details.get("path"))
    schema_hash = sha256_file(schema_path)
    if schema_hash != schema_details.get("sha256"):
        raise ValueError("feature schema hash does not match feature manifest")
    schema = _read_object(schema_path)
    feature_names = _feature_names(schema)

    loaded_splits = {
        split_name: _load_split(
            split_name=split_name,
            source_path=split_paths[split_name],
            feature_path=_manifest_child(
                features_dir, feature_split_details[split_name]["path"]
            ),
            source_details=split_details[split_name],
            feature_details=feature_split_details[split_name],
            group_by=group_by,
            schema=schema,
            feature_names=feature_names,
        )
        for split_name in ("train", "validation", "calibration", "test")
    }
    return FeatureArtifacts(
        splits=loaded_splits,
        feature_manifest=feature_manifest,
        split_manifest=split_manifest,
        schema=schema,
        feature_manifest_sha256=sha256_file(feature_manifest_path),
        schema_sha256=schema_hash,
    )


def equal_run_weights(
    dataset: FeatureDataset, mask: NDArray[np.bool_]
) -> NDArray[np.float64]:
    """Weight each included run equally, regardless of its number of prefixes."""
    counts: dict[str, int] = {}
    for run_id, included in zip(dataset.run_ids, mask, strict=True):
        if included:
            counts[run_id] = counts.get(run_id, 0) + 1
    if not counts:
        raise ValueError("no labeled prefixes are available for this evaluation")
    weights = np.zeros(len(dataset.run_ids), dtype=np.float64)
    for index, (run_id, included) in enumerate(zip(dataset.run_ids, mask, strict=True)):
        if included:
            weights[index] = 1.0 / counts[run_id]
    return weights[mask]


def _load_split(
    *,
    split_name: str,
    source_path: Path,
    feature_path: Path,
    source_details: dict[str, Any],
    feature_details: dict[str, Any],
    group_by: str,
    schema: dict[str, Any],
    feature_names: tuple[str, ...],
) -> FeatureDataset:
    traces = list(read_jsonl(source_path))
    if len(traces) != source_details.get("count"):
        raise ValueError(f"{split_name} trace count does not match source manifest")
    expected_prefix_count = sum(len(trace.events) for trace in traces)
    if expected_prefix_count != feature_details.get("prefix_count"):
        raise ValueError(f"{split_name} prefix count does not match feature manifest")
    if len(traces) != feature_details.get("trace_count"):
        raise ValueError(f"{split_name} trace count does not match feature manifest")

    row_count = expected_prefix_count
    matrix = np.empty((row_count, len(feature_names)), dtype=np.float32)
    labels = np.zeros(row_count, dtype=np.int8)
    label_observed = np.zeros(row_count, dtype=np.bool_)
    prefix_indices = np.empty(row_count, dtype=np.int64)
    trace_lengths = np.empty(row_count, dtype=np.int64)
    run_ids: list[str] = []
    group_ids: list[str] = []
    event_ids: list[str] = []
    target_counts: dict[str, int] = {}
    row_index = 0

    with gzip.open(feature_path, "rt", encoding="utf-8") as feature_file:
        for trace in traces:
            target = {
                Outcome.SUCCESS: 0,
                Outcome.FAILURE: 1,
            }.get(trace.outcome)
            group_id = (
                (trace.repository_id or trace.task_id)
                if group_by == "repository"
                else trace.task_id
            )
            for prefix_index, event in enumerate(trace.events, start=1):
                line = feature_file.readline()
                if not line:
                    raise ValueError(
                        f"{split_name} feature file ended before its traces"
                    )
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise TypeError(f"{split_name} feature row must be an object")
                provenance = record.get("provenance")
                if not isinstance(provenance, dict) or provenance != {
                    "run_id": trace.run_id,
                    "prefix_index": prefix_index,
                    "event_id": event.event_id,
                }:
                    raise ValueError(f"{split_name} feature provenance mismatch")

                label = record.get("target")
                if not isinstance(label, dict):
                    raise TypeError(f"{split_name} target must be an object")
                observed = label.get("observed")
                if not isinstance(observed, bool) or observed != (target is not None):
                    raise ValueError(f"{split_name} outcome mask mismatch")
                if label.get("failure") != target:
                    raise ValueError(f"{split_name} outcome target mismatch")
                expected_weight = 1.0 / len(trace.events)
                if not math.isclose(
                    label.get("sample_weight", 0.0),
                    expected_weight,
                    rel_tol=0.0,
                    abs_tol=1e-12,
                ):
                    raise ValueError(f"{split_name} prefix weight mismatch")

                matrix[row_index] = _vectorize(record, schema)
                labels[row_index] = target or 0
                label_observed[row_index] = observed
                prefix_indices[row_index] = prefix_index
                trace_lengths[row_index] = len(trace.events)
                run_ids.append(trace.run_id)
                group_ids.append(group_id)
                event_ids.append(event.event_id)
                target_key = "unknown" if target is None else str(target)
                target_counts[target_key] = target_counts.get(target_key, 0) + 1
                row_index += 1
        if feature_file.readline():
            raise ValueError(f"{split_name} feature file has extra rows")

    if row_index != row_count:
        raise RuntimeError(f"{split_name} rows loaded do not match expected count")
    if target_counts != feature_details.get("targets"):
        raise ValueError(f"{split_name} outcome counts do not match feature manifest")
    return FeatureDataset(
        features=matrix,
        labels=labels,
        label_observed=label_observed,
        run_ids=tuple(run_ids),
        group_ids=tuple(group_ids),
        event_ids=tuple(event_ids),
        prefix_indices=prefix_indices,
        trace_lengths=trace_lengths,
        feature_names=feature_names,
    )


def _vectorize(record: dict[str, Any], schema: dict[str, Any]) -> NDArray[np.float32]:
    inputs = record.get("inputs")
    if not isinstance(inputs, dict):
        raise TypeError("feature inputs must be an object")
    numeric_schema = schema.get("numeric")
    categorical_schema = schema.get("categorical")
    embedding_schema = schema.get("embeddings")
    if not all(
        isinstance(section, dict)
        for section in (numeric_schema, categorical_schema, embedding_schema)
    ):
        raise TypeError("feature schema sections must be objects")

    numeric_features = numeric_schema["features"]
    numeric_values = inputs.get("numeric_values")
    numeric_observed = inputs.get("numeric_observed")
    if (
        not isinstance(numeric_values, list)
        or not isinstance(numeric_observed, list)
        or len(numeric_values) != len(numeric_features)
        or len(numeric_observed) != len(numeric_features)
    ):
        raise ValueError("numeric feature values/masks do not match schema")
    values = [float(value) for value in numeric_values]
    masks = [float(value) for value in numeric_observed]
    if not all(math.isfinite(value) for value in values) or any(
        value not in (0.0, 1.0) for value in masks
    ):
        raise ValueError("numeric feature values or masks are invalid")
    vector = values + masks

    categorical_features = categorical_schema["features"]
    vocabularies = categorical_schema["vocabularies"]
    categorical_ids = inputs.get("categorical_ids")
    categorical_observed = inputs.get("categorical_observed")
    if (
        not isinstance(categorical_ids, list)
        or not isinstance(categorical_observed, list)
        or len(categorical_ids) != len(categorical_features)
        or len(categorical_observed) != len(categorical_features)
    ):
        raise ValueError("categorical feature IDs/masks do not match schema")
    for name, category_id, observed in zip(
        categorical_features, categorical_ids, categorical_observed, strict=True
    ):
        vocabulary = vocabularies.get(name)
        if (
            not isinstance(vocabulary, list)
            or not vocabulary
            or vocabulary[0] != "<UNK>"
            or not isinstance(category_id, int)
            or isinstance(category_id, bool)
            or not 0 <= category_id < len(vocabulary)
            or not isinstance(observed, bool)
        ):
            raise ValueError(f"categorical feature {name} has an invalid ID/mask")
        if not observed and category_id != 0:
            raise ValueError(f"missing category {name} must use the unknown index")
        vector.extend(
            1.0 if index == category_id else 0.0 for index in range(len(vocabulary))
        )
        vector.append(float(observed))

    embedding_features = embedding_schema["features"]
    embedding_dimension = embedding_schema["dimension"]
    embeddings = inputs.get("embeddings")
    if not isinstance(embeddings, dict):
        raise TypeError("feature embeddings must be an object")
    for feature_name in embedding_features:
        key = feature_name.removesuffix("_embedding")
        embedding = embeddings.get(key)
        if embedding is None:
            vector.extend([0.0] * embedding_dimension)
            vector.append(0.0)
            continue
        if (
            not isinstance(embedding, list)
            or len(embedding) != embedding_dimension
            or not all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                for value in embedding
            )
        ):
            raise ValueError(f"embedding {feature_name} has an invalid vector")
        vector.extend(float(value) for value in embedding)
        vector.append(1.0)

    result = np.asarray(vector, dtype=np.float32)
    if result.ndim != 1 or not np.isfinite(result).all():
        raise ValueError("model input vector contains invalid values")
    return result


def _feature_names(schema: dict[str, Any]) -> tuple[str, ...]:
    numeric_schema = schema.get("numeric")
    categorical_schema = schema.get("categorical")
    embedding_schema = schema.get("embeddings")
    if not all(
        isinstance(section, dict)
        for section in (numeric_schema, categorical_schema, embedding_schema)
    ):
        raise TypeError("feature schema sections must be objects")
    names = [f"numeric:{name}" for name in numeric_schema["features"]]
    names.extend(f"observed:{name}" for name in numeric_schema["features"])
    vocabularies = categorical_schema["vocabularies"]
    for name in categorical_schema["features"]:
        names.extend(f"category:{name}={category}" for category in vocabularies[name])
        names.append(f"observed:{name}")
    dimension = embedding_schema["dimension"]
    for name in embedding_schema["features"]:
        names.extend(f"embedding:{name}:{index}" for index in range(dimension))
        names.append(f"observed:{name}")
    return tuple(names)


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path.name} must contain a JSON object")
    return value


def _manifest_child(directory: Path, filename: object) -> Path:
    if not isinstance(filename, str) or Path(filename).name != filename:
        raise ValueError(
            "manifest artifact paths must be filenames within their directory"
        )
    return directory / filename
