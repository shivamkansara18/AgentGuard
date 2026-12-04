"""Fit preprocessing on train only and persist checksummed prefix features."""

from __future__ import annotations

import gzip
import json
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from agentguard.data.normalize import read_jsonl, sha256_file
from agentguard.data.pipeline import verify_split_files
from agentguard.data.schema import Trace
from agentguard.features.builder import (
    FeatureRow,
    PrefixLabel,
    build_prefix_features,
    label_prefixes,
)
from agentguard.features.embeddings import (
    MODEL_ID,
    MODEL_REVISION,
    EmbeddingCache,
    MiniLMTextEncoder,
    TextEncoder,
)
from agentguard.features.preprocessing import FeaturePreprocessor, ProcessedFeatureRow

SPLIT_NAMES = ("train", "validation", "calibration", "test")


def materialize_feature_artifacts(
    *,
    splits_dir: Path,
    output_dir: Path,
    encoder: TextEncoder | None = None,
    device: str | None = "cpu",
    cache_entries: int = 4096,
) -> dict[str, Any]:
    """Build per-split feature files with train-only preprocessing statistics."""
    split_manifest_path = splits_dir / "split-manifest.json"
    if not split_manifest_path.is_file():
        raise FileNotFoundError(split_manifest_path)
    split_manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    if not isinstance(split_manifest, dict):
        raise TypeError("split manifest must contain a JSON object")
    split_paths = {name: splits_dir / f"{name}.jsonl" for name in SPLIT_NAMES}
    _verify_split_inputs(split_manifest, split_paths)
    if encoder is None:
        encoder = MiniLMTextEncoder(device=device)
    cache = EmbeddingCache(encoder, max_entries=cache_entries)

    training_traces = list(read_jsonl(split_paths["train"]))
    expected_training_count = split_manifest["splits"]["train"]["count"]
    if len(training_traces) != expected_training_count:
        raise ValueError("train split row count does not match its manifest")
    training_rows = list(_feature_examples(training_traces, cache))
    if not training_rows:
        raise ValueError("train split produced no feature rows")
    preprocessor = FeaturePreprocessor().fit(feature for feature, _ in training_rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    schema_path = output_dir / "feature-schema.json"
    schema_text = json.dumps(
        preprocessor.schema.to_dict(),
        ensure_ascii=False,
        allow_nan=False,
        indent=2,
        sort_keys=True,
    )
    schema_path.write_text(schema_text + "\n", encoding="utf-8")

    split_outputs: dict[str, dict[str, Any]] = {}
    for split_name in SPLIT_NAMES:
        if split_name == "train":
            examples: Iterable[tuple[FeatureRow, PrefixLabel]] = training_rows
        else:
            traces = list(read_jsonl(split_paths[split_name]))
            expected_count = split_manifest["splits"][split_name]["count"]
            if len(traces) != expected_count:
                raise ValueError(
                    f"{split_name} split row count does not match manifest"
                )
            examples = _feature_examples(traces, cache)

        output_path = output_dir / f"{split_name}.jsonl.gz"
        count, digest, targets = _write_feature_rows(
            output_path, examples, preprocessor
        )
        split_outputs[split_name] = {
            "path": output_path.name,
            "trace_count": split_manifest["splits"][split_name]["count"],
            "prefix_count": count,
            "sha256": digest,
            "targets": targets,
        }
        if split_name == "train":
            del training_rows

    cache_info = cache.info
    manifest = {
        "format_version": "1",
        "source_split_manifest": str(split_manifest_path),
        "source_split_manifest_sha256": sha256_file(split_manifest_path),
        "group_by": split_manifest["group_by"],
        "preprocessor_fit_split": "train",
        "feature_schema": {
            "path": schema_path.name,
            "sha256": sha256_file(schema_path),
        },
        "encoder": _encoder_manifest(encoder),
        "embedding_cache": {
            "max_entries": cache_info.max_entries,
            "entries": cache_info.entries,
            "hits": cache_info.hits,
            "misses": cache_info.misses,
            "evictions": cache_info.evictions,
        },
        "splits": split_outputs,
    }
    manifest_path = output_dir / "feature-manifest.json"
    manifest_path.write_text(
        json.dumps(
            manifest, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True
        )
        + "\n",
        encoding="utf-8",
    )
    return manifest


def _verify_split_inputs(
    manifest: dict[str, Any],
    split_paths: dict[str, Path],
) -> None:
    split_details = manifest.get("splits")
    if not isinstance(split_details, dict) or set(split_details) != set(SPLIT_NAMES):
        raise ValueError(
            "split manifest must contain train/validation/calibration/test"
        )
    group_by = manifest.get("group_by")
    if group_by not in {"repository", "task"}:
        raise ValueError("split manifest has an unsupported group_by value")
    for split_name, path in split_paths.items():
        details = split_details[split_name]
        if not isinstance(details, dict):
            raise TypeError(f"{split_name} split manifest entry must be an object")
        expected_hash = details.get("sha256")
        if not isinstance(expected_hash, str) or sha256_file(path) != expected_hash:
            raise ValueError(f"{split_name} input hash does not match split manifest")
    verify_split_files(list(split_paths.values()), group_by=group_by)


def _feature_examples(
    traces: Iterable[Trace], cache: EmbeddingCache
) -> Iterator[tuple[FeatureRow, PrefixLabel]]:
    for trace in traces:
        features = build_prefix_features(trace, embedding_cache=cache)
        labels = label_prefixes(trace)
        if len(features) != len(labels):
            raise RuntimeError(
                f"feature/label prefix count mismatch for {trace.run_id}"
            )
        for feature, label in zip(features, labels, strict=True):
            if (
                feature.run_id != label.run_id
                or feature.prefix_index != label.prefix_index
            ):
                raise RuntimeError(
                    f"feature/label provenance mismatch for {trace.run_id}"
                )
            yield feature, label


def _write_feature_rows(
    path: Path,
    examples: Iterable[tuple[FeatureRow, PrefixLabel]],
    preprocessor: FeaturePreprocessor,
) -> tuple[int, str, dict[str, int]]:
    path.parent.mkdir(parents=True, exist_ok=True)
    targets: Counter[str] = Counter()
    count = 0
    with (
        path.open("wb") as raw_file,
        gzip.GzipFile(
            filename="",
            mode="wb",
            fileobj=raw_file,
            compresslevel=6,
            mtime=0,
        ) as compressed,
    ):
        for feature, label in examples:
            processed = preprocessor.transform(feature)
            record = _feature_record(processed, label)
            line = json.dumps(
                record,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            )
            compressed.write((line + "\n").encode("utf-8"))
            count += 1
            targets["unknown" if not label.observed else str(label.target)] += 1
    digest = sha256_file(path)
    return count, digest, dict(sorted(targets.items()))


def _feature_record(feature: ProcessedFeatureRow, label: PrefixLabel) -> dict[str, Any]:
    return {
        "provenance": {
            "run_id": feature.run_id,
            "prefix_index": feature.prefix_index,
            "event_id": feature.event_id,
        },
        "inputs": {
            "numeric_values": feature.numeric_values,
            "numeric_observed": feature.numeric_observed,
            "categorical_ids": feature.categorical_ids,
            "categorical_observed": feature.categorical_observed,
            "embeddings": {
                "task": (
                    feature.task_embedding.vector
                    if feature.task_embedding is not None
                    else None
                ),
                "action": (
                    feature.action_embedding.vector
                    if feature.action_embedding is not None
                    else None
                ),
                "observation": (
                    feature.observation_embedding.vector
                    if feature.observation_embedding is not None
                    else None
                ),
            },
        },
        "target": {
            "failure": label.target,
            "observed": label.observed,
            "sample_weight": label.sample_weight,
        },
    }


def _encoder_manifest(encoder: TextEncoder) -> dict[str, str]:
    if isinstance(encoder, MiniLMTextEncoder):
        return {
            "model_id": MODEL_ID,
            "revision": MODEL_REVISION,
            "cache_namespace": encoder.cache_namespace,
        }
    return {
        "model_id": "injected",
        "cache_namespace": encoder.cache_namespace,
    }
