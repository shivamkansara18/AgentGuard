"""Reproducible GRU and causal Transformer prefix-risk experiments."""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as torch_functional

from agentguard.data.normalize import sha256_file
from agentguard.training.baselines import _write_predictions
from agentguard.training.calibration import calibrate_and_evaluate_models
from agentguard.training.dataset import FeatureDataset, load_feature_artifacts
from agentguard.training.evaluation import evaluate_split
from agentguard.training.sequences import SequenceWindow, make_sequence_windows

DEFAULT_MAX_CONTEXT = 128
DEFAULT_STRIDE = 64
DEFAULT_HIDDEN_SIZE = 128
DEFAULT_BATCH_SIZE = 16
_MODEL_NAMES = ("gru", "causal_transformer")


class GRURiskModel(nn.Module):
    """Unidirectional recurrent classifier with one score per prefix."""

    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.input_projection = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.gru = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.classifier = nn.Linear(hidden_size, 1)

    def forward(self, features: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        projected = self.input_projection(features)
        encoded, _ = self.gru(projected)
        logits = self.classifier(encoded).squeeze(-1)
        return logits.masked_fill(~valid_mask, 0.0)


class CausalTransformerRiskModel(nn.Module):
    """Transformer classifier whose outputs cannot attend to future prefixes."""

    def __init__(self, input_size: int, hidden_size: int, max_context: int) -> None:
        super().__init__()
        if hidden_size % 4:
            raise ValueError("Transformer hidden_size must be divisible by four")
        self.max_context = max_context
        self.input_projection = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.position_embedding = nn.Embedding(max_context, hidden_size)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=4,
            dim_feedforward=hidden_size * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=2,
            enable_nested_tensor=False,
        )
        self.classifier = nn.Linear(hidden_size, 1)

    def forward(self, features: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        sequence_length = features.shape[1]
        if sequence_length > self.max_context:
            raise ValueError("input sequence exceeds configured max_context")
        positions = torch.arange(sequence_length, device=features.device)
        projected = self.input_projection(features)
        encoded = self.encoder(
            projected + self.position_embedding(positions).unsqueeze(0),
            mask=torch.triu(
                torch.ones(
                    (sequence_length, sequence_length),
                    dtype=torch.bool,
                    device=features.device,
                ),
                diagonal=1,
            ),
            src_key_padding_mask=~valid_mask,
        )
        logits = self.classifier(encoded).squeeze(-1)
        return logits.masked_fill(~valid_mask, 0.0)


def build_temporal_model(
    model_name: str,
    *,
    input_size: int,
    hidden_size: int = DEFAULT_HIDDEN_SIZE,
    max_context: int = DEFAULT_MAX_CONTEXT,
) -> nn.Module:
    """Create one supported causal sequence classifier."""
    if model_name == "gru":
        return GRURiskModel(input_size, hidden_size)
    if model_name == "causal_transformer":
        return CausalTransformerRiskModel(input_size, hidden_size, max_context)
    raise ValueError(f"unsupported temporal model: {model_name}")


def train_and_evaluate_temporal_models(
    *,
    splits_dir: Path,
    features_dir: Path,
    output_dir: Path,
    seed: int = 42,
    device: str = "cpu",
    max_epochs: int = 30,
    patience: int = 5,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_context: int = DEFAULT_MAX_CONTEXT,
    stride: int = DEFAULT_STRIDE,
    shuffle_history: bool = False,
) -> dict[str, Any]:
    """Train temporal models, select by validation AP, and evaluate test once."""
    if max_epochs < 1:
        raise ValueError("max_epochs must be positive")
    if patience < 1:
        raise ValueError("patience must be positive")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    if max_context < 1 or not 1 <= stride <= max_context:
        raise ValueError(
            "context must be positive and stride must be between 1 and context"
        )

    selected_device = _resolve_device(device)
    artifacts = load_feature_artifacts(
        splits_dir=splits_dir,
        features_dir=features_dir,
    )
    train = artifacts.splits["train"]
    validation = artifacts.splits["validation"]
    calibration = artifacts.splits["calibration"]
    test = artifacts.splits["test"]
    history_shuffle_seed = seed if shuffle_history else None
    windows = {
        name: make_sequence_windows(
            dataset,
            max_context=max_context,
            stride=stride,
            history_shuffle_seed=history_shuffle_seed,
        )
        for name, dataset in artifacts.splits.items()
    }
    train_windows = windows["train"]
    validation_windows = windows["validation"]
    test_windows = windows["test"]
    calibration_windows = windows["calibration"]
    if not test_windows or not calibration_windows:
        raise ValueError(
            "test and calibration must contain labeled nonterminal prefixes"
        )
    if not train_windows or not validation_windows:
        raise ValueError(
            "train and validation must contain labeled nonterminal prefixes"
        )
    if set(train.labels[train.nonterminal_mask].tolist()) != {0, 1}:
        raise ValueError("train split must contain both success and failure labels")
    if set(validation.labels[validation.nonterminal_mask].tolist()) != {0, 1}:
        raise ValueError(
            "validation split must contain both success and failure labels"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_reports: dict[str, dict[str, Any]] = {}
    model_artifacts: dict[str, dict[str, str]] = {}
    score_by_model: dict[str, dict[str, NDArray[np.float64]]] = {}

    for model_offset, model_name in enumerate(_MODEL_NAMES):
        model_seed = seed + model_offset
        _set_reproducibility(model_seed)
        model = build_temporal_model(
            model_name,
            input_size=train.features.shape[1],
            max_context=max_context,
        ).to(selected_device)
        best_state, best_epoch, best_validation_ap = _fit_model(
            model,
            train_windows,
            validation,
            validation_windows,
            device=selected_device,
            seed=model_seed,
            max_epochs=max_epochs,
            patience=patience,
            batch_size=batch_size,
        )
        model.load_state_dict(best_state)
        validation_scores = _predict_dataset(
            model, validation, validation_windows, selected_device, batch_size
        )
        test_scores = _predict_dataset(
            model, test, test_windows, selected_device, batch_size
        )
        calibration_scores = _predict_dataset(
            model, calibration, calibration_windows, selected_device, batch_size
        )

        validation_metrics = evaluate_split(
            validation, validation_scores, threshold=0.5
        )
        test_metrics = evaluate_split(
            test, test_scores, threshold=0.5, bootstrap_resamples=1000, seed=seed
        )
        model_config = {
            "architecture": model_name,
            "input_size": int(train.features.shape[1]),
            "hidden_size": DEFAULT_HIDDEN_SIZE,
            "max_context": max_context,
            "window_stride": stride,
            "history_shuffle_seed": history_shuffle_seed,
            "batch_size": batch_size,
            "optimizer": "AdamW",
            "learning_rate": 0.0003,
            "weight_decay": 0.01,
            "max_epochs": max_epochs,
            "early_stopping_patience": patience,
            "selection_metric": "run-weighted validation average precision",
            "selected_epoch": best_epoch,
            "seed": model_seed,
            "device": str(selected_device),
            "threshold": 0.5,
            "sample_weighting": "equal total loss weight per run over nonterminal prefixes",
        }
        checkpoint_path = model_dir / f"{model_name}.safetensors"
        save_file(
            {
                name: tensor.detach().cpu().contiguous()
                for name, tensor in best_state.items()
            },
            checkpoint_path,
        )
        config_path = model_dir / f"{model_name}.config.json"
        _write_json(config_path, model_config)
        model_artifacts[model_name] = {
            "checkpoint": {
                "path": checkpoint_path.relative_to(output_dir).as_posix(),
                "sha256": sha256_file(checkpoint_path),
                "format": "safetensors",
            },
            "config": {
                "path": config_path.relative_to(output_dir).as_posix(),
                "sha256": sha256_file(config_path),
                "format": "json",
            },
        }
        model_reports[model_name] = {
            "config": model_config,
            "best_validation_average_precision": best_validation_ap,
            "validation": validation_metrics,
            "test": test_metrics,
        }
        score_by_model[model_name] = {
            "validation": validation_scores,
            "calibration": calibration_scores,
            "test": test_scores,
        }

    calibration_report, calibration_artifacts = calibrate_and_evaluate_models(
        train=train,
        validation=validation,
        calibration=calibration,
        test=test,
        feature_schema=artifacts.schema,
        scores_by_model=score_by_model,
        output_dir=output_dir,
        seed=seed,
    )
    for model_name, results in model_reports.items():
        results["calibration"] = calibration_report["models"][model_name]

    prediction_artifacts = {
        split_name: _write_predictions(
            output_dir / f"predictions-{split_name}.jsonl.gz",
            artifacts.splits[split_name],
            {name: scores[split_name] for name, scores in score_by_model.items()},
        )
        for split_name in ("validation", "test")
    }
    report = {
        "format_version": "1",
        "seed": seed,
        "positive_class": "eventual_failure",
        "calibration_split_used": True,
        "test_set_policy": "architectures and checkpoints selected using validation only; test evaluated once",
        "context_policy": {
            "max_context_prefixes": max_context,
            "target_stride": stride,
            "history_shuffle_seed": history_shuffle_seed,
            "history_order": "shuffled before target block"
            if shuffle_history
            else "chronological",
            "prefix_coverage": "each labeled nonterminal prefix is scored exactly once",
            "terminal_prefixes": "excluded",
        },
        "training": _sequence_split_summary(train, train_windows),
        "validation": _sequence_split_summary(validation, validation_windows),
        "test": _sequence_split_summary(test, test_windows),
        "metrics": {
            "primary": "run-weighted average precision on labeled nonterminal prefixes",
            "additional": [
                "run-weighted ROC AUC",
                "run-weighted Brier score",
                "precision/recall/F1 at fixed threshold 0.5",
                "25%/50%/75% relative checkpoints",
                "repository-cluster bootstrap 95% intervals on test pooled metrics",
            ],
        },
        "models": model_reports,
        "calibration": calibration_report,
        "predictions": prediction_artifacts,
        "limitations": [
            "The 500-trace observation-only sample is a pipeline-validation fixture, not a representative benchmark.",
            "Repository clusters are sparse in validation and test; test confidence intervals are correspondingly uncertain.",
            "Calibration and false-alarm thresholds use a small calibration split and are exploratory.",
        ],
    }
    report_path = output_dir / "temporal-report.json"
    _write_json(report_path, report)
    manifest = {
        "format_version": "1",
        "seed": seed,
        "source_feature_manifest_sha256": artifacts.feature_manifest_sha256,
        "source_feature_schema_sha256": artifacts.schema_sha256,
        "source_split_manifest_sha256": artifacts.feature_manifest[
            "source_split_manifest_sha256"
        ],
        "dependency_versions": {
            "torch": torch.__version__,
            "safetensors": version("safetensors"),
            "numpy": np.__version__,
        },
        "serialization": {
            "model_format": "safetensors",
            "trust_warning": "Checkpoints contain tensor state only; configs and source hashes are recorded alongside them.",
        },
        "models": model_artifacts,
        "predictions": prediction_artifacts,
        "calibration_artifacts": calibration_artifacts,
        "report": {
            "path": report_path.name,
            "sha256": sha256_file(report_path),
        },
    }
    _write_json(output_dir / "temporal-manifest.json", manifest)
    return report


def _fit_model(
    model: nn.Module,
    train_windows: Sequence[SequenceWindow],
    validation: FeatureDataset,
    validation_windows: Sequence[SequenceWindow],
    *,
    device: torch.device,
    seed: int,
    max_epochs: int,
    patience: int,
    batch_size: int,
) -> tuple[dict[str, torch.Tensor], int, float]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.01)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    best_average_precision = -1.0
    epochs_without_improvement = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        order = torch.randperm(len(train_windows), generator=generator).tolist()
        for start in range(0, len(order), batch_size):
            batch_windows = [
                train_windows[index] for index in order[start : start + batch_size]
            ]
            features, labels, valid_mask, sample_weights = _collate(
                batch_windows, device
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model(features, valid_mask)
            losses = torch_functional.binary_cross_entropy_with_logits(
                logits, labels, reduction="none"
            )
            loss = (losses * sample_weights).sum() / len(batch_windows)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite training loss at epoch {epoch}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        validation_scores = _predict_dataset(
            model, validation, validation_windows, device, batch_size
        )
        validation_report = evaluate_split(validation, validation_scores, threshold=0.5)
        pooled_validation = validation_report["pooled_nonterminal"]
        if not isinstance(pooled_validation, dict):
            raise TypeError("validation report has no pooled metrics")
        average_precision_value = pooled_validation.get("average_precision")
        if not isinstance(average_precision_value, (int, float)):
            raise TypeError("validation report has no average precision")
        average_precision = float(average_precision_value)
        if average_precision > best_average_precision:
            best_average_precision = average_precision
            best_epoch = epoch
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    if best_state is None:
        raise RuntimeError("temporal training completed without a checkpoint")
    return best_state, best_epoch, best_average_precision


def _predict_dataset(
    model: nn.Module,
    dataset: FeatureDataset,
    windows: Sequence[SequenceWindow],
    device: torch.device,
    batch_size: int,
) -> NDArray[np.float64]:
    model.eval()
    scores = np.full(len(dataset.labels), 0.5, dtype=np.float64)
    scored = np.zeros(len(dataset.labels), dtype=np.bool_)
    with torch.inference_mode():
        for start in range(0, len(windows), batch_size):
            batch_windows = windows[start : start + batch_size]
            features, _, valid_mask, _ = _collate(batch_windows, device)
            probabilities = torch.sigmoid(model(features, valid_mask)).cpu().numpy()
            for batch_index, window in enumerate(batch_windows):
                target_positions = np.flatnonzero(window.target_mask)
                target_rows = window.row_indices[target_positions]
                if scored[target_rows].any():
                    raise RuntimeError("a nonterminal prefix was scored more than once")
                scores[target_rows] = probabilities[batch_index, target_positions]
                scored[target_rows] = True
    if not np.array_equal(scored, dataset.nonterminal_mask):
        raise RuntimeError("temporal predictions do not cover nonterminal prefixes")
    return scores


def _collate(
    windows: Sequence[SequenceWindow], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not windows:
        raise ValueError("cannot collate an empty batch")
    max_length = max(len(window.features) for window in windows)
    input_size = windows[0].features.shape[1]
    feature_batch = np.zeros((len(windows), max_length, input_size), dtype=np.float32)
    label_batch = np.zeros((len(windows), max_length), dtype=np.float32)
    valid_batch = np.zeros((len(windows), max_length), dtype=np.bool_)
    weight_batch = np.zeros((len(windows), max_length), dtype=np.float32)
    for batch_index, window in enumerate(windows):
        length = len(window.features)
        if window.features.shape[1] != input_size:
            raise ValueError("sequence windows have inconsistent input dimensions")
        feature_batch[batch_index, :length] = window.features
        label_batch[batch_index, :length] = window.labels
        valid_batch[batch_index, :length] = True
        weight_batch[batch_index, :length] = window.sample_weights
    return (
        torch.from_numpy(feature_batch).to(device),
        torch.from_numpy(label_batch).to(device),
        torch.from_numpy(valid_batch).to(device),
        torch.from_numpy(weight_batch).to(device),
    )


def _set_reproducibility(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False


def _resolve_device(device: str) -> torch.device:
    selected = torch.device(device)
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    if selected.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is unavailable")
    if selected.type not in {"cpu", "cuda", "mps"}:
        raise ValueError(f"unsupported device type: {selected.type}")
    return selected


def _sequence_split_summary(
    dataset: FeatureDataset, windows: Sequence[SequenceWindow]
) -> dict[str, int]:
    lengths: dict[str, int] = {}
    for run_id, length in zip(dataset.run_ids, dataset.trace_lengths, strict=True):
        lengths.setdefault(run_id, int(length))
    return {
        "trace_count": len(set(dataset.run_ids)),
        "group_count": len(set(dataset.group_ids)),
        "all_prefixes": len(dataset.labels),
        "nonterminal_labeled_prefixes": int(dataset.nonterminal_mask.sum()),
        "terminal_prefixes_excluded": int(
            (
                dataset.label_observed
                & ~(dataset.prefix_indices < dataset.trace_lengths)
            ).sum()
        ),
        "sequence_window_count": len(windows),
        "longest_window_prefixes": max(len(window.row_indices) for window in windows),
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(
            payload, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True
        )
        + "\n",
        encoding="utf-8",
    )
