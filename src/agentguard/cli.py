"""Command-line entry point for AgentGuard."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import socket
import statistics
import sys
import tempfile
import threading
import time
import tracemalloc
import urllib.error
import urllib.request
from pathlib import Path

from agentguard import __version__
from agentguard.data.importer import import_nebius_sample
from agentguard.data.pipeline import materialize_splits
from agentguard.data.schema import Event, EventKind, EventStatus, Outcome, Trace
from agentguard.features.pipeline import materialize_feature_artifacts
from agentguard.runtime.redaction import redact_text


def _smoke() -> int:
    task_text = redact_text("Inspect synthetic task for demo-user@example.test")
    trace = Trace(
        run_id="synthetic-smoke-001",
        task_id="synthetic-task-001",
        task_text=task_text,
        events=(
            Event(
                event_id="event-000",
                seq=0,
                kind=EventKind.ASSISTANT_MESSAGE,
                actor="assistant",
                action_text=redact_text("I will inspect the simulated task."),
            ),
            Event(
                event_id="event-001",
                seq=1,
                kind=EventKind.TOOL_RESULT,
                actor="simulator",
                status=EventStatus.OK,
                tool_name="lookup_order",
                observation_text=redact_text(
                    "Synthetic order found; contact owner demo-user@example.test."
                ),
            ),
        ),
        outcome=Outcome.SUCCESS,
        synthetic=True,
    )
    serialized = json.dumps(
        {
            "run_id": trace.run_id,
            "synthetic": trace.synthetic,
            "event_count": len(trace.events),
            "outcome": trace.outcome.value,
            "task_text": trace.task_text,
            "observations": [event.observation_text for event in trace.events],
        },
        sort_keys=True,
    )
    if "demo-user@example.test" in serialized:
        raise RuntimeError(
            "smoke failed: email redaction did not remove the fixture address"
        )
    print("AgentGuard offline smoke: PASS (synthetic fixture only)")
    print(
        f"Validated {len(trace.events)} ordered events; no model was loaded or evaluated."
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agentguard")
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("smoke", help="validate the offline synthetic trace path")
    data_parser = subparsers.add_parser("data", help="import and split public data")
    data_commands = data_parser.add_subparsers(dest="data_command", required=True)

    import_parser = data_commands.add_parser(
        "import",
        help="stream, license-filter, and normalize a pinned public dataset sample",
    )
    import_parser.add_argument("--source", choices=("nebius",), default="nebius")
    import_parser.add_argument(
        "--limit",
        type=int,
        default=500,
        help="maximum normalized traces to reservoir-sample (the pinned source is fully scanned)",
    )
    import_parser.add_argument("--seed", type=int, default=42)
    import_parser.add_argument(
        "--output", type=Path, default=Path("data/processed/nebius-sample.jsonl")
    )

    split_parser = data_commands.add_parser(
        "split", help="create group-disjoint train/validation/calibration/test files"
    )
    split_parser.add_argument("--input", type=Path, required=True)
    split_parser.add_argument("--output-dir", type=Path, required=True)
    split_parser.add_argument("--seed", type=int, default=42)
    split_parser.add_argument(
        "--group-by", choices=("repository", "task"), default="repository"
    )

    features_parser = data_commands.add_parser(
        "features",
        help="build train-only-preprocessed prefix features from verified splits",
    )
    features_parser.add_argument("--splits-dir", type=Path, required=True)
    features_parser.add_argument("--output-dir", type=Path, required=True)
    features_parser.add_argument(
        "--device",
        default="cpu",
        help="sentence-transformers device (for example cpu, cuda, or mps)",
    )
    features_parser.add_argument("--cache-entries", type=int, default=4096)

    train_parser = subparsers.add_parser(
        "train", help="fit and evaluate reproducible risk models"
    )
    train_commands = train_parser.add_subparsers(dest="train_command", required=True)
    baselines_parser = train_commands.add_parser(
        "baselines",
        help="train empirical, heuristic, logistic, histogram-tree, and length-only baselines",
    )
    baselines_parser.add_argument("--splits-dir", type=Path, required=True)
    baselines_parser.add_argument("--features-dir", type=Path, required=True)
    baselines_parser.add_argument("--output-dir", type=Path, required=True)
    baselines_parser.add_argument("--seed", type=int, default=42)
    baselines_parser.add_argument("--bootstrap-resamples", type=int, default=1000)
    ablations_parser = train_commands.add_parser(
        "ablations", help="compare fixed logistic feature-family variants"
    )
    ablations_parser.add_argument("--splits-dir", type=Path, required=True)
    ablations_parser.add_argument("--features-dir", type=Path, required=True)
    ablations_parser.add_argument("--output-dir", type=Path, required=True)
    ablations_parser.add_argument("--seed", type=int, default=42)
    ablations_parser.add_argument("--bootstrap-resamples", type=int, default=1000)
    temporal_parser = train_commands.add_parser(
        "temporal",
        help="train and evaluate GRU and causal Transformer sequence models",
    )
    temporal_parser.add_argument("--splits-dir", type=Path, required=True)
    temporal_parser.add_argument("--features-dir", type=Path, required=True)
    temporal_parser.add_argument("--output-dir", type=Path, required=True)
    temporal_parser.add_argument("--seed", type=int, default=42)
    temporal_parser.add_argument("--device", default="cpu")
    temporal_parser.add_argument("--epochs", type=int, default=30)
    temporal_parser.add_argument("--patience", type=int, default=5)
    temporal_parser.add_argument("--batch-size", type=int, default=16)
    temporal_parser.add_argument("--max-context", type=int, default=128)
    temporal_parser.add_argument("--stride", type=int, default=64)
    temporal_parser.add_argument(
        "--shuffle-history",
        action="store_true",
        help="shuffle only the history strictly before each target block",
    )
    serve_parser = subparsers.add_parser(
        "serve", help="run the local FastAPI ingestion and scoring service"
    )
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument(
        "--database", type=Path, default=Path("data/runtime/agentguard.sqlite3")
    )
    serve_parser.add_argument("--model-dir", type=Path)
    serve_parser.add_argument("--features-dir", type=Path)
    serve_parser.add_argument("--with-encoder", action="store_true")
    serve_parser.add_argument("--device", default="cpu")
    serve_parser.add_argument("--cors-origin", action="append", default=[])

    sandbox_parser = subparsers.add_parser(
        "sandbox", help="run isolated synthetic recovery experiments"
    )
    sandbox_commands = sandbox_parser.add_subparsers(
        dest="sandbox_command", required=True
    )
    experiment_parser = sandbox_commands.add_parser(
        "experiment",
        help="compare paired control, shadow, and bounded intervention episodes",
    )
    experiment_parser.add_argument("--runs", type=int, default=200)
    experiment_parser.add_argument("--seed", type=int, default=42)
    experiment_parser.add_argument("--fault-rate", type=float, default=0.3)
    experiment_parser.add_argument("--bootstrap-resamples", type=int, default=1000)
    experiment_parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/sandbox-experiment.json"),
    )
    experiment_parser.add_argument(
        "--csv-output",
        type=Path,
        help="optional task-level CSV export",
    )
    experiment_parser.add_argument("--model-dir", type=Path)
    experiment_parser.add_argument("--features-dir", type=Path)
    experiment_parser.add_argument("--with-encoder", action="store_true")
    experiment_parser.add_argument("--device", default="cpu")

    profile_parser = subparsers.add_parser(
        "profile",
        help="measure verified runtime artifact loading and synthetic scoring",
    )
    profile_commands = profile_parser.add_subparsers(
        dest="profile_command", required=True
    )
    runtime_profile_parser = profile_commands.add_parser(
        "runtime",
        help="profile one artifact-backed local scorer",
    )
    runtime_profile_parser.add_argument("--model-dir", type=Path, required=True)
    runtime_profile_parser.add_argument("--features-dir", type=Path, required=True)
    runtime_profile_parser.add_argument("--iterations", type=int, default=100)
    runtime_profile_parser.add_argument("--warmup", type=int, default=10)
    runtime_profile_parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/runtime-profile.json"),
    )

    api_profile_parser = profile_commands.add_parser(
        "api",
        help="measure local HTTP health and event-scoring latency",
    )
    api_profile_parser.add_argument("--model-dir", type=Path)
    api_profile_parser.add_argument("--features-dir", type=Path)
    api_profile_parser.add_argument("--iterations", type=int, default=100)
    api_profile_parser.add_argument("--warmup", type=int, default=10)
    api_profile_parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/api-profile.json"),
    )

    preprocessing_profile_parser = profile_commands.add_parser(
        "preprocessing",
        help="measure causal feature building and train-only preprocessing",
    )
    preprocessing_profile_parser.add_argument(
        "--features-dir", type=Path, required=True
    )
    preprocessing_profile_parser.add_argument("--iterations", type=int, default=100)
    preprocessing_profile_parser.add_argument("--warmup", type=int, default=10)
    preprocessing_profile_parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/preprocessing-profile.json"),
    )

    repeat_profile_parser = profile_commands.add_parser(
        "repeat",
        help="repeat runtime and loopback API profiles",
    )
    repeat_profile_parser.add_argument("--model-dir", type=Path, required=True)
    repeat_profile_parser.add_argument("--features-dir", type=Path, required=True)
    repeat_profile_parser.add_argument("--runs", type=int, default=3)
    repeat_profile_parser.add_argument("--iterations", type=int, default=100)
    repeat_profile_parser.add_argument("--warmup", type=int, default=10)
    repeat_profile_parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/repeat-profile.json"),
    )
    return parser


def _import_data(args: argparse.Namespace) -> int:
    if args.source != "nebius":
        print(f"unsupported data source: {args.source}", file=sys.stderr)
        return 2
    manifest = import_nebius_sample(
        limit=args.limit,
        output=args.output,
        seed=args.seed,
        progress=lambda rows, eligible, sampled: print(
            f"Scanned {rows} rows; {eligible} license-eligible/unique, "
            f"sampling {sampled} traces.",
            flush=True,
        ),
    )
    print(
        "Public dataset import complete: "
        f"{manifest['normalized_traces']} normalized from "
        f"{manifest['source_rows_seen']} inspected source rows."
    )
    print(f"Sample outcomes: {manifest['outcomes']}")
    print(
        f"Eligible source outcomes: {manifest['eligible_outcomes']} "
        f"from {manifest['eligible_source_rows']} license-eligible rows."
    )
    print(f"Manifest: {args.output}.manifest.json")
    print("AI-authored reasoning/actions, patches, and evaluation logs were excluded.")
    return 0


def _split_data(args: argparse.Namespace) -> int:
    manifest = materialize_splits(
        input_path=args.input,
        output_dir=args.output_dir,
        seed=args.seed,
        group_by=args.group_by,
    )
    print(
        f"Created group-disjoint splits for {sum(item['count'] for item in manifest['splits'].values())} "
        f"traces using {args.group_by} groups."
    )
    for split_name, details in manifest["splits"].items():
        print(
            f"{split_name}: {details['count']} traces, "
            f"{details['task_count']} tasks, outcomes={details['outcomes']}"
        )
    return 0


def _build_features(args: argparse.Namespace) -> int:
    manifest = materialize_feature_artifacts(
        splits_dir=args.splits_dir,
        output_dir=args.output_dir,
        device=args.device,
        cache_entries=args.cache_entries,
    )
    print(
        f"Created prefix features with preprocessing fit on "
        f"{manifest['preprocessor_fit_split']} only."
    )
    for split_name, details in manifest["splits"].items():
        print(
            f"{split_name}: {details['prefix_count']} prefixes, "
            f"targets={details['targets']}"
        )
    print(f"Manifest: {args.output_dir / 'feature-manifest.json'}")
    return 0


def _train_ablations(args: argparse.Namespace) -> int:
    from agentguard.training.ablations import evaluate_feature_ablations

    evaluate_feature_ablations(
        splits_dir=args.splits_dir,
        features_dir=args.features_dir,
        output_dir=args.output_dir,
        seed=args.seed,
        bootstrap_resamples=args.bootstrap_resamples,
    )
    print(f"Ablation report: {args.output_dir / 'ablation-report.json'}")
    return 0


def _train_baselines(args: argparse.Namespace) -> int:
    from agentguard.training.baselines import train_and_evaluate_baselines

    report = train_and_evaluate_baselines(
        splits_dir=args.splits_dir,
        features_dir=args.features_dir,
        output_dir=args.output_dir,
        seed=args.seed,
        bootstrap_resamples=args.bootstrap_resamples,
    )
    for model_name, results in report["models"].items():
        test_metrics = results["test"]["pooled_nonterminal"]
        calibrated = results["calibration"]["held_out_test"]["reliability"][
            "temperature_scaled"
        ]
        print(
            f"{model_name}: raw test AP={test_metrics['average_precision']:.4f}, "
            f"ROC-AUC={test_metrics['roc_auc']:.4f}; "
            f"calibrated test Brier={calibrated['brier_score']:.4f}, "
            f"ECE={calibrated['expected_calibration_error']:.4f}"
        )
    print(f"Baseline report: {args.output_dir / 'baseline-report.json'}")
    print(f"Baseline manifest: {args.output_dir / 'baseline-manifest.json'}")
    print("Calibration and policy thresholds use the separate calibration split.")
    print("Test results are descriptive, not a benchmark claim.")
    return 0


def _train_temporal(args: argparse.Namespace) -> int:
    from agentguard.training.temporal import train_and_evaluate_temporal_models

    report = train_and_evaluate_temporal_models(
        splits_dir=args.splits_dir,
        features_dir=args.features_dir,
        output_dir=args.output_dir,
        seed=args.seed,
        device=args.device,
        max_epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        max_context=args.max_context,
        stride=args.stride,
        shuffle_history=args.shuffle_history,
    )
    for model_name, results in report["models"].items():
        test_metrics = results["test"]["pooled_nonterminal"]
        calibrated = results["calibration"]["held_out_test"]["reliability"][
            "temperature_scaled"
        ]
        print(
            f"{model_name}: raw test AP={test_metrics['average_precision']:.4f}, "
            f"ROC-AUC={test_metrics['roc_auc']:.4f}; "
            f"calibrated test Brier={calibrated['brier_score']:.4f}, "
            f"ECE={calibrated['expected_calibration_error']:.4f}"
        )
    print(f"Temporal report: {args.output_dir / 'temporal-report.json'}")
    print(f"Temporal manifest: {args.output_dir / 'temporal-manifest.json'}")
    print("Calibration and policy thresholds use the separate calibration split.")
    print("Test results are descriptive, not a benchmark claim.")
    return 0


def _serve(args: argparse.Namespace) -> int:
    token = os.environ.get("AGENTGUARD_API_TOKEN")
    if (args.model_dir is None) != (args.features_dir is None):
        print(
            "--model-dir and --features-dir must be supplied together",
            file=sys.stderr,
        )
        return 2
    if args.host not in {"127.0.0.1", "::1", "localhost"} and not token:
        print(
            "non-local binding requires AGENTGUARD_API_TOKEN",
            file=sys.stderr,
        )
        return 2
    try:
        import uvicorn
    except ImportError as error:
        raise RuntimeError(
            "Install API dependencies with `uv sync --extra api --locked`."
        ) from error

    from agentguard.api import create_app
    from agentguard.runtime.scoring import RuntimeScorer

    scorer = None
    if args.model_dir is not None and args.features_dir is not None:
        encoder = None
        if args.with_encoder:
            from agentguard.features.embeddings import MiniLMTextEncoder

            encoder = MiniLMTextEncoder(device=args.device)
        scorer = RuntimeScorer.from_artifacts(
            model_dir=args.model_dir,
            features_dir=args.features_dir,
            encoder=encoder,
        )
    else:
        print(
            "No model loaded: events will be persisted with unavailable scores; "
            "no heuristic fallback is enabled.",
            file=sys.stderr,
        )
    app = create_app(
        database_path=args.database,
        scorer=scorer,
        token=token,
        cors_origins=tuple(args.cors_origin),
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def _sandbox_experiment(args: argparse.Namespace) -> int:
    if (args.model_dir is None) != (args.features_dir is None):
        print(
            "--model-dir and --features-dir must be supplied together",
            file=sys.stderr,
        )
        return 2
    if args.with_encoder and args.model_dir is None:
        print("--with-encoder requires model and feature artifacts", file=sys.stderr)
        return 2

    scorer = None
    if args.model_dir is not None and args.features_dir is not None:
        from agentguard.runtime.scoring import RuntimeScorer

        encoder = None
        if args.with_encoder:
            from agentguard.features.embeddings import MiniLMTextEncoder

            encoder = MiniLMTextEncoder(device=args.device)
        scorer = RuntimeScorer.from_artifacts(
            model_dir=args.model_dir,
            features_dir=args.features_dir,
            encoder=encoder,
        )

    from agentguard.sandbox.experiments import run_paired_experiment

    report = run_paired_experiment(
        count=args.runs,
        seed=args.seed,
        fault_rate=args.fault_rate,
        scorer=scorer,
        bootstrap_resamples=args.bootstrap_resamples,
    )
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload, encoding="utf-8")
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    manifest_path = args.output.with_suffix(args.output.suffix + ".manifest.json")
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "agentguard.sandbox.manifest.v1",
                "synthetic": True,
                "report_path": args.output.name,
                "report_sha256": digest,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    if args.csv_output is not None:
        args.csv_output.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "task_id",
            "family",
            "seed",
            "arm",
            "success",
            "step_count",
            "intervention_count",
            "synthetic",
        ]
        with args.csv_output.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            for task in report["task_results"]:
                for arm, episode in task["arms"].items():
                    writer.writerow(
                        {
                            "task_id": task["task_id"],
                            "family": task["family"],
                            "seed": task["seed"],
                            "arm": arm,
                            "success": episode["success"],
                            "step_count": episode["step_count"],
                            "intervention_count": episode["intervention_count"],
                            "synthetic": True,
                        }
                    )
        print(f"Synthetic task CSV: {args.csv_output}")
    print(
        f"Synthetic paired experiment complete: {report['task_count']} tasks; "
        f"report={args.output}"
    )
    print(f"Checksum manifest: {manifest_path}")
    if scorer is None:
        print("Learned intervention arm unavailable: no runtime scorer was supplied.")
    print(
        "Results describe this synthetic simulator only; they are not public-data evidence."
    )
    return 0


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        raise ValueError("cannot calculate percentile of empty values")
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, round((len(ordered) - 1) * fraction)))
    return ordered[index]


def _runtime_profile(args: argparse.Namespace) -> int:
    if args.iterations < 1:
        print("--iterations must be positive", file=sys.stderr)
        return 2
    if args.warmup < 0:
        print("--warmup must be non-negative", file=sys.stderr)
        return 2

    from agentguard.runtime.scoring import RuntimeScorer

    load_started = time.perf_counter()
    tracemalloc.start()
    scorer = RuntimeScorer.from_artifacts(
        model_dir=args.model_dir,
        features_dir=args.features_dir,
        encoder=None,
    )
    _, load_peak_bytes = tracemalloc.get_traced_memory()
    load_ms = (time.perf_counter() - load_started) * 1000.0

    events = (
        Event(
            event_id="profile-tool-call",
            seq=0,
            kind=EventKind.TOOL_CALL,
            actor="assistant",
            status=EventStatus.OK,
            tool_name="read_file",
            call_id="profile-call",
            action_text="Read the synthetic source file",
        ),
        Event(
            event_id="profile-tool-result",
            seq=1,
            kind=EventKind.TOOL_RESULT,
            actor="environment",
            status=EventStatus.ERROR,
            tool_name="read_file",
            call_id="profile-call",
            observation_text="Synthetic transient read error",
        ),
    )

    for iteration in range(args.warmup):
        scorer.score(
            run_id=f"profile-warmup-{iteration}",
            task_text="Inspect a synthetic source file",
            events=events,
        )

    latencies_ms: list[float] = []
    statuses: dict[str, int] = {}
    tracemalloc.reset_peak()
    scoring_peak_before = tracemalloc.get_traced_memory()[1]
    for iteration in range(args.iterations):
        started = time.perf_counter()
        prediction = scorer.score(
            run_id=f"profile-score-{iteration}",
            task_text="Inspect a synthetic source file",
            events=events,
        )
        latencies_ms.append((time.perf_counter() - started) * 1000.0)
        statuses[prediction.status] = statuses.get(prediction.status, 0) + 1
    _, scoring_peak_after = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    artifact_files = [
        path
        for directory in (args.model_dir, args.features_dir)
        for path in directory.rglob("*")
        if path.is_file()
    ]
    artifact_bytes = sum(path.stat().st_size for path in artifact_files)
    elapsed_ms = sum(latencies_ms)
    report = {
        "schema_version": "agentguard.runtime.profile.v1",
        "synthetic": True,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "artifact": {
            "model_version": scorer.model_version,
            "feature_version": scorer.feature_version,
            "file_count": len(artifact_files),
            "bytes": artifact_bytes,
        },
        "load": {
            "milliseconds": load_ms,
            "tracemalloc_peak_bytes": max(load_peak_bytes, 0),
        },
        "scoring": {
            "iterations": args.iterations,
            "warmup": args.warmup,
            "median_ms": statistics.median(latencies_ms),
            "p95_ms": _percentile(latencies_ms, 0.95),
            "mean_ms": elapsed_ms / args.iterations,
            "throughput_per_second": (
                args.iterations * 1000.0 / elapsed_ms if elapsed_ms > 0 else None
            ),
            "tracemalloc_peak_increment_bytes": max(
                0, scoring_peak_after - scoring_peak_before
            ),
            "statuses": dict(sorted(statuses.items())),
        },
        "limitations": [
            "Synthetic in-process benchmark; it is not an API or network benchmark.",
            "Observed timings depend on local hardware and runtime state.",
            "No embedding encoder was loaded in this profile.",
        ],
    }
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload, encoding="utf-8")
    manifest_path = args.output.with_suffix(args.output.suffix + ".manifest.json")
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "agentguard.runtime.profile.manifest.v1",
                "report_path": args.output.name,
                "report_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"Runtime profile complete: iterations={args.iterations}; "
        f"model={scorer.model_version}"
    )
    print(f"Report: {args.output}")
    print(f"Checksum manifest: {manifest_path}")
    print(
        f"Median={report['scoring']['median_ms']:.3f} ms; "
        f"p95={report['scoring']['p95_ms']:.3f} ms"
    )
    return 0


def _api_profile(args: argparse.Namespace) -> int:
    if args.iterations < 1:
        print("--iterations must be positive", file=sys.stderr)
        return 2
    if args.warmup < 0:
        print("--warmup must be non-negative", file=sys.stderr)
        return 2
    if (args.model_dir is None) != (args.features_dir is None):
        print(
            "--model-dir and --features-dir must be supplied together",
            file=sys.stderr,
        )
        return 2

    try:
        import uvicorn
    except ImportError as error:
        raise RuntimeError(
            "Install API dependencies with `uv sync --extra api --locked`."
        ) from error

    from agentguard.api import create_app

    scorer = None
    if args.model_dir is not None and args.features_dir is not None:
        from agentguard.runtime.scoring import RuntimeScorer

        scorer = RuntimeScorer.from_artifacts(
            model_dir=args.model_dir,
            features_dir=args.features_dir,
            encoder=None,
        )

    reserve = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    reserve.bind(("127.0.0.1", 0))
    port = reserve.getsockname()[1]
    reserve.close()

    with tempfile.TemporaryDirectory(prefix="agentguard-api-profile-") as directory:
        app = create_app(
            database_path=Path(directory) / "profile.sqlite3",
            scorer=scorer,
        )
        config = uvicorn.Config(
            app,
            host="127.0.0.1",
            port=port,
            log_level="error",
            access_log=False,
        )
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True)
        server_started = time.perf_counter()
        thread.start()
        deadline = time.perf_counter() + 10.0
        base_url = f"http://127.0.0.1:{port}"
        while not server.started and time.perf_counter() < deadline:
            time.sleep(0.01)
        if not server.started:
            server.should_exit = True
            thread.join(timeout=2)
            raise RuntimeError("profile API server failed to start")
        startup_ms = (time.perf_counter() - server_started) * 1000.0

        def request_json(
            method: str,
            path: str,
            payload: dict[str, object] | None = None,
        ) -> tuple[dict[str, object], int]:
            body = json.dumps(payload).encode("utf-8") if payload is not None else None
            request = urllib.request.Request(
                base_url + path,
                data=body,
                method=method,
                headers={"Accept": "application/json"},
            )
            if body is not None:
                request.add_header("Content-Type", "application/json")
            with urllib.request.urlopen(request, timeout=5) as response:
                return json.loads(response.read().decode("utf-8")), response.status

        try:
            health_latencies: list[float] = []
            for _ in range(args.warmup):
                request_json("GET", "/health/live")

            for _ in range(args.iterations):
                started = time.perf_counter()
                request_json("GET", "/health/live")
                health_latencies.append((time.perf_counter() - started) * 1000.0)

            event_latencies: list[float] = []
            event_request_latencies: list[float] = []
            model_latencies: list[float] = []
            statuses: dict[str, int] = {}
            for iteration in range(args.warmup):
                run, _ = request_json(
                    "POST",
                    "/v1/runs",
                    {"task_text": f"Synthetic profile task {iteration}"},
                )
                run_id = str(run["run_id"])
                event, _ = request_json(
                    "POST",
                    f"/v1/runs/{run_id}/events",
                    {
                        "event_id": f"profile-warmup-{iteration}",
                        "seq": 0,
                        "kind": "tool_call",
                        "actor": "assistant",
                        "status": "ok",
                        "tool_name": "read_file",
                        "call_id": f"profile-warmup-call-{iteration}",
                        "action_text": "Read a synthetic source file",
                    },
                )

            for iteration in range(args.iterations):
                run_started = time.perf_counter()
                run, _ = request_json(
                    "POST",
                    "/v1/runs",
                    {"task_text": f"Synthetic profile task {iteration}"},
                )
                run_id = str(run["run_id"])
                event_started = time.perf_counter()
                event, _ = request_json(
                    "POST",
                    f"/v1/runs/{run_id}/events",
                    {
                        "event_id": f"profile-event-{iteration}",
                        "seq": 0,
                        "kind": "tool_call",
                        "actor": "assistant",
                        "status": "ok",
                        "tool_name": "read_file",
                        "call_id": f"profile-call-{iteration}",
                        "action_text": "Read a synthetic source file",
                    },
                )
                event_latency = (time.perf_counter() - event_started) * 1000.0
                event_request_latencies.append(event_latency)
                event_latencies.append((time.perf_counter() - run_started) * 1000.0)
                score = event["score"]
                if isinstance(score, dict):
                    status = str(score.get("status", "unknown"))
                    statuses[status] = statuses.get(status, 0) + 1
                    latency = score.get("latency_ms")
                    if isinstance(latency, (int, float)):
                        model_latencies.append(float(latency))
        finally:
            server.should_exit = True
            thread.join(timeout=10)

    def summary(values: list[float]) -> dict[str, float | None]:
        if not values:
            return {"median_ms": None, "p95_ms": None, "mean_ms": None}
        return {
            "median_ms": statistics.median(values),
            "p95_ms": _percentile(values, 0.95),
            "mean_ms": sum(values) / len(values),
        }

    report = {
        "schema_version": "agentguard.api.profile.v1",
        "synthetic": True,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "startup": {"milliseconds": startup_ms},
        "health": {"iterations": args.iterations, **summary(health_latencies)},
        "event_ingestion": {
            "iterations": args.iterations,
            "warmup": args.warmup,
            "run_plus_event": summary(event_latencies),
            "event_request": summary(event_request_latencies),
            "server_score_latencies": summary(model_latencies),
            "statuses": dict(sorted(statuses.items())),
        },
        "model": {
            "model_version": scorer.model_version if scorer is not None else None,
            "feature_version": scorer.feature_version if scorer is not None else None,
        },
        "limitations": [
            "Local loopback benchmark; it is not a WAN or container-network benchmark.",
            "Each measured event uses a fresh run and isolated SQLite database.",
            "No embedding encoder was loaded in this profile.",
        ],
    }
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload, encoding="utf-8")
    manifest_path = args.output.with_suffix(args.output.suffix + ".manifest.json")
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "agentguard.api.profile.manifest.v1",
                "report_path": args.output.name,
                "report_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"API profile complete: iterations={args.iterations}; "
        f"model={report['model']['model_version'] or 'unavailable'}"
    )
    print(f"Report: {args.output}")
    print(f"Checksum manifest: {manifest_path}")
    print(f"Health median={summary(health_latencies)['median_ms']:.3f} ms")
    return 0


def _preprocessing_profile(args: argparse.Namespace) -> int:
    if args.iterations < 1:
        print("--iterations must be positive", file=sys.stderr)
        return 2
    if args.warmup < 0:
        print("--warmup must be non-negative", file=sys.stderr)
        return 2

    from agentguard.features.builder import PrefixStream
    from agentguard.features.preprocessing import FeaturePreprocessor

    manifest_path = args.features_dir / "feature-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    schema_reference = manifest.get("feature_schema")
    if not isinstance(schema_reference, dict):
        raise TypeError("feature manifest has no feature schema reference")
    schema_path = args.features_dir / str(schema_reference["path"])
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    preprocessor = FeaturePreprocessor.from_schema_dict(schema)

    event = Event(
        event_id="profile-preprocessing-event",
        seq=0,
        kind=EventKind.TOOL_CALL,
        actor="assistant",
        status=EventStatus.OK,
        tool_name="read_file",
        call_id="profile-preprocessing-call",
        action_text="Read the synthetic source file",
        observation_text="Synthetic readable result",
    )

    def one_prefix(iteration: int) -> tuple[object, tuple[float, ...]]:
        stream = PrefixStream(
            run_id=f"profile-preprocessing-{iteration}",
            task_text="Inspect a synthetic source file",
        )
        row = stream.push(event)
        processed = preprocessor.transform(row)
        vector = preprocessor.vectorize(processed)
        return row, vector

    for iteration in range(args.warmup):
        one_prefix(iteration)

    latencies_ms: list[float] = []
    vector_dimensions: set[int] = set()
    for iteration in range(args.iterations):
        started = time.perf_counter()
        _, vector = one_prefix(args.warmup + iteration)
        latencies_ms.append((time.perf_counter() - started) * 1000.0)
        vector_dimensions.add(len(vector))

    report = {
        "schema_version": "agentguard.preprocessing.profile.v1",
        "synthetic": True,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "profile": {
            "iterations": args.iterations,
            "warmup": args.warmup,
            "median_ms": statistics.median(latencies_ms),
            "p95_ms": _percentile(latencies_ms, 0.95),
            "mean_ms": sum(latencies_ms) / len(latencies_ms),
            "vector_dimensions": sorted(vector_dimensions),
        },
        "artifact": {
            "feature_version": preprocessor.schema.version,
            "schema_sha256": hashlib.sha256(schema_path.read_bytes()).hexdigest(),
        },
        "limitations": [
            "Synthetic in-process preprocessing benchmark.",
            "No optional embedding encoder was loaded.",
            "This excludes public-data batch I/O and API transport.",
        ],
    }
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload, encoding="utf-8")
    manifest_path = args.output.with_suffix(args.output.suffix + ".manifest.json")
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "agentguard.preprocessing.profile.manifest.v1",
                "report_path": args.output.name,
                "report_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"Preprocessing profile complete: iterations={args.iterations}; "
        f"median={report['profile']['median_ms']:.3f} ms"
    )
    print(f"Report: {args.output}")
    print(f"Checksum manifest: {manifest_path}")
    return 0


def _repeat_profile(args: argparse.Namespace) -> int:
    if args.runs < 1:
        print("--runs must be positive", file=sys.stderr)
        return 2
    if args.iterations < 1:
        print("--iterations must be positive", file=sys.stderr)
        return 2
    if args.warmup < 0:
        print("--warmup must be non-negative", file=sys.stderr)
        return 2

    runtime_runs: list[dict[str, object]] = []
    api_runs: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory(prefix="agentguard-repeat-profile-") as directory:
        temporary = Path(directory)
        for run_index in range(args.runs):
            runtime_output = temporary / f"runtime-{run_index}.json"
            runtime_args = argparse.Namespace(
                model_dir=args.model_dir,
                features_dir=args.features_dir,
                iterations=args.iterations,
                warmup=args.warmup,
                output=runtime_output,
            )
            _runtime_profile(runtime_args)
            runtime_runs.append(json.loads(runtime_output.read_text(encoding="utf-8")))

            api_output = temporary / f"api-{run_index}.json"
            api_args = argparse.Namespace(
                model_dir=args.model_dir,
                features_dir=args.features_dir,
                iterations=args.iterations,
                warmup=args.warmup,
                output=api_output,
            )
            _api_profile(api_args)
            api_runs.append(json.loads(api_output.read_text(encoding="utf-8")))

    runtime_medians = [
        float(run["scoring"]["median_ms"])
        for run in runtime_runs
        if isinstance(run["scoring"], dict)
        and isinstance(run["scoring"].get("median_ms"), (int, float))
    ]
    runtime_p95s = [
        float(run["scoring"]["p95_ms"])
        for run in runtime_runs
        if isinstance(run["scoring"], dict)
        and isinstance(run["scoring"].get("p95_ms"), (int, float))
    ]
    api_health_medians = [
        float(run["health"]["median_ms"])
        for run in api_runs
        if isinstance(run["health"], dict)
        and isinstance(run["health"].get("median_ms"), (int, float))
    ]
    api_event_medians = [
        float(run["event_ingestion"]["event_request"]["median_ms"])
        for run in api_runs
        if isinstance(run["event_ingestion"], dict)
        and isinstance(run["event_ingestion"].get("event_request"), dict)
        and isinstance(
            run["event_ingestion"]["event_request"].get("median_ms"),
            (int, float),
        )
    ]

    def aggregate(values: list[float]) -> dict[str, float | None]:
        if not values:
            return {"median_ms": None, "p95_ms": None, "mean_ms": None}
        return {
            "median_ms": statistics.median(values),
            "p95_ms": _percentile(values, 0.95),
            "mean_ms": sum(values) / len(values),
        }

    report = {
        "schema_version": "agentguard.repeat.profile.v1",
        "synthetic": True,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "runs": args.runs,
        "runtime": {
            "per_run_medians_ms": runtime_medians,
            "per_run_p95_ms": runtime_p95s,
            "median_across_runs_ms": aggregate(runtime_medians),
            "p95_across_runs_ms": aggregate(runtime_p95s),
        },
        "api": {
            "per_run_health_medians_ms": api_health_medians,
            "per_run_event_medians_ms": api_event_medians,
            "health_medians_across_runs_ms": aggregate(api_health_medians),
            "event_medians_across_runs_ms": aggregate(api_event_medians),
        },
        "limitations": [
            "Repeat-run profiles remain synthetic local measurements.",
            "The runs do not establish general deployment performance.",
            "Container networking and WAN latency are not included.",
            "The default profile excludes the optional embedding encoder.",
        ],
    }
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload, encoding="utf-8")
    manifest_path = args.output.with_suffix(args.output.suffix + ".manifest.json")
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "agentguard.repeat.profile.manifest.v1",
                "report_path": args.output.name,
                "report_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Repeat profile complete: runs={args.runs}")
    print(f"Report: {args.output}")
    print(f"Checksum manifest: {manifest_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "smoke":
        return _smoke()
    if args.command == "data" and args.data_command == "import":
        return _import_data(args)
    if args.command == "data" and args.data_command == "split":
        return _split_data(args)
    if args.command == "data" and args.data_command == "features":
        return _build_features(args)
    if args.command == "train" and args.train_command == "ablations":
        return _train_ablations(args)
    if args.command == "train" and args.train_command == "baselines":
        return _train_baselines(args)
    if args.command == "train" and args.train_command == "temporal":
        return _train_temporal(args)
    if args.command == "serve":
        return _serve(args)
    if args.command == "sandbox" and args.sandbox_command == "experiment":
        return _sandbox_experiment(args)
    if args.command == "profile" and args.profile_command == "runtime":
        return _runtime_profile(args)
    if args.command == "profile" and args.profile_command == "api":
        return _api_profile(args)
    if args.command == "profile" and args.profile_command == "repeat":
        return _repeat_profile(args)
    if args.command == "profile" and args.profile_command == "preprocessing":
        return _preprocessing_profile(args)
    print(f"unsupported command: {args.command}", file=sys.stderr)
    return 2
