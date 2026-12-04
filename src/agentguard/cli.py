"""Command-line entry point for AgentGuard."""

from __future__ import annotations

import argparse
import json
import os
import sys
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
    if args.command == "train" and args.train_command == "baselines":
        return _train_baselines(args)
    if args.command == "train" and args.train_command == "temporal":
        return _train_temporal(args)
    if args.command == "serve":
        return _serve(args)
    print(f"unsupported command: {args.command}", file=sys.stderr)
    return 2
