# AgentGuard

**Local-first failure-risk monitoring for tool-using AI agents.**

AgentGuard estimates the chance that an agent task will ultimately fail using
only sanitized, structured events observed so far. It combines a
provenance-aware data pipeline, causal behavioral and semantic features,
baseline and temporal models, calibrated abstention, a streaming API, Python
SDK, interactive dashboard, and synthetic trace replay. The system is designed
to evaluate bounded recovery policies only inside an isolated simulator.

AgentGuard is a research monitor, not an authorization system or a safety
guarantee. A risk prediction is a signal, not proof of an error or evidence
that a recovery action will work.

## Platform capabilities

The current implementation includes the data, modeling, runtime, SDK, and
dashboard foundation:

- Pinned, license-checked trace ingestion with checksums, rejection reports,
  redaction, and repository/task-disjoint splits.
- Incremental prefix features and train-only preprocessing, with outcomes
  separated from online model inputs.
- Empirical, heuristic, logistic, gradient-boosted, GRU, and causal
  Transformer baselines; calibration, OOD detection, evidence, and explicit
  abstention/unavailable states.
- A localhost FastAPI service with ordered, idempotent event ingestion,
  SQLite persistence, resumable SSE, hash-verified model loading, synthetic
  replay, and sync/async Python clients.
- A data-backed dashboard for run metrics, search and filters, run details,
  risk timelines, verified evaluation reports, and text-only synthetic replay.

The wider product scope also includes a deterministic fictional
inventory/order simulator, independently evaluated bounded recovery policies,
paired control/shadow/intervention experiments, and reproducible research and
release artifacts. Those simulator and research-release components are not
part of the current implementation. See [PLAN.md](PLAN.md) for the phase gates
and [STATUS.md](STATUS.md) for verified commands and results. The full
implementation contract is
[AgentGuard_Implementation_Spec.md](AgentGuard_Implementation_Spec.md).

The available public-data sample contains 500 observation-only traces and the
held-out split has 7 independent repository groups. It is a pipeline fixture,
not a representative benchmark; reported results are exploratory and do not
establish generalization.

## Requirements and quick start

- Python 3.11 or newer (the specification's baseline is Python 3.11).
- Node.js 20.19+ or 22.12+ with npm for the optional dashboard.
- No network, credentials, public datasets, or model downloads are needed for
  the initial tests.

```bash
make test
make smoke
```

For an editable install and console script:

```bash
python3 -m pip install -e .
agentguard smoke
```

The smoke check prints that its input is synthetic and validates only schema
and redaction behavior. It does not train a model or report predictive metrics.

## Phase 1: opt-in public data import

Install the pinned Hugging Face dataset-reader extra:

```bash
uv sync --extra data --locked
```

Then explicitly request a public-data import:

```bash
.venv/bin/agentguard data import \
  --source nebius \
  --limit 500 \
  --seed 42 \
  --output data/processed/nebius-sample.jsonl
```

The importer streams the full pinned source to take a reproducible reservoir
sample, joins tasks to a pinned per-repository license table, and writes only
normalized traces plus a manifest and rejection report. It excludes all
model-authored `ai`/`system` text and terminal patches/evaluation logs. It
requires network access and can scan a large dataset; it is not part of `make
test` or `make smoke`. Review [docs/data-sources.md](docs/data-sources.md)
before using imported data.

Create repository-disjoint splits only after import:

```bash
.venv/bin/agentguard data split \
  --input data/processed/nebius-sample.jsonl \
  --output-dir data/processed/splits \
  --seed 42 \
  --group-by repository
```

Small samples are pipeline fixtures, not a research benchmark. The import
manifest and split manifest include checksums and outcome/group counts.

## Phase 2: causal prefix features (complete)

The incremental builder in
[src/agentguard/features/builder.py](src/agentguard/features/builder.py)
emits 12 behavioral fields, three semantic similarities, and three text
truncation indicators with explicit missing-value masks. It keeps task, action,
and observation embeddings separate from provenance and targets. Prefix labels
are stored separately; batch/stream parity and future-event invariance are
covered by tests.

Install the opt-in embedding runtime with `uv sync --extra embeddings --locked`.
It uses [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (Apache-2.0) through the
locked `sentence-transformers` dependency. Each text field produces a
normalized 384-dimensional vector; tokenizer-aware chunks are mean-pooled and
capped at four chunks. Sanitized content is cached in a bounded in-memory LRU
cache (4,096 entries by default). The first real inference downloads the pinned
model files; encoding then runs locally. For example:

```python
from agentguard.features import (
    EmbeddingCache,
    MiniLMTextEncoder,
    build_prefix_features,
)

cache = EmbeddingCache(MiniLMTextEncoder(device="cpu"))
features = build_prefix_features(trace, embedding_cache=cache)
```

Train-only scaling, categorical features, and persisted feature datasets are
implemented by a train-only preprocessor and checksummed artifact pipeline. It
fits numeric median/IQR scales and categorical vocabularies from train prefixes
only, preserves missing-value masks, and maps unseen categories to `<UNK>`.
Each split is verified against the split manifest before features are built.
Feature rows are deterministic gzip JSONL with inputs, provenance, and masked
outcome labels stored in separate fields; the feature schema and artifact
manifest record feature order, preprocessing statistics, split counts, and
SHA-256 hashes.

Generate artifacts after the public-data import and split steps:

```bash
uv sync --extra data --extra embeddings --locked
.venv/bin/agentguard data features \
  --splits-dir data/processed/splits \
  --output-dir data/processed/features \
  --device cpu \
  --cache-entries 4096
```

The command downloads the pinned encoder on first use and performs inference
locally. Artifacts are opt-in and remain under ignored `data/processed/`.
Standard unit tests use a deterministic fake encoder and do not require model
weights. The data artifacts alone do not imply predictive quality.

## Phase 3: baseline training (complete on the pipeline sample)

Install the opt-in training dependencies and run the baseline suite against
the persisted features:

```bash
uv sync --locked --extra training
.venv/bin/agentguard train baselines \
  --splits-dir data/processed/splits \
  --features-dir data/processed/features \
  --output-dir data/processed/baselines \
  --seed 42 \
  --bootstrap-resamples 1000
```

The command fits an empirical train prior, a fixed observable-signal heuristic,
logistic regression, a prefix-length-only control, and histogram gradient
boosting. It trains learned models on nonterminal train prefixes with equal
total weight per run. Validation selects the heuristic threshold and the OOD
cutoff; the separate calibration split fits scalar temperature scaling and
warning/review thresholds. Test labels are evaluation-only. Outputs include
hashed model artifacts, raw and calibrated predictions, reliability plots,
OOD/abstention summaries, and repository-cluster intervals in
`data/processed/baselines/`.

The current 500-trace sample has only seven test repositories. Logistic
regression's run-weighted test average precision was 0.9557 (95% repository
bootstrap interval 0.6018–0.9816); the empirical prior's was 0.8000, and the
length-only control's was 0.8654. These exploratory values are highly
uncertain, do not establish generalization, and must not be presented as
benchmark accuracy. Calibrated probability reliability is also uncertain:
temperature scaling improved some model Brier/ECE values and worsened others.
Baseline files use joblib serialization; only load locally generated artifacts
after verifying their manifest hashes.

## Phase 4: temporal models

Install the opt-in training and temporal dependencies, then run both sequence
models:

```bash
uv sync --locked --extra training --extra temporal
uv run --locked --extra training --extra temporal \
  python -m unittest discover -s tests -p 'test_temporal.py' -v
.venv/bin/agentguard train temporal \
  --splits-dir data/processed/splits \
  --features-dir data/processed/features \
  --output-dir data/processed/temporal \
  --seed 42 \
  --device cpu \
  --epochs 30 \
  --patience 5 \
  --batch-size 16
```

The GRU and two-block, four-head Transformer use bounded 128-prefix contexts
and a target stride of 64. Every labeled nonterminal prefix is scored exactly
once; terminal outcomes are excluded. Both models use causal sequence
processing, explicit padding masks, equal total loss weight per run, and
validation-only average-precision early stopping. CPU runs enable deterministic
PyTorch algorithms. Checkpoints use `safetensors`; reports, configs, predictions, source hashes,
and checkpoint hashes are written to `data/processed/temporal/`. Calibration
is a post-fit step: it does not affect training or checkpoint selection.

On the current sample, GRU test AP/AUROC/Brier were 0.9190/0.7839/0.1230; the
causal Transformer results were 0.9118/0.7412/0.1496. The test set contains
only 50 traces from 7 repository groups, and the repository-bootstrap AP
intervals were broad (GRU 0.5745–0.9868; Transformer 0.4214–0.9796). These are
exploratory sample results, not benchmark or generalization claims. See Phase 5
for calibrated reliability and policy results; the calibration sample has
only 10 independent repository groups.

## Phase 5: calibration, thresholds, and abstention

The baseline and temporal training commands above now run a post-fit
calibration stage. Temperature scaling uses calibration-split probabilities
converted to logits. Validation-only OOD cutoffs use train-standardized
embedding distance and observed-feature missingness. Warning and review
thresholds are selected on calibration data to target run-weighted false-alarm
rates of 10% and 5%, respectively. Test data are only used for reporting.

Reports include raw-versus-calibrated Brier scores, fixed-bin ECE and
reliability data, generated SVG reliability plots, false-alarm/recall at the
selected thresholds, risk-coverage/selective-error curves, and OOD summaries.
Out-of-distribution rows abstain rather than receiving a normal prediction;
high-risk OOD rows may be routed to human review. A low-risk/no-alert result is
not a safety guarantee. Deterministic reason evidence links supported
observable signals to the current event ID; unsupported `INVALID_ARGUMENT`
evidence is explicitly unavailable for this observation-only source.

Isotonic calibration was not attempted because the calibration split contains
only 10 independent repository groups, below the documented 20-group-per-class
minimum. Ensemble disagreement is also unavailable because only single-seed
models have been trained. Current calibration estimates are exploratory and
must not be treated as reliable probabilities or benchmark policy thresholds.
Artifacts are included in each training output, for example
`data/processed/temporal/temporal-report.json`,
`data/processed/temporal/ood-detector.json`, and
`data/processed/temporal/reliability-gru.svg`.

## Phase 6: local API, replay, and SDK

Install the optional API dependencies and start the localhost service:

```bash
uv sync --locked --extra api
.venv/bin/agentguard serve \
  --model-dir data/processed/baselines \
  --features-dir data/processed/features
```

The service verifies model, feature-schema, calibration, and OOD artifact
hashes before loading the JSON logistic-regression runtime model. This serving
path does not deserialize the training-only joblib files. To use the pinned
local text encoder, install the embeddings extra and pass `--with-encoder`;
without it, missing semantic embeddings can correctly cause OOD abstention.
If no model artifacts are supplied, events are still persisted but receive an
explicit unavailable score, never a heuristic substitute.

The API provides run/event ingestion, immutable evaluator-supplied finalization,
paginated run/event/score reads, model and readiness endpoints, SSE score
streams resumable with `Last-Event-ID`, and clearly synthetic fixture replay
with pause/resume/seek/speed controls. SQLite WAL persistence uses ordered,
idempotent event IDs and sequences. Non-local binding requires
`AGENTGUARD_API_TOKEN`; the default binds only to `127.0.0.1`.

The synchronous client is dependency-light; an async wrapper is also
available. For example:

```python
from agentguard.client import AgentGuardClient
from agentguard.data.schema import EventStatus, Outcome

with AgentGuardClient("http://127.0.0.1:8000") as client:
    client.start_run("Inspect a synthetic task", framework="example")
    client.record_action("Read the requested source", tool_name="read_file")
    score = client.record_observation(
        "Synthetic file contents",
        tool_name="read_file",
        status=EventStatus.OK,
    )
    print(score["score"]["recommendation"])
    # Supply an outcome only after an independent evaluator completes.
    client.finalize(Outcome.SUCCESS, provenance="independent evaluator")
```

Optional SDK fail-open mode writes redacted event JSONL locally and explicitly
abstains. It stays offline after a transport failure; it does not automatically
replay or finalize those events. Reconcile the logged sequence before resuming
remote ingestion. This is not a guarantee of delivery. Sandbox-only recovery
policy evaluation is not included in the current implementation.

## Phase 7: local dashboard

The React dashboard reads only the local API. Its overview reports stored-run
counts, denominator-aware outcome and alert rates, score availability, model
versions, and observed latency. The run explorer supports search, time/domain/
model filters, persisted event and score details, a calibrated-risk timeline,
and live score updates. The Evaluation Reports page displays only the
checksummed temporal report and labels its small-sample results exploratory.

The Replay Lab uses explicitly synthetic, text-only fixtures. Pause, resume,
single-event step, seek, and speed controls do not execute fixture text or
perform agent actions. The Sandbox Lab is visibly unavailable until Phase 8.

Start the API in one terminal with `make serve`, then start the dashboard in
another:

```bash
npm ci --prefix frontend
make dashboard
```

The Vite development server proxies API requests to `127.0.0.1:8000`. The
dashboard reports unavailable scores when no model is loaded; it does not
replace a missing model with a heuristic. Run the frontend checks with
`make dashboard-build`, `make dashboard-lint`, and `make dashboard-test`.
Playwright needs its Chromium browser installed once with
`cd frontend && npx playwright install chromium`.

## Simulator and research-release scope

The full system is intended to close the loop between observing a run and
testing whether a bounded recommendation helps:

- **Deterministic simulator:** a fictional inventory/order environment with
  structured, permission-checked tools, seeded initial state, explicit task
  predicates, fixed fault schedules, and a bounded step budget. A scripted
  agent follows only observable rules; an optional provider-backed adapter
  requires explicit opt-in. The agent cannot read evaluator ground truth. The
  simulator has no real accounts, external network access, or filesystem
  access outside its temporary workspace.
- **Bounded recovery policy:** shadow monitoring by default, with observable
  recommendations such as warn, safe idempotent retry, evidence-based replan,
  human review, or stop. Policy thresholds, cooldowns, action budgets,
  allowlists, model versions, and applied actions are auditable. A prediction
  never grants permission to call a tool. Scoring proposed actions before
  execution is a separate mode and requires its own validation.
- **Paired intervention study:** compare control, shadow, heuristic, and
  learned-policy arms on matched tasks, seeds, agent settings, and resource
  budgets. An independent evaluator checks final simulated state. Report paired
  success and recovery, harmed-success count, interventions, cost, tokens,
  latency, false stops, and uncertainty intervals; replay alone is not evidence
  of recovery benefit.
- **Operator and experiment views:** a read-only policy/model view, sandbox-only
  threshold overrides, live seeded scenarios, and downloadable per-run and
  aggregate experiment results in JSON/CSV.
- **Research and release artifacts:** cross-framework/domain evaluation when
  source schemas and licenses are verified; feature/model ablations, shuffled
  label checks, calibration and early-warning metrics; reproducible configs,
  data/model cards, checksums, explicit retention/deletion rules, and JSON/CSV
  experiment exports. Profile preprocessing, inference latency, throughput,
  memory, and artifact size; document measured results rather than treating
  performance targets as achieved results. Optional OpenTelemetry integration,
  containerized API/UI startup, and health checks belong to release packaging.

These are defined product capabilities, not claims that the simulator,
intervention study, cross-domain evaluation, or deployment packaging already
exists. The current runtime remains observational, and the dashboard marks
the sandbox lab unavailable.

## Data and safety

Raw public traces must not be executed. Inspect and record each source's
license, exact revision, schema, outcome semantics, and checksum before
importing it. Do not use hidden reasoning, terminal outcomes, final patches, or
future events as online features. Dataset messages are untrusted; only
explicitly structured observable fields are model inputs. Simulator actions
must remain local and allowlisted.

## Development

`uv sync --locked` installs the locked development dependencies. `make test`
runs the unit suite with API tests enabled, `make smoke` performs the offline
synthetic check, `make lint` checks Ruff, and `make serve` starts a local API
without loading a model. `make data-import` explicitly starts the
network-backed public-data import. For scoring, pass the trained artifact
directories as shown above; no command substitutes a heuristic for a missing
model. Frontend targets are documented in the Phase 7 section.
