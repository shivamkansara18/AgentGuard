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

## Project at a glance

**Status:** Verified local release candidate. The API, SDK, dashboard,
synthetic replay, and sandbox run end to end. Representative independent
evaluation and remote CI on this candidate remain release gates.

AgentGuard addresses a practical observability problem for agent systems:
operators often learn that a run failed only after it ends. AgentGuard
scores the current prefix, streams the score to an operator dashboard,
and abstains when the input falls outside its fitted coverage. The same
trace can be replayed to investigate what the monitor observed at each step.

| Engineering outcome | Verified result |
|---|---|
| Reproducible data pipeline | Scanned 80,036 pinned source rows, normalized 500 licensed traces, and exported 45 checksummed artifacts from raw import through evaluation |
| Leakage control | Repository and task separation before prefix generation, with train-only preprocessing and separate validation and calibration splits |
| Local runtime | FastAPI, SQLite WAL, ordered and idempotent ingestion, resumable SSE, sync/async Python SDK, and hash-verified model loading |
| Operator workflow | React and TypeScript dashboard for live metrics, run timelines, score evidence, report inspection, and synthetic replay |
| Reliability checks | 87 Python tests with optional extras, 8 Playwright tests, live model-backed Docker smoke, and 73 files verified across 8 release manifests |

[Research report](docs/RESEARCH_REPORT.md) · [Verified status](STATUS.md) ·
[Architecture diagram](docs/RESEARCH_REPORT.md#data-and-experimental-protocol) ·
[Implementation plan](PLAN.md)

## Evaluation results

The reproduced Nebius pipeline used **500 observation-only traces** and
**12,000 prefixes**. The repository-disjoint split used seed 42 and allocated
346 runs to training, 54 to validation, 50 to calibration, and 50 to test.
The test reports cover **1,452 nonterminal prefixes across seven repositories**.
Metrics weight each run equally. The test set's run-weighted failure
prevalence was 80%, so the always-failure classifier reached 80% accuracy.

| Model | Average precision | ROC AUC | Brier score |
|---|---:|---:|---:|
| Empirical training prior | 0.8000 | 0.5000 | 0.1600 |
| Fixed observable heuristic | 0.8618 | 0.6295 | 0.4572 |
| Prefix length only | 0.8654 | 0.5943 | 0.1580 |
| Logistic regression | 0.9559 | 0.8489 | 0.1336 |
| Histogram gradient boosting | 0.9533 | 0.8311 | 0.1762 |
| GRU | **0.9590** | **0.8687** | **0.1061** |
| Causal Transformer | 0.9117 | 0.7413 | 0.1496 |

These are raw held-out scores from the pinned raw-data reproduction.
Higher average precision and ROC AUC indicate better ranking. Lower Brier
score indicates better probability accuracy. At a 0.50 cutoff, the GRU
reached **86.5% run-weighted accuracy** and logistic regression reached
**80.2%**. A separate offline logistic experiment selected its cutoff on
validation and reached **84.1%** test accuracy with **97.6% failure recall**.
That cutoff experiment was exploratory and did not change the deployed policy.

- **Evaluation settings:** pinned MiniLM text embeddings with 384 dimensions,
  128-prefix temporal windows with stride 64, validation-only checkpoint
  selection, calibration-only temperature and alert thresholds, 25%/50%/75%
  relative checkpoints, and 1,000 repository-bootstrap resamples.
- **Runtime parity:** on 641 matched held-out prefixes, the corrected
  deployed logistic scorer produced 579 usable scores and 62 abstentions,
  with zero disagreements against offline abstention decisions.
- **Serving tradeoff:** the local CPU-encoder observation workload measured
  event p95 of 235 ms at concurrency 1, 904 ms at concurrency 4, and
  3,461 ms at concurrency 16. Those timing runs preceded the OOD parity fix.
- **Intervention finding:** on 200 matched fictional tasks, the learned arm
  made no recovery recommendations and matched control at 130 successes.
- **External coverage:** the frozen mini-SWE-agent pilot yielded one usable
  score out of 15 across seven independent repositories. This is too few
  to estimate external accuracy. The internal scores are exploratory.

[Data card](docs/DATA_CARD.md) · [Model card](docs/MODEL_CARD.md) ·
[Reproduce the evaluation](docs/REPRODUCIBILITY.md)

## Quick start

Use Python 3.11 or 3.14 with `uv`, and Node.js 22.12+ with npm for the
dashboard. After dependency installation, the offline checks use synthetic
fixtures and require no model or dataset downloads.

```bash
uv sync --locked --extra api
make test smoke lint
```

Start the API with `make serve`. In a second terminal, run
`npm ci --prefix frontend` and `make dashboard`, then open the URL printed
by Vite. With the API running, `make demo` creates two synthetic replays and
a paired sandbox experiment. The default API reports learned scoring as
unavailable until you supply verified model and feature artifacts. See
[the demo walkthrough](#two-minute-demo) and
[model-backed deployment](docs/DEPLOYMENT.md).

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
remote ingestion. Recovery policy evaluation runs in the separate synthetic
sandbox.

## Phase 7: local dashboard

The React dashboard reads only the local API. Its overview reports stored-run
counts, denominator-aware outcome and alert rates, score availability, model
versions, and observed latency. The run explorer supports search, time/domain/
model filters, persisted event and score details, a calibrated-risk timeline,
and live score updates. The Evaluation Reports page displays only the
checksummed temporal report and labels its small-sample results exploratory.

The Replay Lab uses explicitly synthetic, text-only fixtures. Pause, resume,
single-event step, seek, and speed controls do not execute fixture text or
perform agent actions. The synthetic Sandbox Lab is documented in Phase 8 below.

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

### Two-minute demo

Start the local API and dashboard as above. For learned scores, start the API
with the verified model and feature directories documented in
[Local deployment](docs/DEPLOYMENT.md).

```bash
make demo
```

The command replays two fictional traces, records their fixture outcomes
after replay, runs a paired sandbox experiment, and displays the availability
of the checksum-verified temporal report. It stores the synthetic runs and
experiment in the connected local database.

1. Open Runs and inspect the two synthetic replays. The timeline shows the
   stored observations, score status, and fixture outcome.
2. Open Replay Lab and play or step through the failing fixture. Inspect the
   evidence panel. New OOD scores identify whether the embedding distance
   or missing-feature cutoff triggered the abstention.
3. Open Sandbox Lab and view the paired experiment. Open Experiments to
   inspect the evaluation report and its sample limitations.

## Phase 8: isolated synthetic recovery experiments

The dependency-light simulator runs only fictional in-memory inventory/order
tasks. Its fixed tool allowlist includes order lookup, item listing, policy
lookup, reservation/cancellation, simulated shipping updates, status checks,
and task completion. Task seeds and injected-fault schedules are shared
between isolated arm copies; each episode is capped at 20 tool calls. The
scripted agent receives only the task request and tool results. An independent
evaluator checks final simulated state.

- **Bounded policies:** control, shadow, and heuristic arms are available. The
  optional learned arm runs only when a runtime scorer is configured.
  Automatic retry is limited to explicitly allowlisted reads; failed writes
  stop rather than retry. The default budget is two interventions per run with
  a three-step cooldown. Decision audits include recommendations, reasons,
  model version/score/status and OOD state when available, and applied action.
- **Paired report:** run 200 matched scenarios by default using
  `make sandbox-experiment`, or customize it with:

  ```bash
  uv run --locked python -m agentguard sandbox experiment \
    --runs 200 --seed 42 \
    --output data/processed/sandbox-experiment.json
  ```

  The command writes a JSON report and SHA-256 manifest. Reports include
  paired success differences, bootstrap intervals, recovery among control
  failures, harmed control successes, interventions, false stops, and per-run
  audit details. Cost, provider tokens, and external-agent latency are not
  measured. Outputs are synthetic simulator evidence only, not public-data
  benchmark results.
- **Dashboard Sandbox Lab:** set task count, seed, and injected-fault rate,
  launch the local paired experiment, and inspect persisted arm summaries and
  paired differences. API requests are capped at 200 tasks and overlapping
  requests within one API process are rejected. The dashboard runs the learned
  arm only when the API was started with a scorer; its summary includes usable
  score, abstention, OOD, and model-version counts.
- **Learned arm:** the API can load verified model and feature artifacts with
  `--model-dir` and `--features-dir` (see the serve example above). If no scorer
  is configured, the arm is reported as unavailable; no heuristic is
  substituted. Runtime abstention/OOD also prevents a model-driven action. The
  sandbox CLI accepts the same artifact flags for direct runs:

  ```bash
  uv run --locked python -m agentguard sandbox experiment \
    --runs 200 --seed 42 \
    --output data/processed/sandbox-experiment-learned.json \
    --model-dir data/processed/baselines \
    --features-dir data/processed/features
  ```

  In the recorded 200-task run, the loaded logistic model produced 564 usable
  scores and no abstentions/OOD, but issued no recovery recommendations. The
  learned arm matched control at 130/200 successes (paired difference 0.00,
  95% bootstrap interval [0.00, 0.00]); this is a synthetic diagnostic, not
  evidence of real-agent effectiveness.

The simulator has no real accounts, external network, or external tool
execution. Its data is not used as public-trace evidence or training data.
Research outputs include feature and sequence ablations, calibration,
deployment profiles, and JSON/CSV sandbox exports. Open work includes
representative cross-framework evaluation, broader deployment validation,
and remote CI on the release candidate. [Research report](docs/RESEARCH_REPORT.md)

The runtime monitoring endpoints remain observational; the sandbox experiment
endpoint runs only the local synthetic simulator. The dashboard never connects
these simulated interventions to a live agent or external tool.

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
synthetic check, `make lint` checks Ruff, `make serve` starts a local API
without loading a model, and `make sandbox-experiment` runs the isolated
200-task synthetic experiment. `make sandbox-export` additionally writes a
task-level CSV export. `make profile-runtime` measures local artifact loading
and synthetic per-score latency and writes a checksummed JSON report.
`make profile-api` starts an ephemeral loopback API and measures health,
run-plus-event, event HTTP, and server-side score latency with a checksummed JSON
report. It explicitly reports missing-model or abstaining outcomes.
`make profile-repeat` repeats the runtime and API profiles three times and
writes a second-level checksummed aggregate report for observed variation.
`make profile-preprocessing` measures verified-schema prefix transformation
and dense-vector construction and writes a checksummed JSON report.
`make data-import` explicitly starts the
network-backed public-data import. For scoring, pass the trained artifact
directories as shown above; no command substitutes a heuristic for a missing
model. Frontend targets are documented in the Phase 7 section.

## Local Docker deployment

The Compose stack publishes the API and dashboard on host loopback. Generate
a local bearer token before starting the stack:

```bash
export AGENTGUARD_API_TOKEN="$(openssl rand -hex 32)"
docker compose up --build
```

- Dashboard: `http://127.0.0.1:8080`
- API: `http://127.0.0.1:8000`
- Live health: `http://127.0.0.1:8000/health/live`
- SQLite runtime data: persisted in the `agentguard-data` named volume

Direct API requests require the bearer token except for liveness. The
dashboard proxy supplies the token for browser requests.

Stop and remove containers with `docker compose down`. The API starts without
a runtime model and reports availability explicitly. Adding model artifacts
uses the optional `docker-compose.model.yml` overlay to mount verified,
checksummed model and feature directories read-only.

Release procedures are documented in [Reproducibility](docs/REPRODUCIBILITY.md)
and [Local deployment](docs/DEPLOYMENT.md). The
[research report](docs/RESEARCH_REPORT.md) records the exploratory results
and remaining evaluation limits.


## Push this checkout to GitHub

The existing `origin` points to
[`shivamkansara18/AgentGuard`](https://github.com/shivamkansara18/AgentGuard).
From the project root, verify the remote and review the working changes.

```bash
git branch --show-current
git remote -v
git status --short
git diff --check
```

Stage the project files, then inspect what will be committed. The ignore
rules cover local credentials, SQLite files, generated data, model
artifacts, and installed dependencies. Check the staged list for anything
you did not intend to publish.

```bash
git add -A
git diff --cached --stat
git diff --cached --name-only
```

Once the staged list looks right, commit and push from the current `main`
branch. Sign in with an account that has write access if Git prompts you.

```bash
git commit -m "Complete AgentGuard local release candidate"
git push -u origin main
```

After pushing, open the repository's **Actions** tab to verify the Python
matrix and dashboard browser checks. If the push is rejected because the
remote moved, fetch and review the incoming commits before retrying.
