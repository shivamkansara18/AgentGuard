# Implementation status

## Current milestone

**Phase 8 — synthetic evaluation gate met; Phase 9 remains open.** Phases 1–7
passed their gates using a 500-trace observation-only sample
and repository-disjoint splits. The sample is not a representative benchmark.
Phase 8 now has a deterministic fictional simulator, paired experiment API,
and dashboard controls. The API passes its configured scorer to the optional
learned arm and reports usable score, abstention, OOD, and model-version counts.
The loaded baseline was evaluated on 200 simulator tasks: it produced usable
scores but no recovery recommendations, matching control. This is synthetic
diagnostic evidence only.

## Phase 0 record

- Created project metadata, contributor guidance, phase plan, CI workflow,
  canonical trace schema, redaction helper, and `uv.lock`.
- Installed and tested with Python 3.11.18 and 3.14.7.
- `uv lock --check`, locked installs, Ruff check/format, and offline smoke:
  passed.
- Historical Phase 6 validation passed 55 tests with training and temporal
  extras. Current Python 3.11.18 validation passed 78 tests and skipped 2
  optional temporal tests; the earlier simulator-only suite passed on Python
  3.14.7.
- GitHub Actions workflow is configured but has not been remotely executed.

## Phase 1 record

- Pinned Nebius SWE-agent trajectories revision
  `68195a1450865274106246d0d0296a1d6807b88e` and SWE-bench Extra metadata
  revision `11dcbfb30e19552df2a2f8030bd764adc95c92a5`. Both source licenses
  and the per-repository allowlist are documented in
  [docs/data-sources.md](docs/data-sources.md).
- The full importer scanned 80,036 rows and produced a deterministic
  500-trace reservoir sample (403 failures, 97 successes). There were 77,310
  license-eligible rows: 64,492 failures and 12,818 successes.
- The sample has 448 tasks, 297 repositories, and 12,000 environment
  observations. Model-authored `ai`/`system` content, patches, and evaluation
  logs are excluded; action telemetry is not available from this mixed-format
  source.
- Rejections total 2,726 and their detailed rows match the reason counts:
  1,896 missing license mappings, 511 non-allowlisted licenses, 107 traces
  without observations, and 212 exact duplicates.
- Verified the sample and rejection-report SHA-256 values against the import
  manifest. All 500 sample source indices are unique and within the pinned
  source row range; all sample repository licenses are allowlisted; all events
  are environment observations.
- Materialized repository-disjoint splits with seed 42. Train: 346
  (67 success, 279 failure); validation: 54 (10, 44); calibration: 50 (10,
  40); test: 50 (10, 40). All 500 traces are accounted for, with no repository,
  task, or run-ID overlap. Split hashes and the input hash are recorded.
- The generated sample, rejection report, and split files live under ignored
  `data/processed/`; rerun the documented commands to reproduce them.

## Phase 1 limitations

- The 500-row sample and its test split are pipeline-validation artifacts, not
  a representative or frozen research benchmark.
- Exact trace deduplication is implemented; near-duplicate task text and
  repository aliases are not handled yet.
- NVIDIA Open-SWE-Traces remains unimported: its row viewer exceeded the
  service scan limit, so record-level schema, licenses, and safe action
  extraction remain unverified.
- Import runtime and peak memory have not been formally profiled. Do not
  increase sample size until resource use is measured.
- The sample is observation-only. Cross-framework/action-observation coverage
  remains an open data limitation.

## Phase 2 record

- Added an incremental builder with 12 behavioral numeric fields, three
  semantic similarities, and three truncation indicators. Each row also keeps
  task/action/observation embeddings as separate 384-dimensional vectors;
  run/event IDs remain provenance, not model inputs.
- Pinned `sentence-transformers/all-MiniLM-L6-v2` to revision
  `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (Apache-2.0) and optional
  `sentence-transformers==6.3.0`. Tokenizer-aware chunks use the model's
  256-token limit, at most four chunks per field, normalized chunk vectors,
  mean pooling, and final L2 normalization.
- Added a redaction-before-hashing, content-addressed in-memory LRU cache,
  bounded to 4,096 entries by default. Offline trace processing batches cache
  misses for encoder throughput; online `PrefixStream` still encodes one
  incoming event at a time.
- Added offline outcome labels separately from model inputs. Unknown outcomes
  receive a false label mask; known run labels are weighted by inverse prefix
  count.
- Added canonical `event_kind` and normalized `tool_family` categories.
  `FeaturePreprocessor` fits categorical vocabularies and median/IQR numeric
  scaling on training prefixes only, applies `log1p` to count/length features,
  and preserves explicit missing-value masks.
- Added `agentguard data features`: it verifies the split hashes and group
  integrity, fits preprocessing from train only, and writes deterministic
  gzip JSONL feature rows with separate inputs/provenance/targets, a versioned
  feature schema, and a checksummed artifact manifest. The CLI uses the pinned
  local MiniLM encoder; unit tests exercise the pipeline with a deterministic
  test encoder.
- Tests cover batch/stream parity, future-event invariance, missing-value
  masks, repeat/error features, label masking, out-of-order events, cache
  redaction, LRU eviction, and batch de-duplication.
- Tested real pinned-model inference on Python 3.11.18 and 3.14.7, including
  384-dimensional normalized vectors and long-input truncation.
- Ran semantic feature generation over all 500 imported traces: 12,000
  prefixes in 146.30 seconds on CPU after model load; 2,824 observations were
  marked truncated. The 4,096-entry cache remained bounded. This is a local
  pipeline smoke, not a model-quality or deployment benchmark.
- Materialized real-sample artifacts under ignored
  `data/processed/features/` using the pinned CPU encoder. The four splits
  contain 7,783 train, 1,385 validation, 1,330 calibration, and 1,502 test
  prefixes (12,000 total). Verified source split hashes, group disjointness,
  feature-schema and output checksums, every row's event/run provenance,
  outcome masks, category/numeric shapes, and embedding dimensions. The
  per-prefix target counts are recorded in the feature manifest.
- Synthetic pipeline tests verify train-only schema fitting, deterministic
  output, separate masked targets, and rejection of modified split files.

## Phase 3 record

- Added the optional `training` extra with pinned scikit-learn 1.9.1 and joblib
  1.6.0. Added a strict artifact loader that verifies source/feature hashes,
  split disjointness, event provenance, labels, masks, category IDs, and input
  dimensions before training.
- Added four primary baselines: train-only empirical failure prior, fixed
  observable-signal heuristic, run-weighted logistic regression, and
  run-weighted histogram gradient boosting. Added a logistic prefix-length-only
  control to expose duration confounding.
- Learned models fit only on labeled, nonterminal training prefixes. Prefixes
  are reweighted so each run contributes equal total weight. The heuristic
  threshold is selected on validation by run-weighted F1; learned model
  thresholds were fixed at 0.5 at the Phase 3 gate. Phase 5 now uses the
  separate calibration split only for post-fit calibration and policy
  selection; test outcomes do not influence training or policy selection.
- Reports include average precision, ROC-AUC, Brier score, precision/recall/F1,
  confusion matrices, 25%/50%/75% relative checkpoints, and 1,000-resample
  repository-cluster percentile intervals. A run-level shuffled-label logistic
  sanity check is also reported. Configs, model artifacts, predictions,
  checksums, and dependency versions are persisted under ignored
  `data/processed/baselines/`.
- Trained and evaluated on the real available split: 346 train traces, 54
  validation traces, and 50 test traces. The test contains 1,452 labeled
  nonterminal prefixes but only **7 independent repository groups** (10
  successful and 40 failed runs; run-weighted failure prevalence 0.80).
- Test results (run-weighted, uncalibrated): empirical prior AP 0.8000 /
  AUROC 0.5000; fixed heuristic AP 0.8618 / AUROC 0.6297; length-only AP
  0.8654 / AUROC 0.5943; logistic AP 0.9557 / AUROC 0.8483; histogram tree
  AP 0.9462 / AUROC 0.8335. Logistic AP's repository-bootstrap 95% interval
  is 0.6018–0.9816; the interval is broad and cluster count is very small.
  The shuffled-label run scored AP 0.7179 / AUROC 0.3538 on test. Treat all
  results as exploratory; they are not accuracy claims or evidence of
  generalization.
- The observation-only source has no recorded tool/action telemetry, so
  error/repetition signals are often missing. Length-only AP is above the
  empirical prior, indicating that duration/task characteristics deserve
  further controls. Phase 5 adds offline calibration; it is not integrated
  into a runtime service.

## Phase 4 record

- Added the opt-in `temporal` dependency extra with pinned PyTorch 2.15.0 and
  safetensors 0.8.0. Temporal training reuses the Phase 3 verified feature
  loader, run-weighted metric evaluator, and persisted validation/test
  prediction format.
- Added causal windows capped at 128 prefixes with a stride of 64. Each
  labeled nonterminal prefix is assigned exactly once as a training/evaluation
  target; past context may overlap between windows. Per-prefix loss weights
  sum to one per run. Terminal prefixes and calibration labels are excluded
  from neural-model fitting; the calibration split is consumed only by the
  separate Phase 5 post-fit stage.
- Added a unidirectional GRU and a two-block, four-head causal Transformer,
  both with 128 hidden units. The Transformer uses an upper-triangular causal
  attention mask and a padding key mask; both models mask padded outputs.
- Training uses AdamW, fixed seeds, deterministic PyTorch algorithms on CPU,
  gradient clipping, validation average-precision early stopping, and the
  best validation checkpoint. Test results are computed only after checkpoint
  selection. Tensor-only checkpoints use `safetensors`; configs, reports,
  predictions, source hashes, and output hashes are recorded under ignored
  `data/processed/temporal/`.
- Focused tests confirm window coverage/weighting, context bounds, causal
  invariance, padding invariance, and tiny-fixture GRU overfit. Repeating the
  full real-sample CPU run with seed 42 reproduced both checkpoint hashes and
  both compressed prediction hashes exactly.
- Real-sample run: 346 train traces, 54 validation traces, 50 test traces;
  the test has 1,452 labeled nonterminal prefixes but only **7 independent
  repository groups**. GRU selected epoch 10 and had test AP 0.9190, AUROC
  0.7839, and Brier 0.1230; its repository-bootstrap AP interval was
  0.5745–0.9868. The Transformer selected epoch 1 and had test AP 0.9118,
  AUROC 0.7412, and Brier 0.1496; its AP interval was 0.4214–0.9796.
- The Transformer predicted failure for every test prefix at the original
  fixed 0.5 threshold. Phase 5 adds separate thresholds; this small-sample
  result remains exploratory and is not a benchmark or generalization claim.

## Phase 5 record

- The verified feature loader now includes the dedicated calibration split
  while preserving source checksums, lineage, and repository/task
  disjointness. Baseline and temporal model fitting and checkpoint selection
  continue to use train and validation only; test labels are never used for
  fitting or policy selection.
- Added scalar temperature scaling on calibration probability log-odds,
  run-weighted false-alarm-constrained warning/review threshold selection,
  10-bin run-weighted ECE and Brier diagnostics, and held-out reliability
  plots/data. Warning and review targets are 10% and 5% weighted false-alarm
  rates on successful calibration runs. Thresholds, achieved calibration
  tradeoffs, raw-vs-scaled test metrics, and test-only repository-bootstrap
  intervals are recorded per model.
- Added a train-standardized embedding-distance OOD detector and explicit
  missing-feature-rate screen; their cutoffs are fit on validation only.
  OOD outputs abstain with unknown prediction; high-risk OOD may recommend
  human review. Reports include OOD rates, risk-coverage/selective-error
  curves, fixed calibration thresholds, and deterministic observable reason
  evidence linked to the current event ID. `INVALID_ARGUMENT` is explicitly
  unavailable because the source has no reliable structured signal.
- Added fail-closed policy behavior for missing model, invalid schema,
  insufficient context, missing score, and OOD; no heuristic fallback is
  used. Added tests for temperature scaling, threshold false-alarm constraints,
  OOD abstention, unavailable model handling, event-linked reason evidence,
  artifact generation, and calibration integration.
- Isotonic calibration was not attempted: the calibration split contains
  only 10 independent repository groups, below the predeclared minimum of 20
  independent groups per class. Ensemble disagreement is unavailable because
  only single-seed models were trained.
- The real split has 1,280 nonterminal calibration prefixes across 50 traces
  and only 10 repository groups. Class-specific support is 9 failure groups
  and 7 success groups (groups may contain runs of both classes); the
  held-out test has 1,452 prefixes across 50 traces and 7 groups. Calibration
  changed the logistic model Brier score
  from 0.1336 to 0.1328 but ECE from 0.0885 to 0.0945; GRU Brier/ECE worsened
  from 0.1230/0.0747 to 0.1489/0.1711. Transformer Brier/ECE modestly improved
  from 0.1496/0.0699 to 0.1451/0.0637. Calibration is therefore not uniformly
  beneficial and is not established as reliable on this small sample.
- Outputs are persisted under ignored `data/processed/baselines/` and
  `data/processed/temporal/`, including calibration/test prediction files,
  OOD detector parameters, report metrics, SVG reliability plots, and
  checksummed manifests.
- Commands run: `uv run --locked --extra training --extra temporal agentguard
  train baselines --splits-dir data/processed/splits --features-dir
  data/processed/features --output-dir data/processed/baselines --seed 42
  --bootstrap-resamples 1000`; `uv run --locked --extra training --extra
  temporal agentguard train temporal --splits-dir data/processed/splits
  --features-dir data/processed/features --output-dir
  data/processed/temporal --seed 42 --device cpu --epochs 30 --patience 5
  --batch-size 16`.
- Regenerated both reports and prediction artifacts after the final calibration
  changes. Verified report, prediction, reliability-plot, OOD, and model
  artifact hashes against both manifests; calibration/test prediction files
  contain 1,280/1,452 rows, respectively. Test-label independence is covered
  by changing test labels and asserting calibration temperatures and policy
  thresholds are unchanged.
- Final validation: `make test` passed with 2 optional temporal tests skipped;
  `uv run --locked --extra training --extra temporal python -m unittest
  discover -s tests -v` passed all 55 tests; `make smoke`, Ruff check/format,
  and `uv lock --check` passed. Pylance returned no diagnostics for the six
  checked Python files.

## Phase 6 record

- Added the FastAPI run/event/finalization, run/event/score read, model,
  readiness, experiment, SSE, and synthetic replay endpoints. Replay fixtures
  are marked synthetic and contain no outcomes; SSE resumes from
  `Last-Event-ID`.
- Added SQLite WAL persistence for ordered events, scores, model versions,
  separate evaluator-supplied outcomes, and replay state. Restart persistence
  and migration from the earlier replay table schema are tested. Replay status
  requests no longer load the full fixture event array on every poll.
- Added a runtime scorer that verifies manifest hashes and loads the
  logistic-regression coefficients from JSON; it does not deserialize
  training-only joblib artifacts. Calibration, OOD abstention, evidence, and
  unavailable-model behavior are persisted through the API. A real-artifact
  integration check loaded the regenerated baseline model, accepted an event,
  and returned a versioned prediction; the prediction correctly abstained
  because the optional embedding encoder was not loaded.
- Added synchronous and async SDK clients, idempotent retry identity across
  both internal retries and a later caller retry, and opt-in redacted
  fail-open JSONL logging. The client stays offline after transport loss,
  continues logging locally, and blocks finalization until logged events are
  reconciled; there is no automatic offline-log uploader.
- Extended credential redaction to cover `token=...` values after the offline
  log test exposed that uncovered form. The API defaults to localhost and
  requires `AGENTGUARD_API_TOKEN` for non-local binding.
- Regenerated `data/processed/baselines/` with the JSON runtime artifact using
  `uv run --locked --extra training --extra temporal agentguard train
  baselines --splits-dir data/processed/splits --features-dir
  data/processed/features --output-dir data/processed/baselines --seed 42
  --bootstrap-resamples 1000`. The test metrics remained exploratory (logistic
  AP 0.9557, calibrated Brier 0.1328, ECE 0.0945; only 7 test repository
  groups). These values are not benchmark claims.
- Updated the README and Makefile with API/SDK usage, explicit offline limits,
  and API-enabled tests/lint/serve commands. At that Phase 6 checkpoint, the
  dashboard, sandbox recovery, p95 profiling, and user-facing UI were still
  future phases.
- The Phase 6 code changes were validated on the available Python 3.14
  environment. They have not been independently re-run on Python 3.11.
- Final validation: `make test` passed all 67 tests; `make smoke` passed with a
  synthetic-only fixture; `make lint` passed Ruff check and formatting; and
  `uv lock --check` passed. The focused API suite passed all 7 tests. Pylance
  reported no diagnostics in the modified production modules or SDK tests;
  it reports only the two intentionally unused `FixtureScorer` protocol
  parameters in `tests/test_api.py`.

## Phase 7 record

- Added persisted-run dashboard summary metrics with explicit denominators:
  success rate uses only finalized success/failure outcomes, alert rate uses
  scored runs, and unavailable scores are counted separately. Unknown outcomes
  do not inflate the labeled-run denominator. Added filtered run search and
  time/domain/model filters.
- Added a temporal-report API that verifies the report checksum against its
  manifest and returns a compact summary. Invalid or missing reports remain
  explicit unavailable/error states; the UI labels the 50-trace, 7-repository
  report as exploratory, not benchmark evidence.
- Added one-event replay stepping and a local React/TypeScript/Vite dashboard
  with overview, run explorer, stored event/score detail, calibrated-risk
  timeline, live score stream, synthetic replay controls, evaluation report,
  and an explicit Phase 8 sandbox-unavailable state. Replay fixtures are
  synthetic and text-only; the dashboard never executes their contents.
- Added responsive mobile layouts and labeled navigation controls, empty and
  API-error states, plus Playwright coverage for metrics and denominators,
  search, run details/outcomes, verified and missing reports, API failure,
  replay pause/step/seek/speed controls, and mobile overflow.
- The UI end-to-end tests use controlled API responses; API storage, report
  verification, replay stepping, and metrics are independently covered by
  Python API tests. Production static hosting is not configured.
- Validation used Python 3.14.7; Phase 7 changes have not been independently
  re-run on Python 3.11.
- Final validation: `make test` passed all 70 tests; `make smoke` passed on the
  synthetic fixture; `make lint` and `uv lock --check` passed. The focused API
  suite passed all 10 tests. `npm ci --prefix frontend` completed with zero
  reported vulnerabilities; npm did not approve the optional `fsevents`
  install script. `npm ls --depth=0` passed. `make dashboard-build
  dashboard-lint dashboard-test` passed, including all 6 browser tests.

## Phase 8 record

- Added a deterministic in-memory fictional order simulator with fixed
  allowlisted tools, explicit confirmation checks for simulated writes,
  independent final-state evaluation, seeded faults, and a 20-call episode
  budget. Synthetic task families cover locating an order, reserving an item,
  changing shipping, canceling a reservation, and lookup/status/update.
- Added isolated control, shadow, heuristic, and optional learned arms. The
  heuristic can retry only allowlisted transient reads; failed writes are not
  retried. Policy actions are budgeted and audited. The learned arm requires a
  configured `RuntimeScorer`; missing or abstaining/OOD scores are never
  replaced by a heuristic.
- Added paired task-level success comparisons, control-failure recovery,
  harmed-success and false-stop counts, deterministic paired-bootstrap
  intervals, a JSON report, and SHA-256 manifest. The CLI writes generated
  reports under ignored `data/processed/`.
- Added a strict local API endpoint capped at 200 tasks, one active experiment
  at a time, and SQLite persistence in the existing experiments table. The
  API forwards its configured scorer to the learned arm. The dashboard can
  launch bounded experiments and displays stored summaries, paired intervals,
  model-score coverage, abstentions, OOD counts, and explicit unavailability
  when no scorer is configured.
- Connected the API's configured scorer to dashboard-triggered experiments.
  Every learned-arm audit records score status and OOD state; summaries report
  usable score, abstention, OOD, and model-version counts. Tests cover loaded
  and missing scorers, abstentions, OOD, and dashboard display.
- `make sandbox-experiment` ran 200 matched scenarios across control, shadow,
  and heuristic arms. Control and shadow each succeeded on 130/200 tasks
  (0.65); heuristic succeeded on 178/200 (0.89), with paired difference 0.24
  and 1,000-resample 95% bootstrap interval [0.185, 0.295]. It recovered 48 of
  70 control failures and harmed 0 control successes. These results describe
  only the deterministic synthetic simulator; they are not public-data,
  learned-model, or real-agent evidence. The learned arm was recorded
  unavailable because no model/feature artifacts were supplied.
- Ran a second 200-task paired experiment using the hash-verified
  `logistic_regression@da56630fa069cfa3` runtime artifact. It scored 564
  prefixes with zero abstentions/OOD, issued only `CONTINUE` recommendations,
  and applied no interventions. Success was 130/200, equal to control; paired
  difference was 0.00 with 95% interval [0.00, 0.00], recovering 0/70 control
  failures and harming 0 control successes. Audit checks found no unsafe retry.
  The checksummed report is `data/processed/sandbox-experiment-learned.json`;
  this is synthetic-only evidence and shows no learned recovery benefit.
- Current validation on Python 3.11.18: `make test` passed 78 and skipped 2
  optional temporal tests; `make smoke`, `make lint`, and `git diff --check`
  passed. Frontend build and lint passed, and Playwright passed all 8 browser
  tests.
- `make sandbox-export` generated a 200-task JSON report, SHA-256 manifest,
  and task-level CSV with the learned arm explicitly unavailable because no
  scorer was supplied.
- `make profile-runtime` generated a checksummed synthetic runtime profile on
  macOS arm64/Python 3.11.18. Artifact loading measured 8.891 ms; 100 scorer
  iterations measured 0.474 ms median, 0.714 ms p95, and 1993.281 scores/sec
  in process. This profile excludes API/network overhead and the optional
  embedding encoder, and is not a deployment benchmark.
- `make profile-api` ran 100 loopback event-ingestion iterations with the
  verified logistic runtime model. Uvicorn startup measured 25.243 ms; health
  median/p95 was 0.545/0.714 ms; event HTTP median/p95 was 3.428/9.030 ms;
  server-side score median/p95 was 0.536/1.013 ms; run-plus-event median/p95
  was 5.419/13.529 ms. All 100 synthetic events abstained, so these timings
  do not demonstrate predictive availability or generalization.
- `make profile-repeat` ran three repeats of 100 runtime iterations and 100
  loopback API iterations. Runtime medians ranged 0.452–0.545 ms; runtime p95
  ranged 0.504–0.722 ms. API event HTTP medians ranged 3.125–3.175 ms, and
  API health medians ranged 0.524–0.576 ms. The aggregate report is
  checksummed and explicitly synthetic-only.
- `make profile-preprocessing` measured 100 synthetic prefix transformations
  against the verified feature schema. Median/p95 was 0.047/0.092 ms and the
  resulting model vector was 1,196 values. It excludes the optional embedding
  encoder, public-data batch I/O, and API transport.
- Added Dockerfiles and loopback-bound Docker Compose packaging for the API
  and static dashboard. The API has a live healthcheck, the dashboard has a
  live nginx healthcheck, and SQLite runtime data persists in a named volume.
- Docker Compose configuration resolved successfully. A live image build/start
  remains blocked because the Docker daemon is unavailable in the current
  environment; no deployment result is claimed.
- Phase 8's synthetic evaluation gate is met. Real-agent effectiveness,
  representative cross-framework data, broader ablations, and deployment
  evaluation remain open for Phase 9.
- Phase 9 foundation: added a task-level CSV export beside the checksummed
  sandbox JSON report, plus honest data and model cards documenting sources,
  splits, limitations, runtime artifacts, and the synthetic learned-arm result.
  Added preprocessing profiling and release guides. Cross-framework evaluation
  and live container/deployment benchmarking remain open.

## Phase 9 feature ablation

- Ran `OPENBLAS_NUM_THREADS=1 .venv/bin/python -m agentguard train ablations
  --splits-dir data/processed/splits --features-dir data/processed/features
  --output-dir data/processed/ablations` on Python 3.11.18. The command fit
  eight fixed logistic variants and ran 1,000 grouped bootstrap resamples
  per variant for test intervals.
- The seven-repository exploratory test partition yielded ROC AUC of 0.848
  fused, 0.862 semantic-only, 0.602 behavioral-only, and 0.668 with embeddings
  removed.
- Verified report SHA-256 against its manifest. Reran the command with a
  temporary output directory and compared both JSON artifacts byte-for-byte
  with `cmp`.
- `make test` passed 82 tests with 2 optional temporal skips.
  `make smoke`, `make lint`, and `git diff --check` passed.
  `docker info` could not connect to the Docker daemon.

## Phase 9 temporal context ablation

- Ran `python -m agentguard train temporal` in the locked Python 3.11.18
  temporal environment for context caps 32, 64, and 128. All runs used
  stride 16, CPU, seed 42, the unchanged artifact splits, and validation-only
  checkpoint selection. Outputs are under `data/processed/context-ablations/`.
- Verified all 12 artifact hashes per manifest, matching source hashes,
  identical sets of 1,452 scored nonterminal test prefixes, and observed
  test windows reaching each configured cap.
- Raw run-weighted test average precision on seven repositories:

  | Context cap | GRU | Causal Transformer |
  |---|---:|---:|
  | 32 | 0.9548 | 0.9254 |
  | 64 | 0.9566 | 0.9198 |
  | 128 | 0.9534 | 0.9270 |

  The sweep uses one seed and the existing observation-only pipeline sample.
  The Transformer position table varies in size with the context cap.
- `make test` passed 83 tests with 2 optional temporal skips. Running
  `python -m unittest discover -s tests -p test_temporal.py -v` with the
  temporal extra passed all 5 focused tests. Smoke, lint, and diff checks passed.

## Phase 9 shuffled-history ablation

- Ran `agentguard train temporal --max-context 64 --stride 16 --shuffle-history`
  with the pinned split and feature artifacts on CPU, seed 42, and Python
  3.11.18. The ordered 64-prefix run used the same inputs and training settings.
- Audited all window targets and their histories for all four splits. The
  shuffle changed history order for 811 of 1,452 test targets. Every shuffled
  row preceded all targets in its window. Verified the 12 artifact checksums
  in each temporal manifest and identical test target IDs and weights.
- Raw run-weighted test average precision was 0.9566 ordered and 0.9503
  shuffled for GRU, and 0.9198 in both cases to four decimals for the causal
  Transformer. The per-prefix fused logistic reference scored 0.9557.
  These are single-seed comparisons on seven repositories.
- `make test` passed 84 tests with two optional temporal skips. All six
  focused temporal tests passed with the temporal extra. Smoke, lint, and
  diff checks passed.
- Ordered and shuffled reports are in `data/processed/context-ablations/`.
  See [reproduction instructions](docs/REPRODUCIBILITY.md).

## Phase 9 three-seed history replication

- Reran both temporal arms on CPU at seeds 42, 43, and 44 using Python
  3.11.18, context cap 64, and stride 16. The summarizer verified the six
  manifests, matching source hashes and fixed training settings, and
  identical IDs and weights for all 1,452 test targets.
- The mean ordered-minus-shuffled test average precision was +0.001393
  for GRU (sample SD 0.004208) and +0.000196 for the causal Transformer
  (sample SD 0.000229). The GRU's positive difference at seed 42 reversed
  at seeds 43 and 44. The comparisons reuse the same seven test
  repositories.
- Ran `python3 scripts/summarize_history_replication.py
  data/processed/history-replication` twice. The JSON summaries matched
  byte-for-byte. The report is
  `data/processed/history-replication/summary.json`, SHA-256
  `81da1ab08365355411353b53008167651983d9bc09feba133dd4168a748281b6`.
  The checksum verifier rejected a modified fixture artifact.
- `make test` passed 84 tests with two optional temporal skips. Smoke,
  lint, standalone script lint/format, and diff checks passed.

## Phase 9 clean-checkout and container verification

- Created a temporary local clone and applied the working source changes.
  The checkout started without generated data, Python virtual environments,
  or frontend dependencies. Installed with `uv sync --locked --extra api`
  for Python 3.11.18 and 3.14.7, then ran `make test smoke lint` offline.
  Each environment passed 84 tests with two optional temporal skips.
- Ran `npm ci`, `make dashboard-build dashboard-lint`, and
  `make dashboard-test` in the temporary checkout. The build and lint
  passed, and Playwright passed all eight tests.
- Ran `docker compose config --quiet` and `docker compose up --build --wait`
  with Docker Desktop Engine 29.7.2 and an isolated Compose project. The API
  build used the lockfile. Both services were healthy. Direct API liveness
  and proxied liveness worked, a direct protected request returned HTTP 401,
  and the same route succeeded through the dashboard. A run created through
  the dashboard proxy remained retrievable after `docker compose restart api`.
  Removed the temporary containers and volume.
- This verification used the default model-free stack and did not benchmark
  deployment or reproduce the public-data training pipeline. The GitHub
  workflow now runs the same locked Make targets. Remote CI is unverified.

## Phase 9 model-backed Compose profile

- Started the model overlay with read-only artifacts and authenticated
  readiness. Ran `.venv/bin/python scripts/profile_compose.py` on macOS
  arm64 using Docker Desktop and the hash-verified
  `logistic_regression@da56630fa069cfa3` scorer with the encoder disabled.
- Timed 100 fictional two-event runs at each concurrency after warmup.
  Verified all 600 persisted events and score statuses. Each batch had
  100 tool-call abstentions and 100 usable tool-result scores.

  | Concurrent runs | Event HTTP p50 (ms) | p95 (ms) | p99 (ms) | Events/s |
  |---:|---:|---:|---:|---:|
  | 1 | 3.60 | 7.49 | 11.38 | 179.2 |
  | 4 | 3.86 | 25.84 | 99.99 | 292.0 |
  | 16 | 7.35 | 134.14 | 267.23 | 354.7 |

- `docker stats --no-stream` recorded 50.59 MiB API memory after the
  workload. The runtime model JSON was 26,279 bytes. Memory is a snapshot,
  and timings cover a single local run with short synthetic prefixes.
- Wrote `data/processed/compose-profile.json`, the memory snapshot, and a
  SHA-256 manifest. Removed the temporary Compose containers and volume.
  `make test` passed 84 tests with two optional temporal skips. Smoke,
  lint, Compose config, and diff checks passed.

## Phase 9 encoder-enabled Compose profile

- Built and started the encoder overlay with the locked embedding extra and
  pinned MiniLM revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.
  Ran `scripts/profile_compose.py --include-unique-text --allow-all-abstain`
  on macOS arm64 through Docker Desktop with CPU encoding and one OpenMP
  thread per process. Verified 1,200 persisted events and score statuses.
- Each batch used 100 synthetic two-event runs. All 1,200 scores abstained;
  the timings cover the full encoder and classifier path for these inputs.

  | Concurrent runs | Repeated-text HTTP p95 (ms) | Unique-text HTTP p95 (ms) |
  |---:|---:|---:|
  | 1 | 11.60 | 22.12 |
  | 4 | 43.13 | 76.59 |
  | 16 | 182.42 | 405.77 |

- The first fixture's two event requests took 69.03 ms and 14.70 ms after
  readiness. The post-workload API memory snapshot was 700.8 MiB. The
  16-concurrent unique-text batch exceeded the proposed 250 ms p95 target
  on this host. Measurements are single-run and synthetic.
- Wrote `data/processed/compose-encoder-profile.json`, memory snapshot,
  and SHA-256 manifest. Removed the temporary containers and volume.
  `make test` passed 84 tests with two optional temporal skips. Smoke,
  lint, Compose config, and diff checks passed.

## Phase 9 held-out observation serving profile

- Ran `.venv/bin/python scripts/profile_observation_sample.py --concurrency N
  --event-cap 16` for N = 1, 4, and 16 against the CPU MiniLM Compose stack.
  Restarted the API between passes. The script verified source revisions,
  licensing, and split lineage before replaying the observable prefixes of
  all 50 test traces from seven repository groups. It sent no outcome labels.
- Verified all 641 persisted events and scores per pass. The configured
  learned scorer abstained on every event at each concurrency.

  | Concurrent runs | Event HTTP p95 (ms) | Events/s |
  |---:|---:|---:|
  | 1 | 234.85 | 8.88 |
  | 4 | 904.39 | 9.31 |
  | 16 | 3,460.61 | 9.11 |

- The observation-only sample represents one framework. This workload
  measures local serving and abstention behavior. Reports and their
  checksum manifest are in `data/processed/observation-compose-profile/`.
  The temporary database volume and containers were removed.
- `make test` passed 84 tests with two optional temporal skips. Smoke,
  lint, and diff checks passed.

## Phase 9 runtime OOD parity

- Audited the 641-prefix observation workload against the checksum-verified
  baseline test predictions. Before the fix, offline accepted 579 prefixes
  and abstained on 62. Runtime abstained on all 641.
- Matched runtime mask-rate arithmetic to the offline float32 calculation.
  The stored validation cutoff was 0.5652173757553101. Double-precision
  arithmetic placed the equivalent runtime mask rate above that cutoff.
  Added a regression test covering all mask counts for the 23-column detector.
- Replayed the same prefixes through the cached CPU encoder container with
  the corrected source mounted read-only. Runtime accepted 579 prefixes and
  abstained on 62, with zero offline/runtime OOD disagreements. The model
  artifacts and thresholds were reused. The before and after reports and
  checksum manifest are under `data/processed/ood-parity/`.
- In the temporary checkout with the OOD patch applied, `make test`
  passed 85 tests with two optional temporal skips on both Python 3.11.18
  and 3.14.7. Smoke, lint, and diff checks passed.
- `git ls-remote origin HEAD` returned the initial commit, `989a2be`.
  Remote CI for the current working tree remains unverified. The NVIDIA
  dataset card still reports a viewer scan-limit error on the inspected
  v2.0 Claude Code split. It was not imported or evaluated.

## Phase 9 research reproduction and compatibility

- Repeated split generation, CPU MiniLM features, baseline training, and
  temporal training from the same retained normalized input at seed 42.
  Python 3.11.18 and the locked dependencies produced byte-identical hashes
  for all 43 files across the clean checkout and the second output tree.
  Earlier archived split files omit the null `call_id` field. The newer
  and archived model scores also differ. The earlier artifacts remain in place.
  The audit is `data/processed/research-reproduction.json`.
- Re-streamed both pinned Nebius sources with `agentguard data import
  --source nebius --limit 500 --seed 42`. The scan inspected 80,036 rows and
  selected the same 500 traces. The rejection report matched byte-for-byte.
  Applying the current redactor to the retained sample accounted for all
  3 changed task texts and 197 changed observations in the fresh import.
  Ran split generation, MiniLM features, both training suites, and calibration
  from the freshly imported file. Exported and verified all 45 artifacts under
  `data/processed/research-from-raw/`. The baseline logistic, GRU, and causal
  Transformer had raw test AP of 0.9559, 0.9590, and 0.9117 respectively.
  These remain exploratory results on the same seven repository groups.
- Downloaded four bounded NVIDIA Parquet shards at revision
  `4fa4c2ae9afc6b397bc50391d43450c79993c138` and verified the published
  shard checksums. Inspected 993 records. The synthetic compatibility
  profiler checked repository licenses, excluded overlaps with the internal
  model splits, and selected 64 repository-disjoint traces before scoring.
  At prefix 8, usable scores by framework were OpenHands 16/16, Claude Code
  0/16, mini-SWE-agent 4/16, and OpenCode 1/16. These convenience cohorts
  contain generated trajectories. The report and checksum manifest are in
  `data/processed/cross-framework-synthetic/`.
- Ran `scripts/evaluate_fixed_ensemble.py data/processed` on the retained
  matched prediction artifacts. The fixed ensemble had held-out AP 0.9554
  and ROC AUC 0.8515. Calibration-only temperature fitting changed its
  test Brier score from 0.1230 to 0.1238.
- `make test` passed 85 tests with two optional temporal skips. Smoke,
  lint, and diff checks passed.

## Phase 9 independent Verified pilot

- Inspected the pinned Verified task table and one GPT-5-mini trace inventory.
  Deterministically preselected 33 tasks across 12 repositories outside all
  internal splits. GitHub base-commit license checks admitted 15 tasks
  across seven repositories. Eighteen tasks were excluded because of a
  non-allowlisted or unresolved license or an unavailable license endpoint.
  Verified the accepted trace files against the publisher's Git blob hashes.
- Froze the cohort before running `scripts/evaluate_external_verified.py`
  with the existing verified runtime model and CPU MiniLM. The synthetic
  benchmark-generated executions had 6 failures and 9 successes. At prefix
  4 the scorer returned 1 usable score and 14 abstentions. A direct feature
  audit found all 14 were due to embedding distance exceeding the cutoff.
  Usable average precision was unavailable with one usable score.
- Repeated the command and verified that the cohort and report matched
  byte-for-byte with `cmp`. The checksummed outputs are under
  `data/processed/external-verified-pilot/`.
- Inspected one pinned multilingual Rust rollout shard and task table.
  The shard had 43 traces over seven nonoverlapping repositories and one
  resolved run. It was not evaluated.
- `make test` passed 85 tests with two optional skips. Smoke, lint, and
  diff checks passed.

## Exploratory logistic model improvement

- Ran `OPENBLAS_NUM_THREADS=1 .venv/bin/python
  scripts/evaluate_logistic_improvements.py data/processed/research-from-raw`.
  Fit eight logistic candidates on train and selected cutoffs and the candidate
  by validation balanced accuracy. Evaluated the existing seven-repository
  test partition after selection.
- The original logistic model at its validation cutoff of 0.7175 reached
  84.11% run-weighted accuracy, 63.83% balanced accuracy, and 97.64% failure
  recall. At the fixed 0.50 cutoff the scores were 80.15%, 50.38%, and 100.00%.
- The selected refit used C=10 and equal run weights. Test AP and ROC AUC
  rose to 0.9619 and 0.8661, from 0.9559 and 0.8489. Its validation cutoff
  predicted failure for every test prefix, yielding 80.00% accuracy and
  50.00% balanced accuracy. The report is
  `data/processed/logistic-improvement.json`. This is an offline diagnostic
  on the previously inspected test split.

## Temporal cutoff and external coverage audit

- Ran `scripts/evaluate_temporal_cutoffs.py data/processed/research-from-raw`
  on checksum-verified validation and test scores. The two candidate
  cutoffs were selected on validation using accuracy and balanced accuracy.
  At the fixed 0.50 cutoff, GRU test accuracy was 86.45%. Both validation
  cutoffs reduced it to the 80.00% always-failure baseline. The causal
  Transformer improved from 80.00% to 82.36% at its validation balanced
  accuracy cutoff, with 98.22% failure recall and 18.91% specificity.
  This was an exploratory comparison on seven test repositories.
- Reran `scripts/evaluate_external_verified.py` on the frozen Verified pilot
  using scorer-emitted OOD causes. It returned one usable decision and
  14 abstentions. All 14 exceeded the embedding-distance cutoff. The
  regenerated cohort matched the original byte-for-byte. Reports are in
  `data/processed/temporal-cutoffs.json` and
  `data/processed/external-verified-ood-audit/`.
- `make test` passed 85 tests with two optional skips. Smoke, lint, and
  diff checks passed.

## Phase 9 runnable demo and abstention evidence

- Added `make demo` and a two-minute dashboard walkthrough. Ran the final
  `.venv/bin/python scripts/demo.py --port 49198` against a temporary
  authenticated loopback API with the verified logistic artifact.
- Verified two synthetic replays and their persisted scores, one success
  and one failure outcome recorded after replay, a 12-task paired sandbox
  experiment, and the checksum-verified temporal report. Both replays used
  the same outcome-free task text.
- Added embedding-distance and missing-feature OOD triggers to runtime
  observable reasons. Verified the new evidence in persisted demo scores.
  No policy thresholds were changed by the demo.
- `make test` passed 85 tests with two optional skips. Smoke, lint, and
  diff checks passed.

## Local release candidate verification

- Made a clean local checkout with the working source applied. Locked
  Python 3.11.18 and 3.14.7 checks each reported 85 passes and two optional
  temporal skips. The Python 3.11 environment with all extras passed all
  87 tests. Smoke and lint passed.
- Ran locked `npm ci`, dashboard build and lint, and all eight Playwright
  tests in the clean checkout. Added the same dashboard checks to the
  GitHub Actions workflow. The remote workflow has not been verified for
  this candidate.
- Ran `make release-verify`. It checked 73 files across eight manifests.
  The report matched the direct script output byte-for-byte, and a modified
  fixture artifact failed verification. The output is
  `data/processed/release-verification.json`.
- Packaged the current working source and recorded its checksum under
  `artifacts/release-candidate/`. The archive contains source, lockfiles,
  tests, and documentation. Generated datasets and weights remain local.

## Full local verification after the evaluation page fix

- `make test smoke lint` passed with 85 tests and two optional skips.
  Running the suite with all extras passed all 87 tests. Dashboard build,
  lint, and all eight Playwright tests passed.
- `make release-verify` revalidated 73 files across eight manifests and
  reproduced the saved verification report byte-for-byte.
- Built and started a temporary model-backed Compose stack on separate
  loopback ports. Mounted the existing verified temporal report read-only.
  Confirmed model readiness, HTTP 401 for a direct unauthenticated request,
  two completed synthetic replays and their stored scores, and a paired
  sandbox experiment. Chromium rendered the real evaluation report and GRU
  confidence interval in both the dev and Compose dashboards.
- Removed the temporary Compose stack and its test volume. The running
  local development services were kept available. Refreshed the source
  archive and verified its checksum. Representative external evaluation
  and remote CI remain open.

## Gate results

| Gate | Result | Evidence |
|---|---|---|
| Phase 0 locked install | Passed | `uv sync --locked` on Python 3.11 and 3.14 |
| Unit tests | Passed | Current Python 3.11.18 run: 81 passed, 2 optional temporal tests skipped; focused Phase 8 tests passed on 3.11/3.14 |
| Ruff, lockfile, and offline smoke | Passed | `ruff check`, `ruff format --check`, `uv lock --check`, `make smoke` |
| Pinned public-data import | Passed | 80,036 rows scanned; 500 normalized |
| Manifest/rejection integrity | Passed | Checksums and all 2,726 rejection details verified |
| License/event/provenance checks | Passed | Allowlisted licenses; observation-only events; valid source indices |
| Real repository split audit | Passed | 346/54/50/50; no repository/task/run-ID overlap |
| Prefix batch/stream and causal tests | Passed | 15 focused feature/cache tests |
| Pinned embedding integration | Passed | Real model, 384 dimensions, and truncation verified on Python 3.11/3.14 |
| Full-sample semantic feature generation | Passed | 12,000 prefixes; bounded 4,096-entry cache |
| Complete Phase 2 feature pipeline | Passed | 12,000 real-sample prefixes materialized; split, schema, output hashes, row provenance, labels, and shapes audited |
| Phase 3 baseline training/evaluation | Passed | Five baselines run on real splits; configs, predictions, metrics, shuffled-label diagnostic, and repository-bootstrap intervals persisted |
| Phase 4 temporal models | Passed | GRU and causal Transformer trained on real splits; causality, padding, tiny-overfit, deterministic checkpoint/prediction hashes, and metrics verified |
| Phase 5 calibration and abstention | Passed with limits | Calibration-only temperature/threshold fits; validation OOD cutoffs; reliability plots, risk-coverage, fail-closed states, real-sample runs, and test-only reporting; isotonic and ensemble uncertainty deferred for insufficient independent groups |
| Phase 6 API and SDK | Passed | Schema/auth/order/idempotency, SSE resume, restart persistence, legacy replay migration, synthetic replay, offline SDK handling, and real-artifact API scoring verified |
| Phase 7 dashboard | Passed | Stored-data metrics and filters, run detail/SSE, checksummed report, synthetic replay controls, explicit unavailable/empty/error states, responsive UI, and 8 Playwright tests |
| Phase 8 sandbox evaluation | Passed (synthetic scope) | Hash-verified scorer evaluated on 200 matched tasks; 564 usable scores, no abstentions/OOD or interventions; no paired improvement over control |
| Phase 9 research/release foundation | Partial | Data/model cards, JSON/CSV sandbox exports, local/runtime/API/repeat/preprocessing profiles, Dockerfiles, and loopback Compose config implemented; local clean-checkout and container checks passed; synthetic model-backed profile recorded; external evaluation remains open |
| Representative cross-framework data | Open | Synthetic NVIDIA compatibility and an independent mini-SWE-agent pilot ran. Representative evaluation remains open. |

## Next actions

1. Verify remote CI on a published release candidate.
2. Obtain independent repository/framework groups, freeze a representative
   external test cohort, and export final results from that evaluation.
