# Implementation status

## Current milestone

**Phase 7 — Dashboard complete on the available pipeline sample.** Phases 1–7
have passed their acceptance gates using a 500-trace observation-only sample
and repository-disjoint splits. The sample is not a representative benchmark.
The API integration used the trained baseline artifact; without the optional
text encoder it correctly abstained for missing semantic context. Phase 8
sandbox recovery experiments remain unimplemented.

## Phase 0 record

- Created project metadata, contributor guidance, phase plan, CI workflow,
  canonical trace schema, redaction helper, and `uv.lock`.
- Installed and tested with Python 3.11.18 and 3.14.7.
- `uv lock --check`, locked installs, Ruff check/format, and offline smoke:
  passed.
- Current unit suite: `make test` runs 55 tests with 2 temporal-extra tests
  skipped; the locked full suite with training and temporal extras passes all
  55 tests. The earlier 38-test baseline passed on Python 3.11.18 and 3.14.7.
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

## Gate results

| Gate | Result | Evidence |
|---|---|---|
| Phase 0 locked install | Passed | `uv sync --locked` on Python 3.11 and 3.14 |
| Unit tests | Passed | 55 passed with training/temporal extras; `make test` skips 2 optional temporal tests |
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
| Phase 7 dashboard | Passed | Stored-data metrics and filters, run detail/SSE, checksummed report, synthetic replay controls, explicit unavailable/empty/error states, responsive UI, and 6 Playwright tests |
| Representative cross-framework data | Open | NVIDIA viewer scan limit; not imported |

## Next actions

1. Implement the isolated Phase 8 simulator and paired recovery experiments.
2. Obtain more independent repository/framework groups and complete
   ablations, calibration comparisons, and external evaluation before making
   performance claims.
