# AgentGuard implementation plan

The project follows the supplied implementation spec. Check a phase only after
its acceptance gate passes; a working scaffold alone is not completion.

- [x] **Phase 0 — Initialize:** Python 3.11/3.14 installs, lockfile,
  contributor rules, CI, Ruff, unit tests, and offline synthetic smoke check.
  Local acceptance passed; remote GitHub Actions has not yet run.
- [x] **Phase 1 — Data:** pinned Nebius trajectory and task-license sources
  inspected; observation-only adapter, strict repository license allowlist,
  redaction, exact-trace deduplication, checksummed manifests, complete
  rejection report, and deterministic grouped split implemented. A full
  80,036-row scan produced a 500-trace sample with both outcomes. Hashes,
  licenses, source indices, event policy, and repository/task-disjoint split
  files were audited. The sample is only a pipeline fixture. Near-duplicate
  task text, repository aliases, cross-framework data, and formal resource
  profiling remain open; see [STATUS.md](STATUS.md).
- [x] **Phase 2 — Prefix features:** an incremental builder now
  emits 12 behavioral fields, three semantic similarities, and truncation
  indicators with explicit masks. Pinned MiniLM embeddings use a bounded,
  redacting content cache; offline outcome labels remain separate and
  inverse-prefix weighted. Categorical features and train-only robust numeric
  preprocessing are implemented. The artifact command verifies split hashes
  and writes checksummed, deterministic gzip JSONL, schema, and manifest files.
  Batch/stream parity, future-event invariance, train-only fitting, and
  synthetic artifact reproducibility are tested. Real-sample artifacts were
  generated and audited across all 12,000 prefixes; see [STATUS.md](STATUS.md).
- [x] **Phase 3 — Baselines:** trained and persisted the empirical prior,
  observable heuristic, logistic regression, prefix-length control, and
  histogram-gradient-boosting baselines. Reports include run-weighted
  nonterminal metrics, relative checkpoints, a run-level shuffled-label
  sanity check, repository-bootstrap intervals, configs, predictions, and
  artifact hashes. Results are exploratory: the available test set has only
  seven repository groups. No calibration or test-set tuning was done; see
  [STATUS.md](STATUS.md).
- [x] **Phase 4 — Temporal model:** added bounded causal windows, run-weighted
  GRU and causal Transformer training, padding/attention masks, validation-only
  early stopping, deterministic CPU runs, and safe `safetensors` checkpoints.
  Causality, padding invariance, tiny-fixture overfit, real-sample metrics, and
  repeat-run artifact hashes passed. The sample remains too small for
  generalization claims; see [STATUS.md](STATUS.md).
- [x] **Phase 5 — Calibration:** added calibration-only temperature scaling
  and constrained warning/review thresholds, validation-fitted embedding and
  missingness OOD cutoffs, fail-closed abstention, selective risk reports,
  observable reason evidence, ECE/reliability plots, and test-only reporting.
  Isotonic comparison is explicitly deferred because the sample has only 10
  independent calibration repository groups (9 failure and 7 success groups
  by class); see [STATUS.md](STATUS.md).
- [x] **Phase 6 — API and SDK:** ordered/idempotent event ingestion, SQLite WAL
  persistence, hash-verified calibrated scoring, synthetic replay, resumable
  SSE, and sync/async SDK clients. API, replay, SSE, restart persistence,
  legacy database migration, and real-artifact scoring checks passed; the SDK's
  offline log requires explicit reconciliation and is not auto-replayed. See
  [STATUS.md](STATUS.md).
- [x] **Phase 7 — Dashboard:** API-backed overview and run explorer, persisted
  run details and SSE scores, synthetic replay controls, checksummed evaluation
  report, responsive layout, and end-to-end UI tests. Phase 8 now adds a
  dedicated synthetic experiment panel.
- [x] **Phase 8 — Sandbox evaluation (synthetic scope):** deterministic
  fictional simulator, bounded policies, paired experiment CLI, persistence,
  and dashboard controls are implemented and tested. A hash-verified runtime
  scorer was evaluated on 200 matched synthetic tasks and its audit reviewed.
  It issued no recovery recommendations and matched control; this does not
  establish real-agent effectiveness. See [STATUS.md](STATUS.md).
- [ ] **Phase 9 — Research/release (partially implemented):** data and model
  cards, sandbox exports, runtime and preprocessing profiles, fixed logistic
  feature ablations, the temporal context sweep, a causal shuffled-history
  comparison replicated across three seeds, release guides, and loopback
  Compose packaging are implemented. Offline checks passed in a clean local
  checkout with the current changes applied, and the model-free Compose
  stack passed live checks. The model-backed stack was profiled with
  synthetic traffic with and without the pinned encoder and with held-out
  observations from the existing sample. Runtime OOD parity was restored and
  verified on those prefixes. The exploratory pipeline was reproduced from
  pinned raw inputs and exported with checksums. A synthetic cross-framework
  compatibility check, a bounded repository-disjoint Verified pilot, and
  a fixed ensemble comparison are recorded. The runnable demo and persisted
  OOD evidence passed a live local check. The local candidate source archive,
  clean-checkout checks, and release artifact audit are ready.
  Representative external evaluation, broader deployment profiling,
  remote CI, and release remain open.

## Phase 0 environment notes

- Requested baseline: Python 3.11. Both Python 3.11.18 and 3.14.7 were verified
  locally through uv-managed environments.
- `uv.lock` is checked in; `datasets` 4.8.5 and Ruff 0.17.6 are locked.
- Core tests remain standard-library based. The optional data extra installs
  Hugging Face `datasets`/PyArrow and was validated on Python 3.11 and 3.14.
- No encoder weights or paid APIs are required for the offline smoke command.
