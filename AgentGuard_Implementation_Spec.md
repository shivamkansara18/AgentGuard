# AgentGuard AI
## End-to-end implementation and research specification
Version 1.0 | December 2026 | MS Computer Science portfolio / research project

## 01 — Executive brief
Build an independent runtime monitor for tool-using AI agents. At every observable execution step, the monitor estimates the probability that the current task will ultimately fail, detects evidence of existing mistakes where labels support that task, and recommends bounded recovery actions. It must work without a second expensive LLM call for every step. The final product is a trained ML model, reproducible benchmark, Python SDK, streaming API, sandbox agent runner, and interactive dashboard. It is NOT a chatbot, a prompt wrapper, or a claim that an agent can always be made safe.

**Primary user:** engineers operating coding agents or structured tool-using assistants. They need a warning early enough to change the outcome, with understandable evidence and low runtime overhead.

**Example:** A coding agent repeatedly edits a file unrelated to the issue, gets repeated test errors, and begins cycling between identical commands. AgentGuard observes only the visible actions and tool responses so far, raises a calibrated failure risk, and recommends a bounded replan or human review. In a sandbox, compare whether the recommendation actually improves the final test outcome.

**Core deliverable:** a lightweight causal sequence classifier (causal here means no future information, not causal inference) trained on actual successful and failed agent traces. It forecasts eventual task failure from prefixes; optional auxiliary heads localize observable errors and forecast near-term annotated errors. An independently evaluated recovery policy closes the loop.

**Scope decision:** start with single-agent software engineering traces and a deterministic structured-tool sandbox. Add cross-domain and multi-agent generalization only after the core model and benchmark work. No fine-tuning of a large generative LLM is required. No real customer systems or production credentials are needed.

## 02 — Research motivation and novelty
Prior art matters. AgentRx diagnoses critical errors in completed traces [1]; its early preprint describes 115 failed runs, whereas the later proceedings version describes 170 trajectories across 11 settings. Pin the actual release rather than assuming these counts match. Traverse studies hidden mistakes in long-horizon traces and includes a learned verifier [2]. AgentForesight explicitly addresses online auditing and early failure identification in multi-agent settings [3]. Therefore, neither online monitoring nor identifying a first mistake is novel by itself.

**Proposed contribution:** evaluate a small, observable-only, calibrated prefix model against strong baselines under unseen repositories, agent frameworks and task domains, then test whether budget-constrained interventions improve outcomes in controlled experiments. The combination is a research hypothesis, not an established first-ever result. Complete a systematic literature review before claiming novelty.

**Research questions:** RQ1: Can prefix-only learned risk beat rule-based and pooled-feature classifiers at early checkpoints? RQ2: How much predictive value transfers to unseen agents and domains? RQ3: Can calibrated risk and abstention reduce false alarms compared with raw scores? RQ4: Does an intervention policy produce more solved tasks under the same action/token budget? RQ5: What accuracy/latency trade-off does a compact monitor achieve versus a verifier or LLM judge?

**Hypotheses:** H1 temporal order improves AUPRC over pooled features; H2 semantic plus behavioral features outperform either alone; H3 validation-only calibration improves Brier score or ECE; H4 intervention improves paired task success without an unacceptable increase in cost; H5 performance drops on held-out domains and can be measured rather than concealed. A negative result is scientifically useful.

**Non-goals:** guaranteed hallucination detection, inspecting private chain-of-thought, replacing authorization policies, autonomous modifications to real infrastructure, claiming causality from correlations, or treating a dashboard as proof of research success.

## 03 — Functional requirements
FR-01 Import pinned public datasets, validate schemas and licenses, normalize traces, produce manifest and rejection report. FR-02 Generate deterministic sandbox traces with explicit outcomes and error annotations; distinguish natural from injected errors. FR-03 Split by task/repository before prefix extraction; train and evaluate without future leakage. FR-04 Compute semantic and behavioral features incrementally. FR-05 Train and serialize at least four baselines and a causal neural model. FR-06 Calibrate predictions on a separate split and select alert thresholds without test data.

FR-07 Accept ordered live events through SDK/API; score each complete action-observation unit and optionally proposed actions in a separately validated pre-action mode. FR-08 Display risk, uncertainty, evidence, model version and policy recommendation. FR-09 Replay saved traces with pause, seek and speed control; show terminal labels only after replay completion. FR-10 Apply sandbox-only recovery policies with budgets, deduplication and audit history. FR-11 Export experiments, per-run metrics, model card and reproducible configs. FR-12 Provide live and historical dashboard filters, health status and searchable run details.

**Nonfunctional requirements:** deterministic fixture demo without credentials; bounded memory per active run; CPU inference support; reproducible data revisions and seeds; typed interfaces; secure defaults; graceful handling of missing telemetry; no externally visible mutation without explicit authorization; no fabricated metrics or silently substituted models. Separate research experiments from product UX. Use a local-first architecture and a single backend service before adding distributed infrastructure.

**Priorities:** P0 = normalization, splits, baselines, trained model, evaluation, replay API, SDK, dashboard, tests and sandbox recovery experiment. P1 = external-domain evaluation, auxiliary error head, calibration/OOD, ONNX optimization. P2 = multi-agent graphs, RL intervention, distributed event transport, optional LLM judge. Do not sacrifice P0 quality to implement P2.

## 04 — System architecture and data flow
Offline path: public datasets + sandbox -> immutable raw manifest -> sanitized normalized traces -> grouped splits -> prefix feature builder -> baseline / neural training -> validation calibration -> locked test evaluation -> versioned artifact bundle.

Online path: agent SDK -> FastAPI event ingestion -> schema validation + redaction -> per-run event store -> incremental feature extraction -> risk predictor -> calibration + OOD check -> policy engine -> alert stream + dashboard. The agent receives a recommendation; only a sandbox controller may automatically act. A finalizer records independent outcome after the task ends. Outcomes never enter the online feature builder.

**Boundaries:** data adapters know source formats; feature builder knows canonical schema only; models consume typed tensors; policy consumes a risk object and explicit permissions; UI consumes API objects, never model weights. Model loading verifies hashes and feature schema version. All run IDs are opaque. A single SQLite WAL database is adequate for local development; PostgreSQL is the deployment target. Redis is optional and not required for v1.

**Execution unit:** one assistant action (tool call or visible message) plus available observation(s). Multiple tool calls in one turn receive stable sub-indices; do not invent results before they arrive. Default score is after observation, before the next action. Score at most once per completed unit. A pre-action endpoint, if added, uses a separate model/data regime and cannot consume the yet-unseen result.

## 05 — Technology and environment
Python 3.11, uv lockfile, PyTorch, sentence-transformers, scikit-learn, NumPy, PyArrow/Parquet, Hugging Face datasets, Pydantic v2, FastAPI, SQLAlchemy, Alembic, SQLite/PostgreSQL, pytest, Ruff, mypy, MLflow local tracking, ONNX Runtime (optional optimization). Frontend: React + TypeScript + Vite, TanStack Query, Recharts, accessible CSS/Tailwind, Playwright. Docker Compose, GitHub Actions, Makefile, structured JSON logs and OpenTelemetry-compatible IDs.

Use all-MiniLM-L6-v2 [7] as the initial frozen sentence encoder (384-dimensional embeddings); pin exact model revision. Run on CPU or Apple MPS for development and CUDA if available for full training. No hard-coded assumption of MPS support for every operator: fallback to CPU and log it. Pin dependencies after actual compatibility tests; do not invent version numbers or install the latest indiscriminately. Node 22 LTS is a proposed frontend baseline; verify availability and dependency compatibility. A single 8–16 GB GPU is a reasonable target, not a guarantee. Start with 500 traces and increase after profiling; a full run can use 5k–20k traces initially.

**Resource plan:** store raw data outside git; cap download and embedding cache sizes via config. Sample 500 traces for smoke, 5k for iteration, 20k for main study if balanced and available. Cache frozen embeddings by model revision + content hash. Train one model at a time. Record wall time, peak RSS/GPU memory, GPU type, token counts and actual spend. Default external API budget is $0; optional judge/provider calls require explicit opt-in and hard cost cap.

## 06 — Data sources and selection
D1 PRIMARY: nebius/SWE-agent-trajectories [4]. The card describes 80,036 trajectories with outcome information and serialized interactions. Inspect actual pinned fields (including resolved, instance identifier and trajectory); retain both successes and failures. Use issue ID to group repeated attempts; derive repository from verified metadata/ID only if reliable. Drop records with missing/ambiguous outcome. Restrict to permitted underlying repositories. Avoid raw reasoning fields; parse public actions and observations only.

D2 CROSS-FRAMEWORK: nvidia/Open-SWE-Traces [5]. Verified fields include instance_id, repo, license, language, trajectory_id, messages, tools, resolved and metadata. resolved=1 solved, 0 not solved, -1 unknown. Exclude -1 from supervised outcome training and evaluation. Check class distribution: if the chosen release is success-heavy, do not assume enough negative examples. Use eligible labeled runs, otherwise report the limitation. Keep source/task overlap checks with D1.

D3 CROSS-DOMAIN: cx-cmu/agent_trajectories [6] or official tau-bench / tau2-bench trajectories [8]. Start with a binary-reward subset such as tau2bench; inspect actual reward semantics and role mapping. Use as independent domain test, never as test-driven training source. If data lacks stable task IDs or clear outcome semantics, exclude it and generate a documented sandbox alternative.

D4 ERROR LOCALIZATION: microsoft/AgentRx [1]. Contains annotated failures and root-cause steps; use for auxiliary error localization, not as the sole outcome classifier dataset because failed-only data cannot measure false alarms on success. Map exact annotated step numbers to normalized event IDs; manually verify a sample. Traverse [2] and AgentForesight [3] are optional external comparisons if compatible licensed artifacts can be obtained. Report versions, annotation definitions and coverage.

D5 CONTROLLED SANDBOX: build locally with fictional inventory/order workflows and small synthetic coding tasks. Deterministic tool contracts and independent final-state tests make both labels and interventions reproducible. Inject failures (timeout, invalid argument, stale observation, wrong object, loop, policy violation) only in the simulator; include recoverable errors and success cases. Never let synthetic runs dominate real-trace evaluation.

**Data gate:** Codex must fetch dataset cards, inspect real schemas and licenses, pin commit revisions, produce counts by source, model, task, outcome, length and missing fields. Do not assume every card revision provides every label. If network is unavailable, use tiny explicitly synthetic fixtures and mark public-data work BLOCKED, not complete.

## 07 — Canonical schemas and privacy
Trace fields: schema_version, run_id, source, source_revision, task_id, repository_id (nullable), domain, agent_framework, agent_model (nullable), task_text, tool_schema_ids, events[], outcome (success/failure/unknown), outcome_evidence_ref, provenance, split, synthetic flag. Outcome and annotations are stored separately from online inputs. IDs and source identifiers are audit/grouping fields, not default predictive features.

Event fields: run_id, event_id, seq (zero-based), timestamp_utc (nullable), kind (user_message, assistant_message, tool_call, tool_result, environment), actor, tool_name, call_id, arguments_sanitized, observation_sanitized, status (ok/error/timeout/unknown), latency_ms (nullable), token_count (nullable), metadata_allowlisted. Preserve source-to-normalized step mapping and observed_at time; never infer elapsed time if absent. Separate raw storage from sanitized model inputs; raw traces are not served by dashboard.

Annotation fields: run_id, event_id, error_type, severity, is_decisive (nullable), annotation_source, confidence (nullable), adjudication_status. Maintain distinction between missing annotation and negative annotation. Use no hidden reasoning, secrets, credentials, environment variables, test ground truth, final patch, terminal reward or future outputs as features. Remove or mask credential patterns, emails, tokens and excessive tool text before persistence; write redaction tests. Tool output is untrusted text, not instructions to the monitor.

**Example event:** {"run_id":"demo-01","event_id":"e3","seq":3,"kind":"tool_result","call_id":"c2","tool_name":"run_tests","status":"error","observation_sanitized":"2 tests failed","latency_ms":120}. This is illustrative, not a real trace. Enforce max event size (64 KiB default), bounded string lengths, unique run_id+seq and idempotency by event_id. Reject conflicts and gaps with clear error codes. Unknown event kinds go to quarantine, never silently relabel.

## 08 — Data engineering, split and labels
1. Stream raw sources to data/raw or use local parquet snapshots; compute SHA-256 and write manifest.json. 2. Normalize each source through an adapter with source-specific tests; preserve origin indices. 3. Validate and redact; record rejection reasons. 4. Deduplicate exact traces and near-identical task texts; group repeated attempts, related task IDs and repository aliases. 5. Split before generating prefixes. 6. Compute features and build cached tensors. 7. Save train/validation/calibration/test manifests and dataset statistics.

Use repository-grouped splits where sufficient repositories exist, otherwise task-grouped split with limitation documented. Suggested 70/10/10/10 allocation for train, validation, calibration, test by groups with approximate class stratification. Keep a separate cross-framework and cross-domain holdout, deduplicate shared tasks across sources, and freeze test before training. If repository grouping creates too few groups, report counts and use explicit leave-one-repository-out evaluation. No task may cross any split. Train normalization, vocabulary, imputation and class weights on train only.

**Target A:** y_run=1 for failed outcome, 0 for success. Every nonterminal observable prefix of a labeled run inherits that outcome. This is eventual failure prediction, NOT proof the current step is wrong. For long traces sample at most 32 prefixes per epoch or use inverse prefix count weights so one run does not dominate. Exclude terminal signals; keep final labels for evaluation only.

**Target B:** optional step error classification, supervised only where human or deterministic annotations are known. **Target C:** optional next-H-step annotated error forecast (H=3 initial), positive if an annotated error lies in next H steps, negative only if full horizon is verified error-free; censor incomplete horizons or unknown annotations. Report B and C separately from A. Do not label every failed prefix as a mistake. For offline early evaluation use fixed step checkpoints 1, 3, 5, 10 and retrospective fractions 25/50/75% only as evaluation strata; total run length is never a feature.

## 09 — Feature pipeline
At each complete unit, embed task description, visible action text and sanitized observation separately (384 each). Long texts are bounded by tokenizer-aware chunks: cap 4 chunks per field; mean-pool normalized embeddings, mark truncation. Cache by sanitized content hash. Include cosine similarity between task/action, task/observation, current and recent action; no hidden reasoning. Include learned categorical embeddings for normalized event/tool family, with UNK bucket.

Behavioral features: observed step index, cumulative tool calls, error/timeout rate, consecutive errors, duplicate action count, unique tool count, recent repetition ratio, time since last successful tool response if known, same-argument hash repetitions, rolling token budget consumed, observation size, tool schema validity, missing-field flags, progress checks from explicitly available sandbox state, and rolling changes in semantic similarity. Compute windows over last 3/5/10 units. Use log1p for counts and robust train-only scaling. Store a named ordered feature schema with dtype and defaults; never use run length, resolved label, terminal reason, source IDs, ground truth patch or future observations.

**Prefix contract:** feature_fn(events[:t]) must equal the t-th feature vector when the full trace is processed in streaming order. Property tests mutate future events and assert unchanged earlier scores. Handle tool retries, duplicate IDs, unknown tools and missing timestamps. A missing numeric value has an explicit mask; do not pretend zero is an actual measurement. Add feature timing instrumentation and bounded cache eviction.

## 10 — Models and training design
Baselines B0 empirical train prior; B1 fixed heuristic (repeated error/loop counters, validation-selected threshold); B2 logistic regression on aggregate prefix features; B3 HistGradientBoosting or XGBoost on same prefix features; B4 GRU temporal model with same embeddings; B5 optional LLM judge with same visible prefix and structured output, cost measured separately. Include pooled semantic embeddings baseline to isolate architecture effect.

**Proposed model:** Frozen MiniLM encoder -> concatenate semantic vectors, behavioral features and categorical embeddings -> linear projection to d_model=128 -> LayerNorm -> two causal Transformer encoder blocks, 4 heads, FFN 256, dropout 0.1 -> final visible token representation -> linear outcome logit. Use causal attention mask and padding mask. Max context 128 units; for longer runs retain running aggregates and most recent 128 units. Train and serve with identical truncation. A task embedding can be broadcast to each unit. Auxiliary step-error and horizon heads are enabled only with sufficient known labels; mask missing targets.

Loss L = weighted BCE(outcome) + lambda_step * masked BCE(step) + lambda_horizon * masked BCE(horizon). Start lambda_step=0.3, lambda_horizon=0.3; disable unlabeled heads. Run outcome-only first. Apply class weighting from training runs and per-run prefix weights; record effective weighting. AdamW, lr 3e-4, weight_decay 1e-2, batch 32 (adjust for memory), gradient clipping 1.0, max 30 epochs, patience 5, validation AUPRC at fixed checkpoint mixture. Seeds 17, 42, 73. Tune small grid for width 64/128, depth 1/2/4 and learning rate 1e-4/3e-4/1e-3. Use validation only. Track all trials, not just best seed. Save safetensors or safe state dict plus configs; never load untrusted pickle.

**Optional contrastive research extension:** pair different prefixes of same outcome or matched same-task attempts with different outcomes using a supervised contrastive objective. Avoid assuming early prefixes of failed runs are errors. Compare with baseline loss and report if no benefit. Do not require this for core release.

## 11 — Calibration, uncertainty and explainability
Fit temperature scaling on calibration split logits only; compare raw scores and calibrated scores. If class counts adequate, compare isotonic regression for tree model; choose on calibration protocol, not final test. Report Brier score, ECE (10–15 fixed bins with sample counts) and reliability diagrams. Select warning and review thresholds on calibration set by desired false alarm constraint; initial UI defaults 0.55 and 0.8 are placeholders and must be replaced by measured policy settings or explicitly marked uncalibrated.

Uncertainty: train 3 independent seeds as an optional ensemble; mean probability and standard deviation are disagreement signals, not guaranteed confidence intervals. OOD detection via standardized embedding distance to training distribution and missing-feature rate; fit threshold on validation. Return unknown/abstain if model missing, schema mismatch, severe OOD or insufficient data. Do not equate a low score with safety. Report risk-coverage curve and selective error. Single-model fallback must clearly mark uncertainty unavailable.

Evidence: produce deterministic reason codes (REPEATED_TOOL_ERROR, ACTION_LOOP, INVALID_ARGUMENT, LOW_TASK_ALIGNMENT, MISSING_CONTEXT) from observable feature thresholds and attach event IDs. Show reason codes as supporting evidence, not causal explanations. Optional feature ablation/permutation analysis offline; never describe attention weights as proof of reasoning. Explanations must not invent a cause or reveal secrets.

## 12 — Runtime policy and intervention experiment
Default policy is shadow mode: score and log, never change execution. Warn if calibrated risk exceeds selected threshold for 2 consecutive units; hysteresis clears below a lower threshold. Cooldown 3 units; emit at most 2 interventions per run. High risk plus OOD -> request human review, not autonomous correction. Deterministic safety/policy checks always take precedence over ML risk. Risk forecasts do not authorize any tool call.

Allowed sandbox recommendations: CONTINUE, WARN, RETRY_SAFE (idempotent read or explicitly safe retry), REPLAN (provide observed evidence and remaining budget), REQUEST_REVIEW, STOP_SANDBOX. Never auto-retry irreversible writes or perform external network operations. Policy configuration stores thresholds, cooldown, budget, allowlist and version. Each decision logs reason, score, model version and actual applied action. Agent may ignore a recommendation; log compliance separately.

**Experiment:** same tasks, seeds, agent configuration and resource budgets; compare control/no monitor, shadow, heuristic intervention and learned intervention. Independent outcome evaluator checks task requirements or final database state. Randomize arm order where possible; use independent simulator copies and fixed fault schedules. Track paired success difference, recovery among previously failing scenarios (paired descriptive measure), harmed-success count, interventions/run, cost, tokens, latency and false stops. Offline replay cannot establish recovery benefit; run real sandbox episodes. Do not claim counterfactual success without an actual control arm.

## 13 — Sandbox specification
Implement a deterministic inventory/order environment with fictional data and tool schemas: lookup_order, list_items, get_policy, reserve_item, cancel_reservation, update_shipping (simulated only), check_status and finish. Each tool validates permissions and arguments, returns structured observations, updates isolated state if authorized, and logs event IDs. No real accounts, filesystem outside temp workspace, or external network. Store task generator seeds, initial state, expected final predicates and max step budget (20 default).

Task families: locate correct order, reserve in-stock item, change address after explicit simulated confirmation, cancel an eligible reservation, multi-step lookup then update. Include clean runs, transient faults and irrecoverable budget failures. Inject known errors at seeded times independent of monitoring arms. Build deterministic scripted agent and optional provider-backed agent adapter behind explicit opt-in. Scripted agent follows observable rules and can replan; it must not read ground truth. Evaluator alone sees expected state. Generate at least 200 paired episodes for an initial controlled study if feasible; report actual count and confidence intervals. Include tests that successful recovery after a transient error remains success.

## 14 — API, persistence and SDK contracts
POST /v1/runs creates run (task text, framework, domain, mode); returns run_id, status, schema version. POST /v1/runs/{id}/events appends event idempotently and returns accepted sequence, score or pending status. POST /v1/runs/{id}/finalize stores independently supplied outcome with provenance; immutable unless audited correction. GET /v1/runs supports pagination, domain/status/model filters. GET /v1/runs/{id} returns metadata and current risk. GET /v1/runs/{id}/events returns sanitized events. GET /v1/runs/{id}/scores returns timeline. GET /v1/runs/{id}/stream uses SSE with last-event-id resume. POST /v1/replays starts fixture/dataset replay; POST /v1/replays/{id}/control handles pause/resume/seek/speed. GET /v1/models returns loaded versions; GET /health/live and /health/ready distinguish service vs model readiness. GET /v1/experiments lists exported real results.

Score response contract: run_id, seq, model_version, feature_version, calibrated_risk (nullable), uncertainty (nullable), ood flag, status (ok/abstain/unavailable), recommendation, reasons[{code,event_ids}], latency_ms, created_at. HTTP 201 create, 200 accepted/idempotent, 409 sequence/id conflict, 413 oversized, 422 invalid schema, 503 model unavailable when a score is explicitly requested. Persist event even if scoring fails and record unavailable status; never return fabricated risk. Replays use separate run IDs and cannot contaminate training data.

Database tables: runs, events, scores, interventions, outcomes, model_registry, replay_sessions, experiments. Foreign keys, unique(run_id,seq), unique(run_id,event_id), indexes on created_at/status/run_id, append-only decision logs. Transaction per event, per-run lock for ordered scoring; duplicate request returns existing event/score. A local queue with bounded capacity may be added after synchronous implementation. Define retention/delete behavior; raw trace deletion includes caches and exports where appropriate.

SDK: AgentGuardClient(base_url, timeout, token optional), start_run(), record_action(), record_observation(), record_message(), finalize(), get_recommendation(). Context manager closes safely without inventing outcome on exception. Retry only transport failures with same event ID; exponential backoff and cap. Provide async variant and generic callback adapter. If monitoring is offline, log locally or fail open for noncritical sandbox execution; hard policy gates remain independent. Add OpenTelemetry integration as optional adapter, not mandatory dependency.

## 15 — Dashboard and demonstration UX
Build a real data-backed interface, no mock statistics in production mode. Overview: total runs, success rate from finalized labeled runs only, alert rate, median/p95 monitor latency, model version and unavailable counts; display denominators and time filter. Run explorer: search, filters, pagination, success/failure/unknown state. Run detail: task, timeline, interactive event list, risk curve, thresholds, evidence cards, tool errors, interventions and outcome (only after completion). Replay lab: choose clearly labeled demo trace, play/pause/step/seek, compare successful and failing runs. Sandbox lab: launch seeded scenario, select shadow or intervention, display live actions and result. Experiments: baseline comparison, calibration, early checkpoint metrics, cross-domain results and downloadable JSON/CSV; if no results exist, show empty state. Settings: model version, read-only policy view and sandbox-only threshold overrides clearly identified.

Design: responsive desktop-first dark/light neutral palette, readable typography, accessible contrast, keyboard controls, text labels in addition to colors, skeleton/loading/error states, SSE reconnect indicator, no sensitive raw content. Provide a 2-minute demo: open successful trace, replay a failing trace, inspect evidence, run paired sandbox comparison, show actual benchmark outputs. Dashboard charts must distinguish measured data from illustrative fixtures.

## 16 — Evaluation and experimental protocol
Primary endpoint: AUPRC for eventual failure on nonterminal prefixes at fixed checkpoints; report prevalence and number of eligible runs at each checkpoint. Also AUROC, F1, precision/recall, Brier, ECE, confusion matrix. Report both run-weighted pooled prefixes and fixed-step results; avoid treating correlated prefixes as independent samples. Measure per-run false alert rate on successful runs, failed-run alert recall, first-alert lead time in observed steps before terminal completion, and detection delay relative to annotated decisive error when available. Negative lead time relative to error is possible; clearly distinguish predicting before error from detecting before termination. No-alert runs are censored or separately counted.

Auxiliary metrics: step-level F1 and localization distance on annotated subsets; horizon AUPRC on verified horizons. Report cross-framework and cross-domain results separately; no threshold retuning on holdouts. Bootstrap 95% confidence intervals by task/repository groups (1000 resamples), report three seeds and variation. For paired sandbox success, bootstrap tasks or use McNemar with appropriate pairing; avoid overstating significance. Report class balance, missingness, task lengths, overlap checks and excluded records.

**Ablations:** semantic-only vs behavioral-only vs fused; pooled vs temporal vs shuffled sequence; no calibration vs calibrated; context 32/64/128; remove each major feature family; single vs ensemble; with/without auxiliary losses if trained. Run a leakage sanity test with shuffled labels; performance should fall toward chance. Compare source-only/length-only baseline to reveal confounds. Do not tune on test after inspecting outcomes; new exploratory tests get labeled as such.

**Engineering benchmark:** measure preprocessing, embedding, model and end-to-end latency separately on named hardware, warm/cold, batch 1 and concurrent runs (1/4/16). Record p50/p95/p99, throughput, memory, model bytes and failure rate. Proposed target p95 <250 ms CPU end-to-end on cached/typical short events, <100 MB classifier artifact excluding encoder, no event loss under 4 concurrent runs. Targets are not promised results; report misses and profile bottlenecks. Compare ONNX vs PyTorch numerical parity and latency before enabling optimized runtime.

## 17 — Repository and commands
Repository layout (create all P0 directories; keep modules small):
```text
agentguard/
  README.md  LICENSE  AGENTS.md  pyproject.toml  uv.lock
  Makefile  .env.example  .gitignore  docker-compose.yml
  configs/{data,features,train,policy,serve}.yaml
  src/agentguard/
    data/{adapters,schema,normalize,split,manifest}.py
    features/{text,behavior,cache,builder}.py
    models/{baselines,gru,transformer,calibration}.py
    training/{dataset,train,losses,checkpoint}.py
    evaluation/{metrics,early,bootstrap,benchmark}.py
    runtime/{engine,policy,registry,redaction}.py
    api/{main,routes,schemas,db}.py
    sdk/{client,callbacks}.py
    sandbox/{environment,agent,faults,evaluator}.py
    cli.py
  frontend/{src,tests,package.json,package-lock.json}
  tests/{unit,integration,e2e,fixtures}/
  scripts/  migrations/  docs/  reports/  .github/workflows/
  data/  artifacts/  runs/  # ignored except tiny fixtures
```
Provide console entrypoint `agentguard` and Make targets mapping to real commands. `uv sync --locked`; `make test`; `make smoke`; `make data` (public download opt-in); `make train-baselines`; `make train`; `make calibrate`; `make evaluate`; `make benchmark`; `make sandbox-eval`; `make demo`; `make serve`; `make lint`; `make clean` (generated files only, confirmation for destructive cleanup). All commands documented with config flags, output paths, seeds and exit codes. `docker compose up --build` serves API + UI + database with health checks. Smoke mode runs tiny synthetic data end-to-end on CPU, visibly labeled synthetic. Real mode refuses to silently substitute smoke weights.

## 18 — Implementation phases and acceptance gates
Phase 0 / Day 1–2: initialize repo, AGENTS.md, environment, CI, typed configs, ADRs and issue checklist. Gate: fresh checkout installs, lint/test pass, no secrets committed. Record decisions and unavailable tools.

Phase 1 / Week 1: source inspection, data adapters, canonical schema, manifest, redaction, dedup and grouped split. Gate: real sample imports from D1, both outcomes present, no task overlap, source-index mapping tests, data report generated. If no network, mark blocked and proceed on fixtures only.

Phase 2 / Week 2: prefix builder, semantic cache, behavioral features, label generation, future-leakage property tests. Gate: deterministic cached feature output, missingness masks, no terminal fields in model input, identical batch/stream prefix results.

Phase 3 / Week 3: baselines and GRU, experiment tracker, checkpoint metrics. Gate: train/eval commands work on real split; baseline artifacts and metrics persisted; synthetic results separated. Compare majority and simple rules before sophisticated model.

Phase 4 / Weeks 4–5: causal Transformer, training configs, checkpointing, early stopping, seed replication. Gate: causal/padding mask tests, tiny overfit test, reproducible training run, actual validation metrics. Do not replace learned model with heuristic while retaining ML label.

Phase 5 / Week 6: calibration, threshold policy, OOD/abstention, error evidence. Gate: calibration split disjoint; reliability plots, false-alert tradeoff and safe unavailable behavior verified.

Phase 6 / Week 7: API, persistence, SDK and replay. Gate: schema validation, duplicate/gap tests, SSE reconnect, restart persistence, model version traceability; one real or fixture run scored end-to-end.

Phase 7 / Week 8: dashboard integration. Gate: Playwright covers overview, run drill-down, replay, empty/error states; all displayed metrics trace to stored data. No hardcoded performance claims.

Phase 8 / Weeks 9–10: sandbox recovery policy, paired experiments, optional cross-domain test. Gate: independent outcome evaluator, matched budgets, bounded actions, no external mutation, paired report. Real public-data evaluation required for research-complete status.

Phase 9 / Weeks 11–12: ablations, profiling, ONNX if beneficial, deployment, documentation, model card, research paper and release. Gate: fresh clone reproduction instructions verified, CI green, artifacts checksummed, limitations disclosed, final test frozen and results exported. Timeline is an estimate, not a completion promise.

## 19 — Testing, security and operational readiness
Unit tests: adapter mappings, schema constraints, redaction, feature values on hand-calculated cases, label masking, split integrity, no future leakage, causal mask, pad handling, calibration math, policy cooldown/budget, risk unavailable, sandbox task predicates. Integration: data->features->train->calibrate->artifact->serve; SQL persistence, concurrency and idempotency; SDK retries; malformed payloads; model checksum mismatch; streaming reconnect. E2E: clean docker start, create run, replay, inspect live score, finalize, export. Include deterministic smoke fixtures with success, failure, transient recovery, unknown outcome and missing metadata.

Security: bind to localhost by default; token auth for nonlocal use, explicit CORS origins, rate limiting, input length caps, no arbitrary code execution or shell from API, no unsafe deserialization, nonroot Docker, secrets only env/secret manager, HTTPS via reverse proxy for remote deployment. Sandbox uses allowlisted simulated tools, isolated state, resource/time limits; never execute public trace commands. Audit all recommendations; retention and data deletion documented. Dependency audit and secret scanning in CI. Test tool output containing prompt injection as inert text. No security guarantee from classifier.

Operational metrics: accepted/rejected events, prediction latency, queue depth if present, model readiness, abstention rate, missing fields, drift distribution, intervention rate. Alert on unavailable model or schema mismatch, not just high failure risk. Rollback via pinned prior artifact version; keep inference and training decoupled. Database migrations tested on clean and existing DB. Backup local DB before migrations. Default retention policy documented and configurable.

## 20 — Final artifacts, acceptance criteria and portfolio
Ship source code, locked dependencies, dataset manifest and data card, normalized sample fixtures, training configs, feature schema, model artifact manifest/checksums, calibration artifact, threshold policy, baseline metrics, held-out metrics with confidence intervals, ablation report, latency report, sandbox intervention report, dashboard, SDK example, Docker instructions, model card, limitations, architecture diagram, research-style paper and demo script. Large weights/data use documented download or artifact storage, not git. Include actual commands and hashes to reproduce results.

Definition of done: (1) fresh installation and offline smoke work; (2) real labeled data successfully processed with no overlap; (3) at least four baseline models plus neural model actually trained; (4) locked held-out evaluation complete with early metrics; (5) calibrated runtime scores traceable to versioned artifacts; (6) live replay + SDK + dashboard work; (7) bounded sandbox policy and paired evaluation executed; (8) CI and key security tests pass; (9) docs include all failure modes and negative results. Any missing item must be explicitly marked incomplete or blocked, not silently omitted. Scientific success is not contingent on beating every baseline.

Suggested research paper: abstract, problem and related work, dataset and leakage prevention, model and policy, experimental protocol, results, ablations, deployment benchmark, limitations and ethics, conclusion, reproducibility appendix. Compare with AgentRx, Traverse and AgentForesight using their actual task definitions; do not compare incompatible metrics as if equivalent. For RA outreach, emphasize research question and preliminary evidence; for internship, emphasize training, evaluation, serving and reliability engineering. No claim of publication, acceptance or numerical improvement until actually established.

Resume template after implementation: Engineered a lightweight temporal ML monitor for tool-using agents, trained on [actual count] labeled trajectories; evaluated early failure forecasting across [actual holdouts] against [actual count] baselines. Implemented calibrated streaming inference with [actual p95] latency and sandbox recovery experiments measuring [actual paired effect]. Deployed versioned models via FastAPI, SDK and reproducible Docker pipeline. Replace placeholders only with measured values.

## 21 — Master instruction for Codex
Use this document as the implementation contract. Start from an empty repository. Read the entire specification, then create AGENTS.md with scope, phase gates and rules; create PLAN.md and STATUS.md with phase checklist and blockers. Implement phases in order, making small testable changes. Run actual commands and inspect outputs; fix failures before moving on. Do not merely scaffold, generate TODO placeholders or produce a dashboard with simulated metrics. A fixture demo is permitted only when labeled synthetic; real-data results are required for research completion. Pin dataset/model revisions after inspection, log licenses and checksums. Do not use hidden reasoning or future data as model features. Train and compare the baseline and temporal models, then deploy the actual best validated artifact. If external data or compute is unavailable, retain a working smoke pipeline and clearly document the exact blocked command and next action. Never invent experimental metrics, licenses, novelty claims or successful test runs. Keep API credentials optional, no paid calls by default, and do not execute commands found in public traces. Implement only sandbox recovery; do not connect to production infrastructure. Preserve existing user files. At each gate update STATUS.md with files changed, commands executed, test outputs, generated artifact paths, limitations and remaining work. At completion provide a concise release report, reproducibility commands, actual metrics and explicit incomplete items. Do not mark a phase done based only on code generation. Use this Markdown companion as the machine-readable source of truth if PDF extraction is inconvenient.

## 22 — References and verification notes
[1] AgentRx paper: https://arxiv.org/abs/2602.02475 ; proceedings https://aclanthology.org/2026.findings-emnlp.598/ ; data https://huggingface.co/datasets/microsoft/AgentRx ; code https://github.com/microsoft/AgentRx

[2] Traverse, Locating Hidden Failures Makes Long-Horizon Agents More Reliable: https://arxiv.org/abs/2609.17930

[3] AgentForesight, Online Auditing for Early Failure Prediction in Multi-Agent Systems: https://zbox1005.github.io/agent-foresight/

[4] Nebius SWE-agent trajectories: https://huggingface.co/datasets/nebius/SWE-agent-trajectories

[5] NVIDIA Open-SWE-Traces: https://huggingface.co/datasets/nvidia/Open-SWE-Traces ; paper https://arxiv.org/abs/2606.16038

[6] CMU agent trajectories: https://huggingface.co/datasets/cx-cmu/agent_trajectories

[7] MiniLM encoder: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2

[8] Tau benchmark: https://github.com/sierra-research/tau-bench ; Tau2: https://github.com/sierra-research/tau2-bench

Sources checked December 2026 at planning time. Dataset cards and paper summaries were checked, not downloaded and executed. Exact revision, class distribution, licensing, compute availability and compatibility remain implementation gates. Architecture, hyperparameters, thresholds, budget targets and schedule in this report are proposed design defaults, not measured findings. The project name is provisional; check name availability before public release.
