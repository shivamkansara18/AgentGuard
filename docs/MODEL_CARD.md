# AgentGuard model card

## Intended use

AgentGuard is a local-first research monitor for estimating failure risk from
observable prefixes of tool-using agent executions. It can support review and
research analysis; it is not an authorization system, an autonomous correction
system, or a safety guarantee.

## Available runtime model

The verified runtime artifact loads a logistic regression model from
`data/processed/baselines/` with the matching feature schema in
`data/processed/features/`. Loading verifies the baseline, feature-schema,
report, and OOD-detector checksums. The runtime model supports calibrated
risk, OOD abstention, and observable evidence codes.

The model version used in the recorded synthetic run was
`logistic_regression@da56630fa069cfa3`.

## Training and evaluation data

The available pipeline fixture contains 500 Nebius SWE-agent trajectories,
observation-only events, and repository-disjoint splits. The held-out split has
7 independent repository groups. It is not a representative benchmark or proof
of external generalization.

The source adapter excludes hidden reasoning, patches, and evaluation logs.
Only explicitly structured environment observations are retained. Repository
licenses and exact revisions are recorded in `docs/data-sources.md`.

## Synthetic intervention assessment

A 200-task paired run used the verified runtime artifact. It produced 564
usable prefix scores, with zero abstentions and no OOD flags, and issued no
interventions. The learned arm matched control at 130/200 successes, with
paired difference 0.00 and bootstrap 95% interval [0.00, 0.00]. It recovered
0 of 70 control failures and harmed 0 control successes.

This result measures deterministic fictional inventory/order tasks only. It
does not demonstrate real-agent effectiveness or generalization.

## Local profiling

A synthetic in-process profile is stored at
`data/processed/runtime-profile.json` with a verified SHA-256 manifest.
On macOS arm64/Python 3.11.18, loading measured 8.891 ms and 100 scorer
iterations measured 0.474 ms median and 0.714 ms p95. This excludes API/network
latency and the optional embedding encoder. It is not a deployment benchmark.

A separate loopback API profile measured health median/p95 0.545/0.714 ms,
event HTTP median/p95 3.428/9.030 ms, server-score median/p95
0.536/1.013 ms, and run-plus-event median/p95 5.419/13.529 ms. All 100
synthetic events abstained, so the timings do not demonstrate predictive
coverage or real-agent performance.

Three repeat runs showed runtime median variation from 0.452–0.545 ms and
runtime p95 variation from 0.504–0.722 ms. API event HTTP medians varied from
3.125–3.175 ms. These ranges are local synthetic observations, not service-level
agreements or deployment benchmarks.

## Limitations

- Observation-only source telemetry lacks most real tool-action/error signals.
- Held-out test evidence is small and cluster-limited.
- The synthetic compatibility check spans four small convenience cohorts.
  External-domain and representative cross-framework evaluation remain open.
- Calibrated probabilities and OOD flags are not guarantees.
- Semantic embedding support is optional and missing embeddings can abstain.
- The product accepts recommendations only; only the isolated simulator may act.
