# AgentGuard data card

## Dataset status

AgentGuard includes a pipeline-validation sample, not a frozen benchmark.
The initial sample contains 500 license-eligible Nebius SWE-agent trajectories
and 12,000 environment observations.

## Provenance

- Trajectory dataset revision:
  `68195a1450865274106246d0d0296a1d6807b88e`
- Repository-license metadata revision:
  `11dcbfb30e19552df2a2f8030bd764adc95c92a5`
- Source and license details:
  [Public data source notes](data-sources.md)

## Collection and filtering

The importer performs a pinned full-source scan, exact-trace deduplication,
license join validation, repository allowlist filtering, schema validation,
redaction, and canonical serialization. Records missing license metadata,
using non-allowlisted licenses, lacking observations, or duplicating another
exact trace are rejected and counted in the rejection manifest.

## Allowed online features

The Nebius adapter retains explicitly structured environment observations.
It excludes assistant/system reasoning, patches, evaluation logs, hidden
terminal outcomes, future events, and raw secrets. Run and event IDs are
provenance fields rather than model inputs.

## Split provenance

The materialized split is repository/task/run-disjoint:

- Train: 346 traces
- Validation: 54 traces
- Calibration: 50 traces
- Test: 50 traces

The test split has 7 independent repository groups and is too small for
strong generalization claims.

## Risks and limitations

- The source is strongly failure-heavy.
- It is observation-only and does not establish action-telemetry coverage.
- A larger cross-framework source remains unverified.
- Dataset messages are untrusted and are never executed.
- Public-data metrics are exploratory and not published benchmark claims.

## Synthetic data

The sandbox is fictional, deterministic, and in memory. Synthetic reports are
explicitly labeled and are never used as public-data evidence or training data.
