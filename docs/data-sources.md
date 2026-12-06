# Public data source notes

These are source-card facts checked on 2026-12-01. Exact revisions are pinned
in `src/agentguard/data/sources.py`; the import manifest records those revisions
and output checksums.

## Initial outcome-prediction source

**Nebius SWE-agent trajectories**

- Dataset: [nebius/SWE-agent-trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories)
- Pinned dataset revision:
  `68195a1450865274106246d0d0296a1d6807b88e`
- Card license: CC BY 4.0; the card separately requires users to respect the
  license of each underlying repository.
- Card schema: `instance_id`, `model_name`, boolean `target`, `trajectory`,
  `exit_status`, `generated_patch`, and `eval_logs`.
- Card reports 80,036 rows: 13,389 resolved and 66,647 not resolved. This is
  strongly failure-heavy and must be reflected in evaluation and metrics.
- The trajectory card describes `ai` messages as reasoning/actions and `user`
  messages as environment observations. AgentGuard drops every `ai` and
  `system` message, as well as `generated_patch` and `eval_logs`. Therefore,
  this initial adapter has observation-only telemetry; it does not claim that
  it has safely extracted actions from mixed reasoning/action text.
- A metadata-only preview confirmed `target` is boolean and the trajectory
  items have `role`, `text`, and related fields. Preview row 0 was unresolved;
  row 26 was resolved. No trace text was included in the inspection output.

## Per-task repository license metadata

**Nebius SWE-bench Extra**

- Dataset: [nebius/SWE-bench-extra](https://huggingface.co/datasets/nebius/SWE-bench-extra)
- Pinned metadata revision:
  `11dcbfb30e19552df2a2f8030bd764adc95c92a5`
- Card license: CC BY 4.0. Its card states that the `repo` and `license` fields
  identify each underlying repository and its license at the relevant commit.
- The dataset API card reports 6,376 rows and exposes `instance_id`, `repo`,
  and `license`. The card prose says 6,415 issue/PR pairs; the importer follows
  the pinned API schema and does not assume the prose count.
- Import joins trajectory rows to this pinned metadata by exact `instance_id`.
  Missing, conflicting, or non-allowlisted repository licenses are rejected
  with reason codes. License capitalization is normalized against SPDX IDs.
  The initial allowlist is intentionally narrow and stored in code; it is not
  legal advice.
- A pinned streaming read loaded 6,376 metadata rows, indexed all 6,376 task
  IDs with no conflicting mappings, and observed these license values:
  `apache-2.0`, `mit`, `bsd-3-clause`, `bsd-2-clause`, `isc`, `cc0-1.0`,
  `bsd-4-clause`, and `zpl-2.1`. The allowlist intentionally excludes
  `bsd-4-clause` and `zpl-2.1`.
- The first 27 rows from the pinned trajectory stream joined to the license
  table and normalized successfully: 26 failures, 1 success, 0 rejections.
  Only counts/reason codes were printed; no raw trace text was surfaced. This
  is a prefix sample, not a representative benchmark or a completed dataset
  import.
- A complete scan of all 80,036 pinned rows produced a deterministic
  500-trace reservoir sample after exact-trace deduplication and repository
  license filtering. Of the source rows, 77,310 were eligible; eligible
  outcomes were 64,492 failures and 12,818 successes. Rejection reasons were
  1,896 missing license mappings, 511 non-allowlisted repository licenses,
  107 rows without observations, and 212 exact duplicates.
- The 500-trace sample contains 403 failures and 97 successes, covering 448
  tasks, 297 repositories, and 12,000 environment observations. Observation
  count per trace: minimum 1, median 15.5, 95th percentile 65, maximum 355.
  These are dataset statistics only, not model performance.
- A repository-disjoint 70/10/10/10 split was materialized for pipeline
  validation: train 346, validation 54, calibration 50, test 50. The small
  sampled test split is not a research result or a frozen benchmark.

## Cross-framework source inspection

**NVIDIA Open-SWE-Traces**

- Dataset card: [nvidia/Open-SWE-Traces](https://huggingface.co/datasets/nvidia/Open-SWE-Traces)
- Pinned revision observed: `4fa4c2ae9afc6b397bc50391d43450c79993c138`.
- The v2.0 card reports CC BY 4.0 and fields including `instance_id`, `repo`,
  `license`, `trajectory_id`, `messages`, and `resolved` (1 solved, 0 not
  solved, -1 unknown).
- The dataset viewer could list the split, but its row endpoint failed with a
  Parquet scan limit: 635,670,603 bytes requested against a 300,000,000-byte
  limit. Direct downloads of four small pinned Parquet shards succeeded.
  The published shard checksums matched. The 993 inspected records had
  allowlisted license values and structured message roles, including
  separate tool observations. The source labels its trajectories synthetic.
  The project uses a bounded convenience cohort for a synthetic compatibility
  check and keeps it outside the primary training pipeline.

## Independent benchmark pilot

The pilot uses GPT-5-mini rollouts recorded by mini-SWE-agent on the
publisher's pinned Verified run set. Task statements and base commits come
from the pinned Princeton task table. Each accepted repository license was
verified at the corresponding base commit. Unclear, unavailable, and
non-allowlisted licenses excluded the corresponding tasks.

- [Pinned trajectory release](https://huggingface.co/datasets/tarsur385/swebench-verified-trajectories/tree/773748a7c1222e8a642a7059821498e14293562a)
- [Pinned Verified task table](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified/tree/c104f840cc67f8b6eec6f759ebc8b2693d585d4a)

The preselection ranked task IDs by a fixed hash, limited each repository
to three tasks, and removed repositories and task IDs found in any internal
split. The frozen pilot comprises 15 generated agent trajectories over seven
repositories. Harness outcomes are kept offline. The evaluation uses only
the task statement and four structured tool observations per trajectory.

The pinned multilingual Rust rollout shard was also inspected. Its 43
records spanned seven repositories disjoint from the internal sample.
One run was marked resolved. This shard remains a candidate and has no
evaluation result.

## Interpretation and limitations

- Dataset card counts are source-reported, not AgentGuard evaluation results.
- The initial Nebius adapter intentionally omits all model-authored messages.
  Its observation-only features may be less informative than a safe,
  structured-action source. That limitation must be addressed before claiming
  a complete action-observation monitor.
- The full importer uses reservoir sampling over every eligible row so source
  row ordering does not bias the sample. `--limit` caps normalized records,
  but the pinned streaming source is scanned in full.
- The first implementation run exposed stale event-kind metadata and an
  incomplete duplicate-rejection detail list. Both were corrected, covered by
  tests, and the 80,036-row import was rerun before the current sample/report
  was audited.
- Split assignment happens after filtering and sampling. A split generated
  from a small sample is for pipeline validation only, not a held-out research
  evaluation. The exact input hash and split hashes are recorded.
- Public model traces are untrusted data. The importer parses fields only; it
  never executes commands, patches, or tool output.
