# AgentGuard research report

## Abstract

AgentGuard forecasts eventual task failure from observable execution prefixes.
It pairs causal feature extraction with calibrated scores and an abstention
policy. A 500-trace repository-disjoint pipeline sample supports exploratory
evaluation. A frozen runtime model matched offline abstention decisions on
641 replayed observations. Coverage varied across four small synthetic
framework cohorts, and the learned policy produced no recovery gain in the
paired simulator.

## Prediction task and related work

AgentGuard estimates the probability of eventual task failure at the current
prefix. The target comes from the independent terminal outcome and is
available only to the offline training and evaluation stages.

AgentRx uses constraints and a judge to locate a critical failure step in a
completed failed trajectory. Traverse provides human-verified step labels and
first-mistake annotations for error localization. AgentForesight audits
multi-agent prefixes to alarm at the earliest decisive error. Those
step-level targets differ from the eventual outcome modeled here, so the
reported metrics use each project's own task definition.
[AgentRx](https://arxiv.org/abs/2602.02475) ·
[Traverse](https://arxiv.org/abs/2609.17930) ·
[AgentForesight](https://arxiv.org/abs/2605.08715)

## Data and experimental protocol

The pinned Nebius source provided 500 license-filtered traces after
observation-only normalization. Repository groups were assigned before
prefix generation. The train, validation, calibration, and test splits
contained 346, 54, 50, and 50 runs respectively. The test split had seven
repositories. Prefix evaluation excluded terminal rows, weighted runs
equally, and estimated uncertainty by resampling repositories. Normalized
features excluded hidden reasoning, labels, future events, and credentials.
[Data card](DATA_CARD.md) · [Source provenance](data-sources.md)

The baseline suite included an empirical prior, an observable heuristic,
logistic regression, gradient boosting, and a length control. Temporal
variants used a GRU and a causal Transformer with validation-only checkpoint
selection. A separate calibration split supplied score calibration and
alert thresholds. Runtime loads checksummed JSON and returns an abstention
when inputs exceed the persisted OOD cutoffs. [Model card](MODEL_CARD.md)

```mermaid
flowchart LR
    A[Observable execution events] --> B[Prefix features]
    B --> C[Versioned scorer]
    C --> D[Calibration and OOD policy]
    D --> E[SQLite and streamed dashboard updates]
    F[Offline terminal outcomes] --> G[Offline training and evaluation]
    H[Repository-grouped source data] --> G
    G --> C
```

## Exploratory results

In the repeated Python 3.11.18 pipeline run, the raw run-weighted test AP
was 0.8000 for the empirical prior, 0.9560 for logistic regression, 0.9590
for the GRU, and 0.9117 for the causal Transformer. The test results reflect
this specific rerun and split. Earlier retained artifacts used a different
software environment and yielded different scores.

The retained logistic feature ablation yielded test ROC AUC of 0.848 fused,
0.862 semantic-only, and 0.602 behavioral-only. In the three-seed matched
history-shuffle comparison, the GRU's ordered-history advantage at seed 42
reversed at seeds 43 and 44. The causal Transformer's test AP changed by less
than 0.0005 for each seed. [Implementation evidence](../STATUS.md)

A fixed equal-probability ensemble of the retained logistic, GRU, and
Transformer runs yielded test AP 0.9554 and ROC AUC 0.8515. The logistic
component yielded AP 0.9557 and ROC AUC 0.8483. Fitting an ensemble
temperature on the calibration split changed its test Brier score from
0.1230 to 0.1238. [Implementation evidence](../STATUS.md)

An observation-only compatibility check used a synthetic convenience cohort
of 16 generated trajectories per framework. The frozen scorer returned
usable scores on 16 OpenHands, zero Claude Code, four mini-SWE-agent, and one
OpenCode trajectory at prefix eight. Framework, task source, and generation
settings vary together in these shards, so the results cannot isolate a
framework effect. [Pinned source](https://huggingface.co/datasets/nvidia/Open-SWE-Traces/tree/4fa4c2ae9afc6b397bc50391d43450c79993c138)

A separate frozen Verified pilot used 15 GPT-5-mini trajectories executed
with mini-SWE-agent on seven repositories outside all internal splits.
The stored policy yielded one usable score and 14 abstentions at observation
four. The usable subset contained one score, so average precision is
unavailable. License exclusions and the single model and framework limit
what this pilot can establish.
[Pinned trajectory release](https://huggingface.co/datasets/tarsur385/swebench-verified-trajectories/tree/773748a7c1222e8a642a7059821498e14293562a)

## Serving and intervention

A local encoder-enabled Docker workload replayed 641 observed events per
concurrency level. Its event p95 was 235 ms at concurrency one, 904 ms at
four, and 3,461 ms at 16. Those timing runs preceded correction of a
float32 threshold mismatch. The corrected single-concurrency replay produced
579 usable scores and 62 abstentions, matching all 641 offline OOD decisions.
[Deployment procedure](DEPLOYMENT.md)

On 200 matched fictional simulator tasks, the learned arm made no recovery
recommendations and matched the control at 130 successes. The paired
bootstrap interval for the success-rate difference was [0.00, 0.00].
This result concerns the bounded simulator and its policy configuration.
[Model card](MODEL_CARD.md)

## Limitations and reproduction

The primary sample contains observations from one framework and few held-out
repositories. It cannot establish generalization or intervention efficacy.
Synthetic compatibility results describe only their fixed convenience cohort.
A representative external test, remote CI on the release candidate, and
release publication remain open.

The pipeline was rerun from the pinned raw sources through calibration and
evaluation. The export has 45 verified artifact hashes. Two downstream runs
from the retained normalized input produced the same 43 SHA-256 hashes.
Exact comparison to historical artifacts requires their
original serializer and dependency environment. The repro guide records
commands, source requirements, and cache settings. [Reproducibility guide](REPRODUCIBILITY.md)
