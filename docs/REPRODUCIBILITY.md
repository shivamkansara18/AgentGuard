# Reproducibility guide

All commands below use the locked Python environment. Network-backed data
import is opt-in and must not be used as a benchmark claim.

## Required setup

```bash
uv sync --locked --extra api
(cd frontend && npm ci && npx playwright install chromium)
```

## Offline checks

```bash
make smoke
make test
make lint
make dashboard-build
make dashboard-lint
make dashboard-test
```

## Synthetic experiments

```bash
make sandbox-export
make profile-runtime
make profile-api
make profile-repeat
make profile-preprocessing
```

These commands produce synthetic-only reports under `data/processed/`. They
do not represent public benchmarks or real-agent deployment performance.

## Data and model artifacts

The full import streams both pinned Nebius sources and applies the
repository license allowlist. For a downstream repeat, use the normalized
sample already recorded in its import manifest. Verify its SHA-256 before
copying it to an empty checkout.

```bash
uv sync --locked --extra data --extra embeddings --extra training --extra temporal
# Omit this command when starting from the checksum-verified normalized input.
.venv/bin/agentguard data import --source nebius --limit 500 --seed 42

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
.venv/bin/agentguard data split --input data/processed/nebius-sample.jsonl \
  --output-dir data/processed/splits --seed 42
.venv/bin/agentguard data features --splits-dir data/processed/splits \
  --output-dir data/processed/features --device cpu --cache-entries 4096
.venv/bin/agentguard train baselines --splits-dir data/processed/splits \
  --features-dir data/processed/features --output-dir data/processed/baselines --seed 42
.venv/bin/agentguard train temporal --splits-dir data/processed/splits \
  --features-dir data/processed/features --output-dir data/processed/temporal --seed 42 --device cpu
```

The feature step loads the pinned MiniLM encoder. Once its weights are
cached, `HF_HUB_OFFLINE=1` permits an offline repeat. Record the Python and
dependency versions in both runs. Keep source revisions, split hashes, and
model manifests together. The runtime refuses mismatched artifacts.
For a byte-level repeat on the same machine and environment, run from a
second empty checkout with the same relative paths and compare the
generated trees with `diff -rq`. Older artifacts can differ when the
schema or environment has changed.

## Synthetic cross-framework compatibility check

The source paths and SHA-256 values for four small Open-SWE-Traces shards
are listed in [the profiler](../scripts/profile_cross_framework_sample.py).
Download each from NVIDIA revision `4fa4c2ae9afc6b397bc50391d43450c79993c138`
and save it as `<framework>.parquet` in a local directory. Run with the
locked data, embedding, and training extras:

```bash
.venv/bin/python scripts/profile_cross_framework_sample.py \
  --shards-dir /path/to/shards --output-dir data/processed/cross-framework-synthetic
```

The profiler records the selected cohort before scoring, excludes internal
repository and task overlaps, and omits assistant messages and outcomes
from scorer inputs. It uses one fixed nonterminal checkpoint and the
existing artifact thresholds. Its convenience sample of generated
trajectories serves as a synthetic compatibility check.

## Independent Verified pilot

The output directory `data/processed/external-verified-pilot/` contains the
frozen cohort, candidate license evidence, and the checksum manifest.
Download the pinned Verified task parquet as `tasks.parquet` and the pinned
mini-SWE-agent files as `<task>.traj.json`. The evidence lists each source
path, trace checksum, and base-commit license reference. Use the recorded
`candidate-evidence.json` alongside those input files.

```bash
.venv/bin/python scripts/evaluate_external_verified.py \
  --inputs /path/to/pilot-inputs --output-dir data/processed/external-verified-pilot
```

The evaluator checks matches against the model's original split and refuses
to replace an existing cohort with changed inputs. It records each OOD
trigger reported by the scorer. It reports average
precision on usable scores only when both labeled outcomes are represented.

## Feature ablations

With the verified split and feature artifacts in place, run:

```bash
OPENBLAS_NUM_THREADS=1 uv run --locked --extra training agentguard train ablations \
  --splits-dir data/processed/splits \
  --features-dir data/processed/features \
  --output-dir data/processed/ablations
(cd data/processed/ablations && shasum -a 256 ablation-report.json)
```

Compare the checksum to the value in `ablation-manifest.json`. The report
records selected columns, fit settings, split and feature hashes, relative
checkpoints, and test bootstrap intervals. All variants use the same
train-only logistic configuration and threshold. Family removals also remove
their observed masks. The comparisons are exploratory and use the existing
observation-only sample with seven test repositories.

### Fixed ensemble and calibration comparison

Run after the baseline and temporal suites have published their calibrated
prediction artifacts from the same split and feature artifacts.

```bash
.venv/bin/python scripts/evaluate_fixed_ensemble.py data/processed \
  > data/processed/ensemble-ablation.json
```

The comparison averages the raw logistic, GRU, and Transformer
probabilities with equal weights. It fits a separate temperature for each
variant using the calibration split. The test report includes raw and
temperature-scaled metrics and repository-bootstrap intervals for raw scores.

### Temporal operating cutoffs

```bash
.venv/bin/python scripts/evaluate_temporal_cutoffs.py data/processed/research-from-raw \
  > data/processed/temporal-cutoffs.json
```

The script verifies and aligns saved temporal predictions, selects accuracy
and balanced-accuracy cutoffs on validation, and compares them with 0.50
on the existing exploratory test split.

## Temporal context ablation

Run the same temporal training pipeline at each context cap. Keep the target
stride, seed, and training settings fixed across the three runs.

```bash
for context in 32 64 128; do
  uv run --locked --extra temporal --extra training agentguard train temporal \
    --splits-dir data/processed/splits \
    --features-dir data/processed/features \
    --output-dir "data/processed/context-ablations/context-$context" \
    --max-context "$context" --stride 16 || break
done
```

Compare the raw pooled nonterminal validation and test metrics within each
architecture. Each directory includes the context policy, split and feature
hashes, checkpoints, predictions, calibration results, and a checksum manifest.
The Transformer also changes the size of its learned position table with
the context cap. Short runs can use less context than the configured cap.
The comparison uses a single seed and the existing exploratory test split.

### Shuffled history control

Run the following after the ordered 64-prefix experiment above. This fits
the same architectures with the same context cap, stride, and seed. A seeded
permutation reorders only rows strictly before the first target in each
window, during both fitting and scoring. Targets and their order are fixed.
Windows with fewer than two history rows cannot be shuffled. Each row still
contains its original prefix features, including cumulative state.

```bash
uv run --locked --extra temporal --extra training agentguard train temporal \
  --splits-dir data/processed/splits \
  --features-dir data/processed/features \
  --output-dir data/processed/context-ablations/shuffled-context-64 \
  --max-context 64 --stride 16 --shuffle-history
```

Compare raw pooled metrics in the ordered and shuffled temporal reports. The
fused logistic ablation report provides a per-prefix reference on the same
splits. Its model class differs from both temporal architectures.

### Three-seed replication

Run both arms at each seed. Use the same locked temporal environment across
the six runs and stop if any arm fails.

```bash
(
  set -e
  for seed in 42 43 44; do
    for arm in ordered shuffled; do
      arm_flags=()
      if [ "$arm" = shuffled ]; then arm_flags+=(--shuffle-history); fi
      uv run --locked --extra temporal --extra training agentguard train temporal \
        --splits-dir data/processed/splits \
        --features-dir data/processed/features \
        --output-dir "data/processed/history-replication/seed-$seed/$arm" \
        --max-context 64 --stride 16 --seed "$seed" "${arm_flags[@]}"
    done
  done
  python3 scripts/summarize_history_replication.py data/processed/history-replication \
    > data/processed/history-replication/summary.json
)
```

The summary verifies the experiment artifacts and compares scores within
each matched seed. Its standard deviations describe variation across those
seeds on one fixed test split. Repository-level uncertainty is reported
separately in each temporal report.

## Local release candidate

Run the source checks from a clean checkout and audit the generated
artifacts after reproducing or restoring them.

```bash
make test smoke lint
make dashboard-build dashboard-lint dashboard-test
make release-verify
```

The verifier checks the raw-to-model export, runtime parity, deployment
profiles, synthetic sandbox report, and cross-framework evidence against
their manifests. It also verifies that the independent pilot report
references its frozen cohort. The pilot had 15 tasks and one usable score.
A representative independent cohort and remote CI on the candidate remain
release requirements.

## Dashboard and Docker

```bash
make dashboard
export AGENTGUARD_API_TOKEN="$(openssl rand -hex 32)"
docker compose config --quiet
docker compose up --build
```

Docker image construction and startup require an available Docker daemon.
Compose configuration is not a substitute for a live container test.
