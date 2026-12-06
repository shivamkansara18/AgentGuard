# Local deployment notes

## Default deployment

The Docker Compose stack exposes the API and dashboard only on loopback:

- Dashboard: `127.0.0.1:8080`
- API: `127.0.0.1:8000`

Generate a 64-character hexadecimal bearer token before starting Compose.

```bash
export AGENTGUARD_API_TOKEN="$(openssl rand -hex 32)"
docker compose up --build --wait
```

The API listens on the container network and requires the token for direct
requests other than `/health/live`. The nginx dashboard supplies the token to
the API on behalf of local browser requests. Access to the dashboard port
therefore grants access to the API routes it proxies.

The API container starts without a model. It remains usable for health checks,
replay fixtures, and synthetic sandbox experiments, but event scoring is
unavailable until verified model and feature artifacts are mounted.

## Health

- `/health/live` returns liveness even when no model is loaded.
- `/health/ready` requires a loaded runtime scorer.
- Container health checks never execute model data or sandbox commands.

## Data persistence

Compose stores SQLite runtime data in the `agentguard-data` named volume.
Back up that volume before migration or deletion. The project does not define
automatic cloud backup or external retention. Runs stay in the local database
until the operator removes the database or volume. Removing a volume also
removes its replay, outcome, and experiment records. Generated reports and
SDK offline logs are separate files with their own lifetimes.

## Model mounting

Use the model overlay to mount matching baseline and feature directories
read-only. Set `AGENTGUARD_MODEL_DIR` and `AGENTGUARD_FEATURES_DIR` to
override the default locations under `data/processed/`. Compose waits for
the API's authenticated readiness endpoint, which requires a loaded scorer.

```bash
export AGENTGUARD_API_TOKEN="$(openssl rand -hex 32)"
docker compose -f docker-compose.yml -f docker-compose.model.yml up --build --wait
```

## Synthetic deployment profile

From a dedicated local stack on the default loopback ports, run:

```bash
python3 scripts/profile_compose.py > data/processed/compose-profile.json
```

The profile sends a fictional two-event run through nginx at concurrency
levels 1, 4, and 16. Its event HTTP timings include proxying, persistence,
and scoring. The server-side score timing also includes loading the prefix
from SQLite. Stored events and scores are verified after each timed batch.
The first fixture is timed after readiness and excludes image build and
container startup. The encoder is disabled. This is a synthetic engineering
measurement on a single local Docker host.

## Encoder-enabled profile

Add the encoder overlay to install the locked embedding dependencies and
load the pinned MiniLM model on CPU. The Linux PyTorch dependency set
includes several gigabytes of wheels. The first startup downloads the
public model to the stack's named volume.

```bash
docker compose -f docker-compose.yml -f docker-compose.model.yml \
  -f docker-compose.encoder.yml up --build --wait --wait-timeout 240
python3 scripts/profile_compose.py --include-unique-text --allow-all-abstain \
  > data/processed/compose-encoder-profile.json
```

Use a freshly started scorer. The profiler measures repeated text after
warming the encoder cache, then uses a distinct task, action, and observation
for each run to exercise cache misses. Related events within a run can
still reuse embeddings. The profile records abstentions alongside usable
scores at each concurrency. Each request must return a score from the
loaded classifier even when every event in a batch is out of distribution.

## Held-out observation profile

Use a dedicated encoder-enabled stack and the pinned normalized Nebius
sample. The profiler verifies source revisions, repository licenses, and
split hashes before replay. It submits the task text and up to 16
nonterminal environment observations per test run over the loopback proxy.
It omits outcomes and verifies stored event and score sequences without
including observation text in the report. Start a fresh API process for
each concurrency level to clear the in-memory embedding cache.

```bash
mkdir -p data/processed/observation-compose-profile
python3 scripts/profile_observation_sample.py --concurrency 1 --event-cap 16 \
  > data/processed/observation-compose-profile/concurrency-1.json
```

Run the profiler from the project Python environment. Repeat with
concurrency 4 and 16 after restarting the API between runs. The sample is
observation-only and comes from one framework. The report measures serving
behavior on this sample.

### Offline and runtime OOD parity

Compare a deployment report to the checksum-verified baseline predictions
for the matching held-out prefixes:

```bash
python3 scripts/audit_ood_parity.py \
  data/processed/observation-compose-profile/concurrency-1.json
```

Use the path to the newly generated deployment report when validating a
runtime change. The audit aligns each observed prefix to the offline
prediction and reports disagreements in the OOD decision. The runtime
computes missing-mask rates with the same float32 rounding used to fit
the persisted offline cutoffs.

## Security and limitations

- Keep the service bound to loopback unless bearer auth and a reviewed reverse
  proxy are configured.
- SQLite named-volume persistence is local-first; it is not a production database.
- The dashboard/API do not execute trace text or external tools.
- Local Docker Desktop verification covered build, startup, proxy routing,
  direct API authentication, and SQLite persistence across an API restart.
  Model-backed profiles through nginx cover synthetic traffic with and
  without MiniLM. The held-out profile covers the existing observation-only
  sample. Broader deployment benchmarks remain open.
