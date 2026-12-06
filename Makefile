.PHONY: release-verify demo test smoke data-import lint serve sandbox-experiment sandbox-export profile-runtime profile-api profile-repeat profile-preprocessing dashboard dashboard-build dashboard-lint dashboard-test

test:
	uv run --locked --extra api python -m unittest discover -s tests -v

smoke:
	uv run --locked python -m agentguard smoke

data-import:
	.venv/bin/agentguard data import --source nebius --limit 500 --seed 42

lint:
	uv run --locked ruff check src tests scripts
	uv run --locked ruff format --check src tests scripts

release-verify:
	uv run --locked python scripts/verify_release.py data/processed

demo:
	uv run --locked python scripts/demo.py

serve:
	uv run --locked --extra api agentguard serve

sandbox-experiment:
	uv run --locked python -m agentguard sandbox experiment --runs 200 --seed 42 --output data/processed/sandbox-experiment.json

sandbox-export:
	uv run --locked python -m agentguard sandbox experiment --runs 200 --seed 42 --output data/processed/sandbox-experiment.json --csv-output data/processed/sandbox-experiment.csv

profile-runtime:
	uv run --locked python -m agentguard profile runtime --model-dir data/processed/baselines --features-dir data/processed/features --iterations 100 --warmup 10 --output data/processed/runtime-profile.json

profile-api:
	uv run --locked python -m agentguard profile api --model-dir data/processed/baselines --features-dir data/processed/features --iterations 100 --warmup 10 --output data/processed/api-profile.json

profile-repeat:
	uv run --locked python -m agentguard profile repeat --model-dir data/processed/baselines --features-dir data/processed/features --runs 3 --iterations 100 --warmup 10 --output data/processed/repeat-profile.json

profile-preprocessing:
	uv run --locked python -m agentguard profile preprocessing --features-dir data/processed/features --iterations 100 --warmup 10 --output data/processed/preprocessing-profile.json

dashboard:
	cd frontend && npm run dev -- --host 127.0.0.1

dashboard-build:
	cd frontend && npm run build

dashboard-lint:
	cd frontend && npm run lint

dashboard-test:
	cd frontend && npm run test:e2e
