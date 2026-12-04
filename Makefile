.PHONY: test smoke data-import lint serve dashboard dashboard-build dashboard-lint dashboard-test

test:
	uv run --locked --extra api python -m unittest discover -s tests -v

smoke:
	uv run --locked python -m agentguard smoke

data-import:
	.venv/bin/agentguard data import --source nebius --limit 500 --seed 42

lint:
	uv run --locked ruff check src tests
	uv run --locked ruff format --check src tests

serve:
	uv run --locked --extra api agentguard serve

dashboard:
	cd frontend && npm run dev -- --host 127.0.0.1

dashboard-build:
	cd frontend && npm run build

dashboard-lint:
	cd frontend && npm run lint

dashboard-test:
	cd frontend && npm run test:e2e
