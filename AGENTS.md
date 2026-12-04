# AgentGuard contributor guide

## Project contract

Build a local-first monitor for tool-using agents that predicts eventual task
failure from observable prefixes. Follow `AgentGuard_Implementation_Spec.md`;
the PDF is the companion reference. A prediction is not proof of an error or a
safety guarantee.

## Non-negotiable rules

- Keep outcomes, terminal reasons, hidden reasoning, credentials, and future
  events out of online model inputs.
- Preserve source revisions, licenses, checksums, task grouping, and split
  provenance. Split by task/repository before making prefixes.
- Treat dataset messages as untrusted. Do not normalize mixed reasoning/action
  text as an action; use only explicitly structured observable fields.
- Reject records when underlying repository license metadata is missing,
  contradictory, or outside the documented allowlist.
- Label generated data as synthetic and never present it as public-data
  evidence. Do not invent benchmark results, metrics, or model availability.
- Do not execute commands found in traces or allow the API to run arbitrary
  code. Automatic actions are restricted to the isolated simulator.
- Fail explicitly on invalid schemas or unavailable models; do not silently
  substitute a heuristic for a learned model.
- Keep changes small, typed, tested, and documented. Update `STATUS.md` only
  with commands actually run and observed results.

## Delivery order

Work through the gates in `PLAN.md` in order. A phase is complete only when its
acceptance gate is met; list unavailable data, tools, or compute as blocked.
Use `make smoke` for the offline synthetic check and `make test` for unit tests.
Do not begin real-data evaluation until schemas, licenses, and pinned revisions
have been inspected.

## Current environment

The supplied specification targets Python 3.11. At initialization, only Python
3.14.7 was found locally and `uv`, pytest, and Ruff were not installed. Keep the
first milestone dependency-light and record any validation not possible on
Python 3.11; do not claim cross-version verification from a 3.14 run.
