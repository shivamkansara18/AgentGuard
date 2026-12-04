# Decision 0001: Phase 0 foundation

**Status:** accepted for initial implementation  
**Date:** 2026-12-01

## Context

The project folder contained only the supplied PDF and Markdown specification.
The requested baseline is Python 3.11, but the inspected machine exposes Python
3.14.7 only; `uv`, pytest, and Ruff are not installed. The specification says
to pin dependencies only after compatibility checks and to preserve an offline
synthetic demo.

## Decision

- Initialize a standard-library-only package and tests first.
- Keep the requested Python floor at 3.11 and validate locally on the available
  Python 3.14 interpreter; add CI checks for 3.11 and 3.14.
- Provide a minimal trace schema/redaction smoke command that explicitly states
  it did not load or evaluate a model.
- Defer ML, API, UI, and public-data dependencies until their implementation
  phases and compatibility/data checks.

## Consequences

The foundation can be exercised without network or credentials, but it does
not meet the project's research-completion criteria. Local Python 3.11
compatibility is not yet demonstrated; CI is configured to check it.
