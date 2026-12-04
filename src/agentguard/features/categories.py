"""Canonical categorical feature values."""

from __future__ import annotations

import re

CATEGORY_NAMES = ("event_kind", "tool_family")
UNKNOWN_CATEGORY = "<UNK>"


def normalize_tool_family(tool_name: str | None) -> str | None:
    if tool_name is None:
        return None
    normalized = re.sub(r"[^a-z0-9]+", "_", tool_name.casefold()).strip("_")
    if not normalized:
        return None
    return normalized[:64].rstrip("_") or None
