"""Small deterministic redaction helpers for text before persistence."""

from __future__ import annotations

import re

_PATTERNS = (
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*"), "Bearer [REDACTED]"),
    (
        re.compile(
            r"\b(?:sk|ghp|gho|github_pat)_[A-Za-z0-9_]{12,}\b"
            r"|\bsk-[A-Za-z0-9_-]{20,}\b",
            re.IGNORECASE,
        ),
        "[REDACTED_TOKEN]",
    ),
    (
        re.compile(
            r"(?i)\b(?:api[_-]?key|access[_-]?token|refresh[_-]?token|"
            r"token|password|secret)\s*[:=]\s*[^\s,;'\"}]+"
        ),
        "[REDACTED_SECRET]",
    ),
    (
        re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE),
        "[REDACTED_EMAIL]",
    ),
)


def redact_text(text: str, *, max_length: int = 65_536) -> str:
    """Mask common credential/email patterns and bound persisted text."""
    if max_length < 1:
        raise ValueError("max_length must be positive")
    redacted = text
    for pattern, replacement in _PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    if len(redacted) > max_length:
        redacted = redacted[:max_length]
    return redacted
