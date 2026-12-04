"""Immutable source identifiers verified against public Hugging Face cards."""

NEBIUS_TRAJECTORIES = {
    "dataset": "nebius/SWE-agent-trajectories",
    "revision": "68195a1450865274106246d0d0296a1d6807b88e",
    "config": "default",
    "split": "train",
    "license": "CC-BY-4.0",
    "card_url": "https://huggingface.co/datasets/nebius/SWE-agent-trajectories",
}

NEBIUS_TASK_METADATA = {
    "dataset": "nebius/SWE-bench-extra",
    "revision": "11dcbfb30e19552df2a2f8030bd764adc95c92a5",
    "config": "default",
    "split": "train",
    "license": "CC-BY-4.0",
    "card_url": "https://huggingface.co/datasets/nebius/SWE-bench-extra",
}

# Deliberately conservative; repository licenses outside this set are skipped
# until their reuse conditions are reviewed and documented.
ALLOWED_REPOSITORY_LICENSES = frozenset(
    {
        "0BSD",
        "Apache-2.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "CC0-1.0",
        "ISC",
        "MIT",
        "Unlicense",
    }
)

_CANONICAL_LICENSES = {
    license_id.casefold(): license_id for license_id in ALLOWED_REPOSITORY_LICENSES
}


def canonical_license_id(license_id: str) -> str:
    """Normalize source capitalization while preserving unknown identifiers."""
    return _CANONICAL_LICENSES.get(license_id.strip().casefold(), license_id.strip())
