"""Verify the checksummed engineering and research artifacts for the local candidate."""

import argparse
import json
from pathlib import Path

from agentguard.data.normalize import sha256_file

MANIFESTS = {
    "research-from-raw/manifest.json": "files",
    "cross-framework-synthetic/manifest.json": "artifacts",
    "external-verified-pilot/manifest.json": "artifacts",
    "observation-compose-profile/manifest.json": "artifacts",
    "compose-profile.manifest.json": "artifacts",
    "compose-encoder-profile.manifest.json": "artifacts",
    "ood-parity/manifest.json": "artifacts",
    "sandbox-experiment-learned.json.manifest.json": "report",
}


def artifact_entries(manifest: dict, field: str) -> dict[str, str]:
    if field == "report":
        return {manifest["report_path"]: manifest["report_sha256"]}
    entries = manifest[field]
    if isinstance(entries, list):
        result = {entry["path"]: entry["sha256"] for entry in entries}
        if len(result) != len(entries):
            raise ValueError("Manifest repeats an artifact path")
        return result
    return dict(entries)


def verify(root: Path) -> dict:
    root = root.resolve()
    entries = {}
    manifest_counts = {}
    for manifest_path, field in MANIFESTS.items():
        manifest = root / manifest_path
        checksums = artifact_entries(json.loads(manifest.read_text()), field)
        if not checksums:
            raise ValueError(f"Manifest has no artifacts: {manifest_path}")
        manifest_counts[manifest_path] = len(checksums)
        for name, expected in checksums.items():
            candidate = (manifest.parent / name).resolve()
            if not candidate.is_relative_to(manifest.parent) or not candidate.is_file():
                raise ValueError(
                    f"Missing or invalid artifact path: {manifest_path}: {name}"
                )
            actual = sha256_file(candidate)
            if actual != expected:
                raise ValueError(f"Artifact checksum mismatch: {manifest_path}: {name}")
            entries[candidate.relative_to(root).as_posix()] = actual
        entries[manifest_path] = sha256_file(manifest)

    parity = json.loads((root / "ood-parity/after.json").read_text())
    if parity["matched_prefixes"] < 1 or parity["disagreements"] != 0:
        raise ValueError("Offline and runtime OOD decisions did not match")
    external = json.loads((root / "external-verified-pilot/report.json").read_text())
    if external["cohort_sha256"] != entries["external-verified-pilot/cohort.json"]:
        raise ValueError("External pilot results do not match their frozen cohort")
    return {
        "format_version": 1,
        "scope": "local candidate artifact audit",
        "verified_files": len(entries),
        "manifest_artifact_counts": manifest_counts,
        "pilot": {
            "tasks": external["tasks"],
            "usable_scores": external["usable_scores"],
            "representative_release_evaluation": False,
        },
        "sha256": dict(sorted(entries.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_root", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.artifact_root), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
