"""Paired synthetic sandbox evaluation with independent final-state checks."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any

from agentguard.sandbox.simulator import (
    SAFE_READ_TOOLS,
    Arm,
    SandboxTask,
    build_tasks,
    run_episode,
)

_ARMS: tuple[Arm, ...] = ("control", "shadow", "heuristic", "learned")


def run_paired_experiment(
    *,
    count: int = 200,
    seed: int = 42,
    fault_rate: float = 0.3,
    scorer: Any | None = None,
    task_factory: Callable[..., tuple[SandboxTask, ...]] = build_tasks,
    bootstrap_resamples: int = 1000,
) -> dict[str, Any]:
    """Compare identical deterministic tasks across isolated arm copies."""
    if bootstrap_resamples < 1:
        raise ValueError("bootstrap_resamples must be positive")
    tasks = task_factory(count, seed=seed, fault_rate=fault_rate)
    if len(tasks) != count:
        raise ValueError("task factory returned a different number of tasks")

    available_arms = tuple(
        arm for arm in _ARMS if arm != "learned" or scorer is not None
    )
    episodes: dict[str, list[dict[str, Any]]] = {arm: [] for arm in available_arms}
    for task in tasks:
        arm_order = list(available_arms)
        random.Random(seed + task.seed).shuffle(arm_order)
        for arm in arm_order:
            episodes[arm].append(
                run_episode(task, arm=arm, scorer=scorer if arm == "learned" else None)
            )

    arm_summaries = {arm: _summarize(episodes[arm]) for arm in available_arms}
    comparisons = {
        arm: _paired_comparison(
            episodes["control"],
            episodes[arm],
            seed=seed + index,
            bootstrap_resamples=bootstrap_resamples,
        )
        for index, arm in enumerate(available_arms)
        if arm != "control"
    }
    if scorer is None:
        arm_summaries["learned"] = {
            "status": "unavailable",
            "reason": "No verified runtime scorer was supplied; no heuristic substitute was used.",
            "model_score_steps": 0,
            "model_abstentions": 0,
            "model_ood_steps": 0,
            "model_versions": [],
        }

    task_results = []
    for index, task in enumerate(tasks):
        task_results.append(
            {
                "task_id": task.request.task_id,
                "family": task.request.family,
                "seed": task.seed,
                "fault_action_index": task.fault_action_index,
                "arms": {
                    arm: {
                        "success": episodes[arm][index]["success"],
                        "step_count": episodes[arm][index]["step_count"],
                        "intervention_count": episodes[arm][index][
                            "intervention_count"
                        ],
                        "audit": episodes[arm][index]["audit"],
                    }
                    for arm in available_arms
                },
            }
        )

    return {
        "schema_version": "agentguard.sandbox.experiment.v1",
        "synthetic": True,
        "seed": seed,
        "task_count": len(tasks),
        "fault_rate": fault_rate,
        "policy_config": {
            "version": "sandbox-policy.v1",
            "max_interventions_per_run": 2,
            "cooldown_steps": 3,
            "retry_safe_allowlist": sorted(SAFE_READ_TOOLS),
            "model_arm_requires_available_non_ood_score": True,
            "task_step_budget": 20,
        },
        "arm_summaries": arm_summaries,
        "paired_comparisons_vs_control": comparisons,
        "task_results": task_results,
        "limitations": [
            "Synthetic scripted-agent results are not public-data evidence.",
            "Paired bootstrap intervals describe this simulator/task generator only.",
            "Runtime cost, provider tokens, and external-agent latency are not measured.",
            "No learned arm runs unless a verified runtime scorer is supplied.",
        ],
    }


def _summarize(episodes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    successes = sum(episode["success"] for episode in episodes)
    model_audits = [
        audit
        for episode in episodes
        for audit in episode["audit"]
        if audit["score_status"] is not None
    ]
    return {
        "status": "evaluated",
        "episodes": len(episodes),
        "successes": successes,
        "failures": len(episodes) - successes,
        "success_rate": successes / len(episodes) if episodes else None,
        "interventions": sum(episode["intervention_count"] for episode in episodes),
        "interventions_per_episode": (
            sum(episode["intervention_count"] for episode in episodes) / len(episodes)
            if episodes
            else None
        ),
        "stopped_episodes": sum(episode["stopped"] for episode in episodes),
        "false_stops": sum(episode["false_stop"] for episode in episodes),
        "model_score_steps": sum(
            audit["score_status"] == "ok" and not audit["score_ood"]
            for audit in model_audits
        ),
        "model_abstentions": sum(
            audit["score_status"] != "ok" or audit["score_ood"]
            for audit in model_audits
        ),
        "model_ood_steps": sum(audit["score_ood"] is True for audit in model_audits),
        "model_versions": sorted(
            {audit["model_version"] for audit in model_audits if audit["model_version"]}
        ),
        "mean_steps": (
            sum(episode["step_count"] for episode in episodes) / len(episodes)
            if episodes
            else None
        ),
        "task_families": dict(
            sorted(Counter(episode["family"] for episode in episodes).items())
        ),
    }


def _paired_comparison(
    control: Sequence[dict[str, Any]],
    treatment: Sequence[dict[str, Any]],
    *,
    seed: int,
    bootstrap_resamples: int,
) -> dict[str, Any]:
    if len(control) != len(treatment):
        raise ValueError("paired arms must have equal episode counts")
    if any(
        left["task_id"] != right["task_id"]
        for left, right in zip(control, treatment, strict=True)
    ):
        raise ValueError("paired arms must use identical task IDs")
    if not control:
        raise ValueError("paired experiment must contain at least one episode")

    differences = [
        int(right["success"]) - int(left["success"])
        for left, right in zip(control, treatment, strict=True)
    ]
    control_failures = sum(not episode["success"] for episode in control)
    recovered = sum(
        not left["success"] and right["success"]
        for left, right in zip(control, treatment, strict=True)
    )
    harmed = sum(
        left["success"] and not right["success"]
        for left, right in zip(control, treatment, strict=True)
    )
    rng = random.Random(seed)
    bootstrap_differences = sorted(
        sum(rng.choice(differences) for _ in differences) / len(differences)
        for _ in range(bootstrap_resamples)
    )
    return {
        "paired_episodes": len(control),
        "paired_success_difference": sum(differences) / len(differences),
        "paired_bootstrap_95_ci": [
            bootstrap_differences[int((bootstrap_resamples - 1) * 0.025)],
            bootstrap_differences[int((bootstrap_resamples - 1) * 0.975)],
        ],
        "bootstrap_resamples": bootstrap_resamples,
        "recovered_control_failures": recovered,
        "control_failures": control_failures,
        "recovery_rate_among_control_failures": (
            recovered / control_failures if control_failures else None
        ),
        "harmed_control_successes": harmed,
    }
