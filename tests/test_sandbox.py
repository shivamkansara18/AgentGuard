import unittest

from agentguard.runtime.scoring import RuntimePrediction
from agentguard.sandbox.experiments import run_paired_experiment
from agentguard.sandbox.simulator import (
    EvaluationTarget,
    SandboxTask,
    TaskRequest,
    build_tasks,
    run_episode,
)


class FixtureScorer:
    def __init__(self, *, recommendation="WARN", status="ok", ood=False):
        self.recommendation = recommendation
        self.status = status
        self.ood = ood

    def score(self, *, run_id, task_text, events):
        return RuntimePrediction(
            calibrated_risk=0.9,
            ood=self.ood,
            status=self.status,
            recommendation=self.recommendation,
            reasons=({"code": "ACTION_LOOP", "event_ids": [events[-1].event_id]},),
            model_version="fixture@v1",
            feature_version="1.0",
        )


class SandboxTests(unittest.TestCase):
    def test_task_generation_and_fault_schedule_are_deterministic(self):
        first = build_tasks(10, seed=7, fault_rate=0.5)
        second = build_tasks(10, seed=7, fault_rate=0.5)
        self.assertEqual(first, second)
        self.assertEqual(
            {task.request.family for task in first},
            {"locate", "reserve", "change_shipping", "cancel", "multi_step"},
        )

    def test_bounded_heuristic_recovers_transient_read_fault(self):
        task = build_tasks(1, seed=12, fault_rate=1.0)[0]
        control = run_episode(task, arm="control")
        heuristic = run_episode(task, arm="heuristic")
        self.assertFalse(control["success"])
        self.assertTrue(heuristic["success"])
        self.assertEqual(heuristic["intervention_count"], 1)
        self.assertEqual(heuristic["audit"][0]["applied_action"], "RETRY_SAFE")

    def test_learned_arm_does_not_replace_abstention_with_heuristic(self):
        task = build_tasks(1, seed=12, fault_rate=1.0)[0]
        abstaining = run_episode(
            task,
            arm="learned",
            scorer=FixtureScorer(status="abstain"),
        )
        self.assertFalse(abstaining["success"])
        self.assertEqual(abstaining["intervention_count"], 0)
        self.assertEqual(abstaining["audit"][0]["applied_action"], "NONE")
        self.assertEqual(abstaining["audit"][0]["model_version"], "fixture@v1")
        self.assertEqual(abstaining["audit"][0]["score_status"], "abstain")

        warning = run_episode(task, arm="learned", scorer=FixtureScorer())
        self.assertTrue(warning["success"])
        self.assertEqual(warning["intervention_count"], 1)

    def test_shipping_write_requires_explicit_confirmation(self):
        request = TaskRequest(
            task_id="synthetic-no-confirm",
            family="change_shipping",
            order_id="ORD-1",
            item_id="SKU-ALPHA",
            new_address="2 Fictional Way, Sim City",
            confirmation=False,
            task_text="Update the fictional order without confirmation.",
        )
        task = SandboxTask(
            request=request,
            evaluation=EvaluationTarget(
                family=request.family,
                order_id=request.order_id,
                item_id=request.item_id,
                new_address=request.new_address,
            ),
            seed=1,
            fault_action_index=None,
        )
        result = run_episode(task, arm="heuristic")
        self.assertFalse(result["success"])
        self.assertEqual(result["audit"][-1]["status"], "error")
        self.assertEqual(result["audit"][-1]["applied_action"], "STOP_SANDBOX")

    def test_injected_write_fault_is_never_retried(self):
        request = TaskRequest(
            task_id="synthetic-write-fault",
            family="reserve",
            order_id="ORD-2",
            item_id="SKU-ALPHA",
            new_address="2 Fictional Way, Sim City",
            confirmation=False,
            task_text="Reserve SKU-ALPHA for ORD-2.",
        )
        task = SandboxTask(
            request=request,
            evaluation=EvaluationTarget(
                family=request.family,
                order_id=request.order_id,
                item_id=request.item_id,
                new_address=request.new_address,
            ),
            seed=2,
            fault_action_index=2,
        )
        result = run_episode(task, arm="heuristic")
        self.assertFalse(result["success"])
        self.assertEqual(
            [entry["tool"] for entry in result["audit"]],
            [
                "lookup_order",
                "list_items",
                "reserve_item",
            ],
        )
        self.assertEqual(result["audit"][-1]["applied_action"], "STOP_SANDBOX")
        self.assertEqual(result["intervention_count"], 1)

    def test_paired_report_is_synthetic_and_learned_arm_is_explicitly_unavailable(self):
        report = run_paired_experiment(
            count=10,
            seed=4,
            fault_rate=1.0,
            bootstrap_resamples=100,
        )
        self.assertTrue(report["synthetic"])
        self.assertEqual(report["task_count"], 10)
        self.assertEqual(report["arm_summaries"]["learned"]["status"], "unavailable")
        self.assertEqual(
            report["paired_comparisons_vs_control"]["shadow"][
                "paired_success_difference"
            ],
            0.0,
        )
        self.assertGreater(
            report["arm_summaries"]["heuristic"]["successes"],
            report["arm_summaries"]["control"]["successes"],
        )
        self.assertEqual(
            report["paired_comparisons_vs_control"]["heuristic"]["paired_episodes"],
            10,
        )

    def test_paired_report_counts_learned_abstentions_and_ood_scores(self):
        report = run_paired_experiment(
            count=2,
            seed=4,
            fault_rate=0.0,
            scorer=FixtureScorer(status="abstain", ood=True),
            bootstrap_resamples=10,
        )

        learned = report["arm_summaries"]["learned"]
        self.assertEqual(learned["model_score_steps"], 0)
        self.assertGreater(learned["model_abstentions"], 0)
        self.assertEqual(learned["model_ood_steps"], learned["model_abstentions"])
        self.assertEqual(learned["model_versions"], ["fixture@v1"])
