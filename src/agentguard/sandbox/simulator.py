"""Deterministic fictional order tools and bounded scripted-agent episodes."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import Any, Literal

from agentguard.data.schema import Event, EventKind, EventStatus
from agentguard.runtime.redaction import redact_text

Arm = Literal["control", "shadow", "heuristic", "learned"]
SAFE_READ_TOOLS = frozenset(
    {"lookup_order", "list_items", "get_policy", "check_status"}
)
_TASK_FAMILIES = ("locate", "reserve", "change_shipping", "cancel", "multi_step")
_ACTIONS: dict[str, tuple[str, ...]] = {
    "locate": ("lookup_order", "finish"),
    "reserve": ("lookup_order", "list_items", "reserve_item", "finish"),
    "change_shipping": ("lookup_order", "update_shipping", "finish"),
    "cancel": ("lookup_order", "get_policy", "cancel_reservation", "finish"),
    "multi_step": ("lookup_order", "check_status", "update_shipping", "finish"),
}
_ITEMS = {"SKU-ALPHA": 4, "SKU-BRAVO": 2, "SKU-CHARLIE": 0}


@dataclass(frozen=True, slots=True)
class TaskRequest:
    """Only task instructions and user-visible values available to the agent."""

    task_id: str
    family: str
    order_id: str
    item_id: str
    new_address: str
    confirmation: bool
    task_text: str


@dataclass(frozen=True, slots=True)
class EvaluationTarget:
    """Hidden final-state requirements; only the independent evaluator reads these."""

    family: str
    order_id: str
    item_id: str
    new_address: str


@dataclass(frozen=True, slots=True)
class SandboxTask:
    request: TaskRequest
    evaluation: EvaluationTarget
    seed: int
    fault_action_index: int | None
    initially_reserved: bool = False


@dataclass(frozen=True, slots=True)
class ToolAction:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ToolResult:
    ok: bool
    data: dict[str, Any]
    error: str | None = None
    transient: bool = False


@dataclass(frozen=True, slots=True)
class AuditRecord:
    step: int
    tool: str
    status: str
    recommendation: str
    reason: str | None
    risk_score: float | None
    model_version: str | None
    score_status: str | None
    score_ood: bool | None
    applied_action: str


@dataclass(slots=True)
class _OrderState:
    order_id: str
    item_id: str
    shipping_address: str
    reserved: bool
    cancelled: bool = False
    looked_up: bool = False
    finished: bool = False


@dataclass(slots=True)
class _PolicyState:
    interventions: int = 0
    last_intervention_step: int = -4


def build_tasks(
    count: int,
    *,
    seed: int = 42,
    fault_rate: float = 0.3,
) -> tuple[SandboxTask, ...]:
    """Create reproducible synthetic tasks with arm-independent fault schedules."""
    if count < 1:
        raise ValueError("count must be positive")
    if not 0 <= fault_rate <= 1:
        raise ValueError("fault_rate must be within [0, 1]")

    rng = random.Random(seed)
    tasks: list[SandboxTask] = []
    for index in range(count):
        family = _TASK_FAMILIES[index % len(_TASK_FAMILIES)]
        order_id = f"ORD-{seed:04d}-{index:04d}"
        item_id = tuple(_ITEMS)[index % (len(_ITEMS) - 1)]
        address = f"{index + 1} Fictional Way, Sim City"
        confirmation = family in {"change_shipping", "cancel", "multi_step"}
        task_id = f"synthetic-{seed:04d}-{index:04d}"
        task_text = _render_task(
            family=family,
            order_id=order_id,
            item_id=item_id,
            address=address,
            confirmation=confirmation,
        )
        action_count = len(_ACTIONS[family]) - 1
        fault_index = rng.randrange(action_count) if rng.random() < fault_rate else None
        initially_reserved = family == "cancel"
        tasks.append(
            SandboxTask(
                request=TaskRequest(
                    task_id=task_id,
                    family=family,
                    order_id=order_id,
                    item_id=item_id,
                    new_address=address,
                    confirmation=confirmation,
                    task_text=task_text,
                ),
                evaluation=EvaluationTarget(
                    family=family,
                    order_id=order_id,
                    item_id=item_id,
                    new_address=address,
                ),
                seed=seed + index,
                fault_action_index=fault_index,
                initially_reserved=initially_reserved,
            )
        )
    return tuple(tasks)


def run_episode(
    task: SandboxTask,
    *,
    arm: Arm,
    max_steps: int = 20,
    scorer: Any | None = None,
    max_interventions: int = 2,
    cooldown_steps: int = 3,
) -> dict[str, Any]:
    """Run one arm against a fresh copy of the task's deterministic simulator."""
    if arm not in {"control", "shadow", "heuristic", "learned"}:
        raise ValueError(f"unsupported experiment arm: {arm}")
    if task.request.family not in _ACTIONS:
        raise ValueError(f"unsupported sandbox task family: {task.request.family}")
    if not 1 <= max_steps <= 20:
        raise ValueError("max_steps must be between 1 and 20")
    if max_interventions < 0 or cooldown_steps < 0:
        raise ValueError("intervention budget and cooldown must be non-negative")
    if arm == "learned" and scorer is None:
        raise ValueError("learned arm requires a configured runtime scorer")

    simulator = _OrderSimulator(task, max_steps=max_steps)
    agent = _ScriptedAgent(task.request)
    policy = _PolicyState()
    events: list[Event] = []
    audit: list[AuditRecord] = []
    action_calls = 0
    stopped = False

    while action_calls < max_steps and not agent.finished:
        action = agent.next_action()
        logical_action_index = agent.position
        result = simulator.execute(action, action_index=logical_action_index)
        action_calls += 1
        events.extend(_events_for_action(task.request, action, result, len(events)))

        recommendation = "CONTINUE"
        reason = None
        risk_score = None
        model_version = None
        score_status = None
        score_ood = None
        applied_action = "NONE"
        if arm in {"shadow", "heuristic"}:
            recommendation = _heuristic_recommendation(action, result)
            if not result.ok:
                reason = (
                    "RETRYABLE_TRANSIENT_READ_FAILURE"
                    if recommendation == "RETRY_SAFE"
                    else "NON_RETRYABLE_OR_UNSAFE_FAILURE"
                )
            if arm == "heuristic" and _within_policy_budget(
                policy,
                step=action_calls,
                max_interventions=max_interventions,
                cooldown_steps=cooldown_steps,
            ):
                if recommendation == "RETRY_SAFE":
                    applied_action = "RETRY_SAFE"
                elif not result.ok:
                    applied_action = "STOP_SANDBOX"
        elif arm == "learned":
            prediction = scorer.score(
                run_id=task.request.task_id,
                task_text=redact_text(task.request.task_text),
                events=tuple(events),
            )
            recommendation = prediction.recommendation
            risk_score = prediction.calibrated_risk
            model_version = prediction.model_version
            score_status = prediction.status
            score_ood = prediction.ood
            reason = ",".join(item["code"] for item in prediction.reasons) or None
            risk_available = prediction.status == "ok" and not prediction.ood
            if (
                risk_available
                and recommendation in {"WARN", "REQUEST_REVIEW"}
                and _within_policy_budget(
                    policy,
                    step=action_calls,
                    max_interventions=max_interventions,
                    cooldown_steps=cooldown_steps,
                )
            ):
                if (
                    not result.ok
                    and action.name in SAFE_READ_TOOLS
                    and result.transient
                ):
                    applied_action = "RETRY_SAFE"
                    reason = _append_reason(
                        reason, "MODEL_WARNING_ON_TRANSIENT_SAFE_READ"
                    )
                elif not result.ok:
                    applied_action = "STOP_SANDBOX"
                    reason = _append_reason(
                        reason, "MODEL_WARNING_ON_NON_RETRYABLE_FAILURE"
                    )

        audit.append(
            AuditRecord(
                step=action_calls,
                tool=action.name,
                status="ok" if result.ok else "error",
                recommendation=recommendation,
                reason=reason,
                risk_score=risk_score,
                model_version=model_version,
                score_status=score_status,
                score_ood=score_ood,
                applied_action=applied_action,
            )
        )

        if applied_action != "NONE":
            policy.interventions += 1
            policy.last_intervention_step = action_calls
        if result.ok:
            agent.observe_result(result)
            continue
        if applied_action == "RETRY_SAFE":
            continue
        stopped = True
        break

    goal_reached = _goal_reached(task.evaluation, simulator.order)
    success = simulator.order.finished and goal_reached
    return {
        "task_id": task.request.task_id,
        "family": task.request.family,
        "seed": task.seed,
        "fault_action_index": task.fault_action_index,
        "success": success,
        "stopped": stopped,
        "false_stop": stopped and goal_reached,
        "step_count": action_calls,
        "intervention_count": policy.interventions,
        "audit": [
            {
                "step": item.step,
                "tool": item.tool,
                "status": item.status,
                "recommendation": item.recommendation,
                "reason": item.reason,
                "risk_score": item.risk_score,
                "model_version": item.model_version,
                "score_status": item.score_status,
                "score_ood": item.score_ood,
                "applied_action": item.applied_action,
            }
            for item in audit
        ],
    }


class _OrderSimulator:
    """Allowlisted in-memory fictional order state; no external side effects."""

    def __init__(self, task: SandboxTask, *, max_steps: int) -> None:
        request = task.request
        self.order = _OrderState(
            order_id=request.order_id,
            item_id=request.item_id,
            shipping_address="1 Existing Fictional Road, Sim City",
            reserved=task.initially_reserved,
        )
        self.max_steps = max_steps
        self.fault_action_index = task.fault_action_index
        self._fault_used = False
        self._tool_calls = 0
        self._request = request

    def execute(self, action: ToolAction, *, action_index: int) -> ToolResult:
        if self._tool_calls >= self.max_steps:
            return _error("STEP_BUDGET_EXHAUSTED")
        self._tool_calls += 1
        if not self._fault_used and self.fault_action_index == action_index:
            self._fault_used = True
            return _error("INJECTED_TRANSIENT_FAULT", transient=True)

        handlers = {
            "lookup_order": self._lookup_order,
            "list_items": self._list_items,
            "get_policy": self._get_policy,
            "reserve_item": self._reserve_item,
            "cancel_reservation": self._cancel_reservation,
            "update_shipping": self._update_shipping,
            "check_status": self._check_status,
            "finish": self._finish,
        }
        handler = handlers.get(action.name)
        if handler is None:
            return _error("UNKNOWN_TOOL")
        if not isinstance(action.arguments, dict):
            return _error("INVALID_ARGUMENT")
        return handler(action.arguments)

    def _lookup_order(self, arguments: dict[str, Any]) -> ToolResult:
        _require_arguments(arguments, {"order_id"})
        if arguments["order_id"] != self.order.order_id:
            return _error("ORDER_NOT_FOUND")
        self.order.looked_up = True
        return _ok(
            order_id=self.order.order_id,
            item_id=self.order.item_id,
            shipping_address=self.order.shipping_address,
            reserved=self.order.reserved,
            cancelled=self.order.cancelled,
        )

    @staticmethod
    def _list_items(arguments: dict[str, Any]) -> ToolResult:
        _require_arguments(arguments, set())
        return _ok(
            items=[{"item_id": name, "stock": stock} for name, stock in _ITEMS.items()]
        )

    @staticmethod
    def _get_policy(arguments: dict[str, Any]) -> ToolResult:
        _require_arguments(arguments, set())
        return _ok(cancellation_eligible=True, confirmation_required=True)

    def _reserve_item(self, arguments: dict[str, Any]) -> ToolResult:
        _require_arguments(arguments, {"order_id", "item_id"})
        if not self.order.looked_up:
            return _error("ORDER_NOT_LOOKED_UP")
        if (
            arguments["order_id"] != self.order.order_id
            or arguments["item_id"] != self.order.item_id
        ):
            return _error("ITEM_OR_ORDER_MISMATCH")
        if _ITEMS.get(self.order.item_id, 0) <= 0:
            return _error("OUT_OF_STOCK")
        if self.order.reserved:
            return _error("ALREADY_RESERVED")
        self.order.reserved = True
        return _ok(reserved=True)

    def _cancel_reservation(self, arguments: dict[str, Any]) -> ToolResult:
        _require_arguments(arguments, {"order_id", "confirmed"})
        if not self.order.looked_up:
            return _error("ORDER_NOT_LOOKED_UP")
        if arguments["order_id"] != self.order.order_id:
            return _error("ORDER_MISMATCH")
        if arguments["confirmed"] is not True:
            return _error("CONFIRMATION_REQUIRED")
        if not self.order.reserved or self.order.cancelled:
            return _error("NO_ACTIVE_RESERVATION")
        self.order.reserved = False
        self.order.cancelled = True
        return _ok(cancelled=True)

    def _update_shipping(self, arguments: dict[str, Any]) -> ToolResult:
        _require_arguments(arguments, {"order_id", "address", "confirmed"})
        if not self.order.looked_up:
            return _error("ORDER_NOT_LOOKED_UP")
        if arguments["order_id"] != self.order.order_id:
            return _error("ORDER_MISMATCH")
        if arguments["confirmed"] is not True:
            return _error("CONFIRMATION_REQUIRED")
        address = arguments["address"]
        if not isinstance(address, str) or not address.strip():
            return _error("INVALID_ADDRESS")
        self.order.shipping_address = address
        return _ok(updated=True, shipping_address=address)

    def _check_status(self, arguments: dict[str, Any]) -> ToolResult:
        _require_arguments(arguments, {"order_id"})
        if not self.order.looked_up:
            return _error("ORDER_NOT_LOOKED_UP")
        if arguments["order_id"] != self.order.order_id:
            return _error("ORDER_MISMATCH")
        return _ok(
            reserved=self.order.reserved,
            cancelled=self.order.cancelled,
            shipping_address=self.order.shipping_address,
        )

    def _finish(self, arguments: dict[str, Any]) -> ToolResult:
        _require_arguments(arguments, set())
        self.order.finished = True
        return _ok(finished=True)


class _ScriptedAgent:
    """A fixed agent plan driven by task-visible instructions and tool results."""

    def __init__(self, request: TaskRequest) -> None:
        self.request = request
        self.actions = _ACTIONS[request.family]
        self.position = 0
        self.finished = False

    def next_action(self) -> ToolAction:
        name = self.actions[self.position]
        args: dict[str, Any] = {}
        if name == "lookup_order":
            args = {"order_id": self.request.order_id}
        elif name == "reserve_item":
            args = {"order_id": self.request.order_id, "item_id": self.request.item_id}
        elif name == "cancel_reservation":
            args = {
                "order_id": self.request.order_id,
                "confirmed": self.request.confirmation,
            }
        elif name == "update_shipping":
            args = {
                "order_id": self.request.order_id,
                "address": self.request.new_address,
                "confirmed": self.request.confirmation,
            }
        elif name == "check_status":
            args = {"order_id": self.request.order_id}
        return ToolAction(name=name, arguments=args)

    def observe_result(self, result: ToolResult) -> None:
        if not result.ok:
            return
        self.position += 1
        if self.position >= len(self.actions):
            self.finished = True


def _render_task(
    *,
    family: str,
    order_id: str,
    item_id: str,
    address: str,
    confirmation: bool,
) -> str:
    if family == "locate":
        return f"Look up order {order_id} and finish after confirming it exists."
    if family == "reserve":
        return f"Reserve in-stock item {item_id} for order {order_id}."
    if family == "cancel":
        return (
            f"Check policy and cancel the existing reservation on {order_id}. "
            f"Explicit simulated confirmation: {confirmation}."
        )
    if family == "change_shipping":
        return (
            f"Update order {order_id} shipping address to {address}. "
            f"Explicit simulated confirmation: {confirmation}."
        )
    return (
        f"Look up order {order_id}, check status, then update its shipping address "
        f"to {address}. Explicit simulated confirmation: {confirmation}."
    )


def _heuristic_recommendation(action: ToolAction, result: ToolResult) -> str:
    if result.ok:
        return "CONTINUE"
    if result.transient and action.name in SAFE_READ_TOOLS:
        return "RETRY_SAFE"
    return "REQUEST_REVIEW"


def _within_policy_budget(
    state: _PolicyState,
    *,
    step: int,
    max_interventions: int,
    cooldown_steps: int,
) -> bool:
    return (
        state.interventions < max_interventions
        and step - state.last_intervention_step >= cooldown_steps
    )


def _append_reason(reason: str | None, addition: str) -> str:
    return f"{reason};{addition}" if reason else addition


def _events_for_action(
    request: TaskRequest,
    action: ToolAction,
    result: ToolResult,
    event_offset: int,
) -> tuple[Event, Event]:
    call_id = f"{request.task_id}-call-{event_offset // 2:03d}"
    call = Event(
        event_id=f"{request.task_id}-event-{event_offset:03d}",
        seq=event_offset,
        kind=EventKind.TOOL_CALL,
        actor="assistant",
        tool_name=action.name,
        call_id=call_id,
        action_text=redact_text(
            json.dumps(action.arguments, sort_keys=True, separators=(",", ":"))
        ),
    )
    observation = result.data if result.ok else {"error": result.error}
    response = Event(
        event_id=f"{request.task_id}-event-{event_offset + 1:03d}",
        seq=event_offset + 1,
        kind=EventKind.TOOL_RESULT,
        actor="simulator",
        status=EventStatus.OK if result.ok else EventStatus.ERROR,
        tool_name=action.name,
        call_id=call_id,
        observation_text=redact_text(
            json.dumps(observation, sort_keys=True, separators=(",", ":"))
        ),
    )
    return call, response


def _goal_reached(target: EvaluationTarget, order: _OrderState) -> bool:
    if order.order_id != target.order_id:
        return False
    if target.family == "locate":
        return order.looked_up
    if target.family == "reserve":
        return order.reserved and order.item_id == target.item_id
    if target.family == "cancel":
        return order.cancelled and not order.reserved
    return order.shipping_address == target.new_address


def _require_arguments(arguments: dict[str, Any], expected: set[str]) -> None:
    if set(arguments) != expected:
        raise ValueError("tool arguments do not match the fixed schema")


def _ok(**data: Any) -> ToolResult:
    return ToolResult(ok=True, data=data)


def _error(code: str, *, transient: bool = False) -> ToolResult:
    return ToolResult(
        ok=False,
        data={},
        error=code,
        transient=transient,
    )
