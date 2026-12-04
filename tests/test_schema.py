import unittest

from agentguard.data.schema import Event, EventKind, EventStatus, Outcome, Trace


def make_trace(events: tuple[Event, ...]) -> Trace:
    return Trace(
        run_id="run-1",
        task_id="task-1",
        task_text="Synthetic task",
        events=events,
        outcome=Outcome.UNKNOWN,
        synthetic=True,
    )


class TraceSchemaTests(unittest.TestCase):
    def test_accepts_ordered_events_and_separate_outcome(self) -> None:
        trace = make_trace(
            (
                Event("e0", 0, EventKind.TOOL_CALL, "assistant", EventStatus.OK),
                Event("e1", 1, EventKind.TOOL_RESULT, "tool", EventStatus.ERROR),
            )
        )
        self.assertEqual(trace.outcome, Outcome.UNKNOWN)
        self.assertEqual([event.seq for event in trace.events], [0, 1])

    def test_rejects_sequence_gaps(self) -> None:
        with self.assertRaisesRegex(ValueError, "contiguous"):
            make_trace((Event("e1", 1, EventKind.TOOL_RESULT, "tool"),))

    def test_rejects_duplicate_event_ids(self) -> None:
        with self.assertRaisesRegex(ValueError, "unique"):
            make_trace(
                (
                    Event("same", 0, EventKind.TOOL_CALL, "assistant"),
                    Event("same", 1, EventKind.TOOL_RESULT, "tool"),
                )
            )

    def test_rejects_oversized_observation(self) -> None:
        with self.assertRaisesRegex(ValueError, "64 KiB"):
            Event(
                "e0",
                0,
                EventKind.TOOL_RESULT,
                "tool",
                observation_text="x" * 65_537,
            )
