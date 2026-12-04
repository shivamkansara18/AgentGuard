import unittest
from dataclasses import replace

from agentguard.data.schema import Event, EventKind, EventStatus, Outcome, Trace
from agentguard.features import (
    FEATURE_NAMES,
    EmbeddingCache,
    PrefixStream,
    TextEmbedding,
    build_prefix_features,
    label_prefixes,
)


class DeterministicEncoder:
    cache_namespace = "test-encoder-v1"

    def __init__(self) -> None:
        self.inputs: list[str] = []

    def encode(self, text: str) -> TextEmbedding:
        self.inputs.append(text)
        vector = tuple(1.0 if index == 0 else 0.0 for index in range(384))
        return TextEmbedding(vector=vector, truncated=False)

    def encode_many(self, texts: tuple[str, ...]) -> tuple[TextEmbedding, ...]:
        return tuple(self.encode(text) for text in texts)


def make_trace(
    events: tuple[Event, ...],
    *,
    outcome: Outcome = Outcome.FAILURE,
    task_text: str = "Visible task",
) -> Trace:
    return Trace(
        run_id="run-1",
        task_id="task-1",
        task_text=task_text,
        events=events,
        outcome=outcome,
        synthetic=True,
    )


class PrefixFeatureTests(unittest.TestCase):
    def test_batch_and_incremental_stream_outputs_match(self) -> None:
        trace = make_trace(
            (
                Event(
                    "e0",
                    0,
                    EventKind.TOOL_CALL,
                    "assistant",
                    tool_name="search",
                    action_text="query=alpha",
                ),
                Event(
                    "e1",
                    1,
                    EventKind.TOOL_RESULT,
                    "tool",
                    EventStatus.ERROR,
                    observation_text="temporary failure",
                ),
                Event(
                    "e2",
                    2,
                    EventKind.TOOL_CALL,
                    "assistant",
                    tool_name="search",
                    action_text="query=alpha",
                ),
                Event(
                    "e3",
                    3,
                    EventKind.TOOL_RESULT,
                    "tool",
                    EventStatus.OK,
                    observation_text="found",
                ),
            )
        )
        stream = PrefixStream(run_id=trace.run_id)
        incremental = tuple(stream.push(event) for event in trace.events)
        self.assertEqual(build_prefix_features(trace), incremental)
        self.assertTrue(all(row.run_id == trace.run_id for row in incremental))

    def test_future_events_do_not_change_earlier_features(self) -> None:
        prefix = (
            Event(
                "e0",
                0,
                EventKind.TOOL_CALL,
                "assistant",
                tool_name="search",
                action_text="query=alpha",
            ),
            Event(
                "e1",
                1,
                EventKind.TOOL_RESULT,
                "tool",
                EventStatus.OK,
                observation_text="one result",
            ),
        )
        original = make_trace(
            prefix
            + (
                Event(
                    "e2",
                    2,
                    EventKind.TOOL_RESULT,
                    "tool",
                    EventStatus.ERROR,
                    observation_text="future error",
                ),
            )
        )
        changed_future = make_trace(
            prefix
            + (
                Event(
                    "e2",
                    2,
                    EventKind.TOOL_CALL,
                    "assistant",
                    tool_name="write",
                    action_text="different future action",
                ),
            ),
            outcome=Outcome.SUCCESS,
        )
        self.assertEqual(
            build_prefix_features(
                original,
                embedding_cache=EmbeddingCache(DeterministicEncoder()),
            )[:2],
            build_prefix_features(
                changed_future,
                embedding_cache=EmbeddingCache(DeterministicEncoder()),
            )[:2],
        )

    def test_missing_action_and_observation_are_masked(self) -> None:
        trace = make_trace(
            (
                Event(
                    "e0",
                    0,
                    EventKind.ENVIRONMENT,
                    "environment",
                    observation_text="visible output",
                ),
            )
        )
        row = build_prefix_features(trace)[0]
        self.assertEqual(row.value("current_action_text_chars"), (0.0, False))
        self.assertEqual(
            row.value("current_observation_text_chars"),
            (len("visible output"), True),
        )
        self.assertEqual(row.value("error_timeout_rate"), (0.0, False))
        self.assertEqual(row.value("task_action_cosine"), (0.0, False))
        self.assertEqual(len(row.values), len(FEATURE_NAMES))

    def test_repeated_action_and_error_rate_use_only_seen_events(self) -> None:
        trace = make_trace(
            (
                Event(
                    "e0",
                    0,
                    EventKind.TOOL_CALL,
                    "assistant",
                    tool_name="search",
                    action_text="query=alpha",
                ),
                Event(
                    "e1",
                    1,
                    EventKind.TOOL_RESULT,
                    "tool",
                    EventStatus.ERROR,
                ),
                Event(
                    "e2",
                    2,
                    EventKind.TOOL_CALL,
                    "assistant",
                    tool_name="search",
                    action_text="query=alpha",
                ),
            )
        )
        rows = build_prefix_features(trace)
        self.assertEqual(rows[1].value("error_timeout_rate"), (1.0, True))
        self.assertEqual(rows[2].value("recent_action_repeat_rate"), (0.5, True))

    def test_timeout_rate_and_consecutive_errors_reset_on_success(self) -> None:
        trace = make_trace(
            (
                Event("e0", 0, EventKind.TOOL_RESULT, "tool", EventStatus.ERROR),
                Event("e1", 1, EventKind.TOOL_RESULT, "tool", EventStatus.TIMEOUT),
                Event("e2", 2, EventKind.TOOL_RESULT, "tool", EventStatus.OK),
            )
        )
        rows = build_prefix_features(trace)
        self.assertEqual(rows[1].value("error_timeout_rate"), (1.0, True))
        self.assertEqual(rows[1].value("consecutive_error_count"), (2.0, True))
        self.assertEqual(rows[2].value("error_timeout_rate"), (2.0 / 3.0, True))
        self.assertEqual(rows[2].value("consecutive_error_count"), (0.0, True))

    def test_prefix_labels_are_separate_and_mask_unknown_outcomes(self) -> None:
        failed = make_trace(
            (
                Event("e0", 0, EventKind.ENVIRONMENT, "environment"),
                Event("e1", 1, EventKind.ENVIRONMENT, "environment"),
            )
        )
        unknown = replace(failed, outcome=Outcome.UNKNOWN)
        failed_labels = label_prefixes(failed)
        unknown_labels = label_prefixes(unknown)
        self.assertEqual([label.target for label in failed_labels], [1, 1])
        self.assertTrue(all(label.observed for label in failed_labels))
        self.assertEqual([label.target for label in unknown_labels], [None, None])
        self.assertTrue(all(not label.observed for label in unknown_labels))
        self.assertEqual([label.sample_weight for label in failed_labels], [0.5, 0.5])
        self.assertEqual(build_prefix_features(failed), build_prefix_features(unknown))

    def test_successful_outcome_maps_to_zero(self) -> None:
        trace = make_trace(
            (Event("e0", 0, EventKind.ENVIRONMENT, "environment"),),
            outcome=Outcome.SUCCESS,
        )
        label = label_prefixes(trace)[0]
        self.assertEqual((label.target, label.observed), (0, True))

    def test_embeddings_add_causal_similarity_and_truncation_features(self) -> None:
        trace = make_trace(
            (
                Event(
                    "e0",
                    0,
                    EventKind.TOOL_CALL,
                    "assistant",
                    tool_name="search",
                    action_text="shared",
                ),
                Event(
                    "e1",
                    1,
                    EventKind.TOOL_CALL,
                    "assistant",
                    tool_name="search",
                    action_text="shared",
                ),
                Event(
                    "e2",
                    2,
                    EventKind.ENVIRONMENT,
                    "environment",
                    observation_text="shared",
                ),
            ),
            task_text="shared",
        )
        encoder = DeterministicEncoder()
        cache = EmbeddingCache(encoder, max_entries=8)
        rows = build_prefix_features(trace, embedding_cache=cache)
        stream = PrefixStream(
            run_id=trace.run_id,
            task_text=trace.task_text,
            embedding_cache=EmbeddingCache(DeterministicEncoder(), max_entries=8),
        )
        streamed_rows = tuple(stream.push(event) for event in trace.events)

        self.assertEqual(rows[0].value("task_action_cosine"), (1.0, True))
        self.assertEqual(rows[1].value("current_recent_action_cosine"), (1.0, True))
        self.assertEqual(rows[2].value("task_observation_cosine"), (1.0, True))
        self.assertEqual(rows[0].value("task_text_truncated"), (0.0, True))
        self.assertEqual(rows, streamed_rows)
        self.assertEqual(cache.info.misses, 1)
        self.assertEqual(cache.info.hits, 6)
        self.assertEqual(encoder.inputs, ["shared"])

    def test_stream_rejects_out_of_order_events(self) -> None:
        stream = PrefixStream(run_id="run-1")
        with self.assertRaisesRegex(ValueError, "expected event seq 0"):
            stream.push(Event("e1", 1, EventKind.ENVIRONMENT, "environment"))
