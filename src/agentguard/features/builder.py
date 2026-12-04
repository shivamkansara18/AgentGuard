"""Incremental, observable-only behavioral features and offline prefix labels."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import isfinite

from agentguard.data.schema import Event, EventKind, EventStatus, Outcome, Trace
from agentguard.features.categories import normalize_tool_family
from agentguard.features.embeddings import (
    EmbeddingCache,
    TextEmbedding,
    cosine_similarity,
)

FEATURE_NAMES = (
    "prefix_event_count",
    "tool_call_count",
    "tool_result_count",
    "known_tool_result_count",
    "error_count",
    "timeout_count",
    "error_timeout_rate",
    "consecutive_error_count",
    "recent_action_repeat_rate",
    "recent_unique_tool_count",
    "current_action_text_chars",
    "current_observation_text_chars",
    "task_action_cosine",
    "task_observation_cosine",
    "current_recent_action_cosine",
    "task_text_truncated",
    "current_action_text_truncated",
    "current_observation_text_truncated",
)

_KNOWN_STATUSES = frozenset({EventStatus.OK, EventStatus.ERROR, EventStatus.TIMEOUT})
_WINDOW_SIZE = 10


@dataclass(frozen=True, slots=True)
class FeatureRow:
    """One feature vector; event identity is provenance, not a model feature."""

    run_id: str
    prefix_index: int
    event_id: str
    event_kind: str
    tool_family: str | None
    values: tuple[float, ...]
    observed: tuple[bool, ...]
    task_embedding: TextEmbedding | None
    action_embedding: TextEmbedding | None
    observation_embedding: TextEmbedding | None

    def __post_init__(self) -> None:
        if not self.run_id.strip():
            raise ValueError("run_id must not be empty")
        if self.prefix_index < 1:
            raise ValueError("prefix_index must be positive")
        if len(self.values) != len(FEATURE_NAMES):
            raise ValueError("feature values do not match FEATURE_NAMES")
        if len(self.observed) != len(FEATURE_NAMES):
            raise ValueError("feature masks do not match FEATURE_NAMES")
        if not all(isfinite(value) for value in self.values):
            raise ValueError("feature values must be finite")

    def value(self, name: str) -> tuple[float, bool]:
        """Return a named value and its observation mask."""
        try:
            index = FEATURE_NAMES.index(name)
        except ValueError as error:
            raise KeyError(name) from error
        return self.values[index], self.observed[index]


@dataclass(frozen=True, slots=True)
class PrefixLabel:
    """Offline run-outcome target kept separate from model input features."""

    run_id: str
    prefix_index: int
    target: int | None
    observed: bool
    sample_weight: float


class PrefixStream:
    """Build causal behavioral features while consuming events in order."""

    def __init__(
        self,
        *,
        run_id: str,
        task_text: str | None = None,
        embedding_cache: EmbeddingCache | None = None,
    ) -> None:
        if not run_id.strip():
            raise ValueError("run_id must not be empty")
        self._run_id = run_id
        self._embedding_cache = embedding_cache
        self._task_embedding = self._encode(task_text)
        self._next_seq = 0
        self._tool_calls = 0
        self._tool_results = 0
        self._known_results = 0
        self._errors = 0
        self._timeouts = 0
        self._consecutive_errors = 0
        self._recent_actions: deque[str] = deque(maxlen=_WINDOW_SIZE)
        self._recent_tool_names: deque[str] = deque(maxlen=_WINDOW_SIZE)
        self._recent_action_embeddings: deque[TextEmbedding] = deque(
            maxlen=_WINDOW_SIZE
        )

    def push(self, event: Event) -> FeatureRow:
        """Consume exactly the next event and return features for that prefix."""
        if event.seq != self._next_seq:
            raise ValueError(
                f"expected event seq {self._next_seq}, received {event.seq}"
            )
        self._next_seq += 1
        action_embedding = self._encode(event.action_text)
        observation_embedding = self._encode(event.observation_text)
        previous_action_embedding = (
            self._recent_action_embeddings[-1]
            if self._recent_action_embeddings
            else None
        )

        if event.kind is EventKind.TOOL_CALL:
            self._tool_calls += 1
            if event.tool_name:
                self._recent_tool_names.append(event.tool_name)

        if event.kind is EventKind.TOOL_RESULT:
            self._tool_results += 1
            if event.status in _KNOWN_STATUSES:
                self._known_results += 1
                if event.status is EventStatus.ERROR:
                    self._errors += 1
                    self._consecutive_errors += 1
                elif event.status is EventStatus.TIMEOUT:
                    self._timeouts += 1
                    self._consecutive_errors += 1
                else:
                    self._consecutive_errors = 0

        action_key = None
        if event.kind is EventKind.TOOL_CALL and event.action_text is not None:
            action_key = f"{event.tool_name or ''}\0{event.action_text}"
        if action_key is not None:
            self._recent_actions.append(action_key)

        seen_actions: set[str] = set()
        duplicate_action_count = 0
        for value in self._recent_actions:
            if value in seen_actions:
                duplicate_action_count += 1
            seen_actions.add(value)
        action_text_count = len(self._recent_actions)
        unique_tool_count = len(set(self._recent_tool_names))
        error_timeout_rate = (
            (self._errors + self._timeouts) / self._known_results
            if self._known_results
            else 0.0
        )
        recent_repeat_rate = (
            duplicate_action_count / action_text_count if action_text_count else 0.0
        )
        task_action_similarity = (
            cosine_similarity(self._task_embedding, action_embedding)
            if self._task_embedding is not None and action_embedding is not None
            else 0.0
        )
        task_observation_similarity = (
            cosine_similarity(self._task_embedding, observation_embedding)
            if self._task_embedding is not None and observation_embedding is not None
            else 0.0
        )
        recent_action_similarity = (
            cosine_similarity(action_embedding, previous_action_embedding)
            if action_embedding is not None and previous_action_embedding is not None
            else 0.0
        )
        values = (
            float(self._next_seq),
            float(self._tool_calls),
            float(self._tool_results),
            float(self._known_results),
            float(self._errors),
            float(self._timeouts),
            error_timeout_rate,
            float(self._consecutive_errors),
            recent_repeat_rate,
            float(unique_tool_count),
            float(len(event.action_text)) if event.action_text is not None else 0.0,
            (
                float(len(event.observation_text))
                if event.observation_text is not None
                else 0.0
            ),
            task_action_similarity,
            task_observation_similarity,
            recent_action_similarity,
            float(self._task_embedding.truncated)
            if self._task_embedding is not None
            else 0.0,
            (
                float(action_embedding.truncated)
                if action_embedding is not None
                else 0.0
            ),
            (
                float(observation_embedding.truncated)
                if observation_embedding is not None
                else 0.0
            ),
        )
        observed = (
            True,
            True,
            True,
            self._known_results > 0,
            self._known_results > 0,
            self._known_results > 0,
            self._known_results > 0,
            self._known_results > 0,
            bool(self._recent_actions),
            bool(self._recent_tool_names),
            event.action_text is not None,
            event.observation_text is not None,
            self._task_embedding is not None and action_embedding is not None,
            self._task_embedding is not None and observation_embedding is not None,
            action_embedding is not None and previous_action_embedding is not None,
            self._task_embedding is not None,
            action_embedding is not None,
            observation_embedding is not None,
        )
        if event.kind is EventKind.TOOL_CALL and action_embedding is not None:
            self._recent_action_embeddings.append(action_embedding)
        return FeatureRow(
            run_id=self._run_id,
            prefix_index=self._next_seq,
            event_id=event.event_id,
            event_kind=event.kind.value,
            tool_family=normalize_tool_family(event.tool_name),
            values=values,
            observed=observed,
            task_embedding=self._task_embedding,
            action_embedding=action_embedding,
            observation_embedding=observation_embedding,
        )

    def _encode(self, text: str | None) -> TextEmbedding | None:
        if text is None or not text.strip() or self._embedding_cache is None:
            return None
        return self._embedding_cache.encode(text)


def build_prefix_features(
    trace: Trace, *, embedding_cache: EmbeddingCache | None = None
) -> tuple[FeatureRow, ...]:
    """Build the same causal feature rows used by the streaming interface."""
    if not trace.events:
        return ()
    stream = PrefixStream(
        run_id=trace.run_id,
        task_text=trace.task_text,
        embedding_cache=embedding_cache,
    )
    if embedding_cache is None:
        return tuple(stream.push(event) for event in trace.events)

    batch_size = max(1, min(64, (embedding_cache.info.max_entries - 1) // 2))
    rows: list[FeatureRow] = []
    for start in range(0, len(trace.events), batch_size):
        events = trace.events[start : start + batch_size]
        texts = tuple(
            text
            for event in events
            for text in (event.action_text, event.observation_text)
            if text is not None and text.strip()
        )
        if texts:
            embedding_cache.encode_many(texts)
        rows.extend(stream.push(event) for event in events)
    return tuple(rows)


def label_prefixes(trace: Trace) -> tuple[PrefixLabel, ...]:
    """Create outcome targets separately from features; unknown labels are masked."""
    prefix_count = len(trace.events)
    if not prefix_count:
        return ()
    target = {
        Outcome.SUCCESS: 0,
        Outcome.FAILURE: 1,
    }.get(trace.outcome)
    return tuple(
        PrefixLabel(
            run_id=trace.run_id,
            prefix_index=index,
            target=target,
            observed=target is not None,
            sample_weight=1.0 / prefix_count,
        )
        for index in range(1, prefix_count + 1)
    )
