import unittest

from agentguard.data.schema import Event, EventKind, Outcome, Trace
from agentguard.features.builder import FEATURE_NAMES, build_prefix_features
from agentguard.features.categories import UNKNOWN_CATEGORY, normalize_tool_family
from agentguard.features.preprocessing import FeaturePreprocessor


def trace(
    run_id: str,
    events: tuple[Event, ...],
    *,
    task_text: str = "Visible task",
) -> Trace:
    return Trace(
        run_id=run_id,
        task_id=f"task-{run_id}",
        task_text=task_text,
        events=events,
        outcome=Outcome.FAILURE,
        synthetic=True,
    )


class FeaturePreprocessingTests(unittest.TestCase):
    def test_scaling_uses_training_rows_and_log_transforms_counts(self) -> None:
        training = trace(
            "train",
            (
                Event(
                    "e0",
                    0,
                    EventKind.TOOL_CALL,
                    "assistant",
                    tool_name="Search-Tool",
                    action_text="find",
                ),
                Event(
                    "e1",
                    1,
                    EventKind.ENVIRONMENT,
                    "environment",
                    observation_text="result",
                ),
            ),
        )
        validation = trace(
            "validation",
            tuple(
                Event(
                    f"e{index}",
                    index,
                    EventKind.ENVIRONMENT,
                    "environment",
                    observation_text="x" * 100,
                )
                for index in range(20)
            ),
        )
        training_rows = build_prefix_features(training)
        validation_rows = build_prefix_features(validation)
        preprocessor = FeaturePreprocessor().fit(training_rows)

        schema = preprocessor.schema
        prefix_index = schema.numeric_features.index("prefix_event_count")
        self.assertEqual(schema.numeric_transforms[prefix_index], "log1p")
        self.assertAlmostEqual(
            schema.numeric_medians[prefix_index],
            (0.6931471805599453 + 1.0986122886681098) / 2,
        )
        transformed = preprocessor.transform(validation_rows[-1])
        self.assertGreater(transformed.numeric_values[prefix_index], 0)
        self.assertEqual(
            transformed.numeric_observed[prefix_index],
            validation_rows[-1].observed[prefix_index],
        )

    def test_categories_reserve_unknown_and_mask_missing_tool(self) -> None:
        training = trace(
            "train",
            (
                Event(
                    "e0",
                    0,
                    EventKind.TOOL_CALL,
                    "assistant",
                    tool_name="Search-Tool",
                    action_text="find",
                ),
                Event(
                    "e1",
                    1,
                    EventKind.ENVIRONMENT,
                    "environment",
                    observation_text="found",
                ),
            ),
        )
        validation = trace(
            "validation",
            (
                Event(
                    "e0",
                    0,
                    EventKind.TOOL_CALL,
                    "assistant",
                    tool_name="Write.File",
                    action_text="save",
                ),
                Event("e1", 1, EventKind.ENVIRONMENT, "environment"),
            ),
        )
        preprocessor = FeaturePreprocessor().fit(build_prefix_features(training))
        unknown_tool, missing_tool = (
            preprocessor.transform(row) for row in build_prefix_features(validation)
        )

        tool_index = preprocessor.schema.categorical_features.index("tool_family")
        tool_vocab = preprocessor.schema.categorical_vocabularies[tool_index]
        self.assertEqual(tool_vocab[0], UNKNOWN_CATEGORY)
        self.assertIn("search_tool", tool_vocab)
        self.assertEqual(unknown_tool.categorical_ids[tool_index], 0)
        self.assertTrue(unknown_tool.categorical_observed[tool_index])
        self.assertEqual(missing_tool.categorical_ids[tool_index], 0)
        self.assertFalse(missing_tool.categorical_observed[tool_index])

    def test_missing_values_stay_masked_and_imputed_to_zero(self) -> None:
        training = trace(
            "train",
            (Event("e0", 0, EventKind.ENVIRONMENT, "environment"),),
        )
        row = build_prefix_features(training)[0]
        processed = FeaturePreprocessor().fit((row,)).transform(row)
        action_chars = FEATURE_NAMES.index("current_action_text_chars")
        self.assertFalse(processed.numeric_observed[action_chars])
        self.assertEqual(processed.numeric_values[action_chars], 0.0)
        self.assertEqual(
            processed.categorical_observed,
            (True, False),
        )
        self.assertEqual(processed.categorical_ids[1], 0)

    def test_tool_family_normalization(self) -> None:
        self.assertEqual(normalize_tool_family("Read-File.v2"), "read_file_v2")
        self.assertIsNone(normalize_tool_family(" .. "))

    def test_transform_requires_fit(self) -> None:
        row = build_prefix_features(
            trace("one", (Event("e0", 0, EventKind.ENVIRONMENT, "environment"),))
        )[0]
        with self.assertRaisesRegex(RuntimeError, "not been fit"):
            FeaturePreprocessor().transform(row)

    def test_verified_schema_round_trip_preserves_online_model_vector(self) -> None:
        row = build_prefix_features(
            trace(
                "one",
                (
                    Event(
                        "e0",
                        0,
                        EventKind.TOOL_CALL,
                        "assistant",
                        tool_name="Search-Tool",
                        action_text="find",
                    ),
                    Event(
                        "e1",
                        1,
                        EventKind.TOOL_RESULT,
                        "environment",
                        observation_text="result",
                    ),
                ),
            )
        )[1]
        fitted = FeaturePreprocessor().fit((row,))
        restored = FeaturePreprocessor.from_schema_dict(fitted.schema.to_dict())

        self.assertEqual(
            fitted.vectorize(fitted.transform(row)),
            restored.vectorize(restored.transform(row)),
        )
        self.assertEqual(
            len(restored.vectorize(restored.transform(row))),
            len(FEATURE_NAMES) * 2
            + sum(
                len(vocabulary) + 1
                for vocabulary in restored.schema.categorical_vocabularies
            )
            + 3 * (restored.schema.embedding_dimension + 1),
        )
