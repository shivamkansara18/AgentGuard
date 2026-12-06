import importlib.util
import unittest

import numpy as np

from agentguard.training.dataset import FeatureDataset
from agentguard.training.sequences import make_sequence_windows

HAS_TEMPORAL_DEPENDENCIES = all(
    importlib.util.find_spec(package) is not None
    for package in ("torch", "safetensors")
)


def make_dataset() -> FeatureDataset:
    prefix_count = 260
    return FeatureDataset(
        features=np.arange(prefix_count * 2, dtype=np.float32).reshape(prefix_count, 2),
        labels=np.zeros(prefix_count, dtype=np.int8),
        label_observed=np.ones(prefix_count, dtype=np.bool_),
        run_ids=("long-run",) * prefix_count,
        group_ids=("repo",) * prefix_count,
        event_ids=tuple(f"event-{index}" for index in range(prefix_count)),
        prefix_indices=np.arange(1, prefix_count + 1, dtype=np.int64),
        trace_lengths=np.full(prefix_count, prefix_count + 1, dtype=np.int64),
        feature_names=("feature-a", "feature-b"),
    )


class TemporalWindowTests(unittest.TestCase):
    def test_windows_cover_each_nonterminal_prefix_once_with_bounded_context(self):
        dataset = make_dataset()

        windows = make_sequence_windows(dataset)

        target_rows = [
            int(row_index)
            for window in windows
            for row_index in window.row_indices[window.target_mask]
        ]
        self.assertEqual(sorted(target_rows), list(range(len(dataset.labels))))
        self.assertEqual(len(set(target_rows)), len(target_rows))
        self.assertTrue(all(len(window.features) <= 128 for window in windows))
        self.assertAlmostEqual(
            sum(float(window.sample_weights.sum()) for window in windows),
            1.0,
        )

    def test_context_sweep_keeps_targets_and_weights_fixed(self):
        dataset = make_dataset()
        for context in (32, 64, 128):
            with self.subTest(context=context):
                windows = make_sequence_windows(dataset, max_context=context, stride=16)
                self.assertEqual(
                    max(len(window.row_indices) for window in windows), context
                )
                target_rows = np.concatenate(
                    [window.row_indices[window.target_mask] for window in windows]
                )
                weights = np.concatenate(
                    [window.sample_weights[window.target_mask] for window in windows]
                )
                np.testing.assert_array_equal(
                    target_rows, np.arange(len(dataset.labels))
                )
                np.testing.assert_allclose(weights, 1 / len(dataset.labels))

    def test_shuffle_preserves_causal_history_membership_and_targets(self):
        dataset = make_dataset()
        ordered = make_sequence_windows(dataset, max_context=32, stride=16)
        shuffled = make_sequence_windows(
            dataset, max_context=32, stride=16, history_shuffle_seed=0
        )
        repeated = make_sequence_windows(
            dataset, max_context=32, stride=16, history_shuffle_seed=0
        )
        changed = 0
        for control, treatment, repeat in zip(ordered, shuffled, repeated, strict=True):
            np.testing.assert_array_equal(treatment.row_indices, repeat.row_indices)
            np.testing.assert_array_equal(treatment.target_mask, control.target_mask)
            np.testing.assert_array_equal(
                treatment.sample_weights, control.sample_weights
            )
            np.testing.assert_array_equal(treatment.labels, control.labels)
            np.testing.assert_array_equal(
                treatment.features, dataset.features[treatment.row_indices]
            )
            target = treatment.target_mask
            np.testing.assert_array_equal(
                treatment.row_indices[target], control.row_indices[target]
            )
            self.assertCountEqual(
                treatment.row_indices[~target], control.row_indices[~target]
            )
            self.assertTrue(
                np.all(
                    treatment.row_indices[~target] < treatment.row_indices[target][0]
                )
            )
            changed += int(
                not np.array_equal(treatment.row_indices, control.row_indices)
            )
        self.assertGreater(changed, 0)

    def test_windows_reject_invalid_context_and_stride(self):
        dataset = make_dataset()

        with self.assertRaises(ValueError):
            make_sequence_windows(dataset, max_context=0)
        with self.assertRaises(ValueError):
            make_sequence_windows(dataset, max_context=4, stride=5)


@unittest.skipUnless(HAS_TEMPORAL_DEPENDENCIES, "install the temporal extra")
class TemporalModelTests(unittest.TestCase):
    def test_models_are_causal_and_ignore_padding(self):
        import torch

        from agentguard.training.temporal import build_temporal_model

        torch.manual_seed(7)
        for model_name in ("gru", "causal_transformer"):
            model = build_temporal_model(
                model_name, input_size=4, hidden_size=16, max_context=8
            ).eval()
            features = torch.randn(1, 5, 4)
            valid = torch.ones(1, 5, dtype=torch.bool)
            altered_future = features.clone()
            altered_future[:, 3:, :] += 100.0
            with torch.inference_mode():
                original_scores = model(features, valid)
                altered_scores = model(altered_future, valid)
                padded_scores = model(
                    torch.nn.functional.pad(features, (0, 0, 0, 3)),
                    torch.nn.functional.pad(valid, (0, 3), value=False),
                )
            torch.testing.assert_close(original_scores[:, :3], altered_scores[:, :3])
            torch.testing.assert_close(original_scores, padded_scores[:, :5])
            self.assertTrue(torch.equal(padded_scores[:, 5:], torch.zeros(1, 3)))

    def test_gru_overfits_a_tiny_separable_fixture(self):
        import torch
        from torch import nn

        from agentguard.training.temporal import build_temporal_model

        torch.manual_seed(11)
        model = build_temporal_model("gru", input_size=1, hidden_size=8).train()
        features = torch.tensor(
            [[[[0.0], [0.0], [0.0]]], [[[1.0], [1.0], [1.0]]]] * 8,
            dtype=torch.float32,
        ).squeeze(1)
        labels = features[..., 0]
        valid = torch.ones_like(labels, dtype=torch.bool)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        with torch.inference_mode():
            initial_loss = nn.functional.binary_cross_entropy_with_logits(
                model(features, valid), labels
            )
        for _ in range(40):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(
                model(features, valid), labels
            )
            loss.backward()
            optimizer.step()
        with torch.inference_mode():
            final_loss = nn.functional.binary_cross_entropy_with_logits(
                model(features, valid), labels
            )
        self.assertLess(float(final_loss), float(initial_loss) * 0.2)
