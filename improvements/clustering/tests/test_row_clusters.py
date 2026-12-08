"""Complete-linkage maths, lifecycle, and trainer integration tests."""
import json
import tempfile
import unittest
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import torch

from improvements.clustering.tests.test_ncmtl import (
    build_model, SyntheticSubsetDataset, training_config, ncmtl_config,
    MultiTasksModelTrainerNCMTL, MultiTasksModelEvaluator, RowTaskSharing,
)
from improvements.clustering.utils.row_cluster_sharing import (
    complete_linkage_partition, RowClusterSharing,
)


class RowClusterTests(unittest.TestCase):
    def partition(self, q, names=None):
        return complete_linkage_partition(q, names or ["a", "b", "c", "d"][:len(q)], .3, .5)

    def test_groupings_and_chain(self):
        # Two pairs, triple plus singleton, all shared, all independent.
        q = torch.full((4, 4), .8, dtype=torch.float64); q.fill_diagonal_(0)
        q[0, 1] = q[1, 0] = .2; q[2, 3] = q[3, 2] = .25
        self.assertEqual([g for g, _, _ in self.partition(q)], [(0, 1), (2, 3)])
        q[0, 1] = q[1, 0] = .32; q[0, 2] = q[2, 0] = .4
        q[1, 2] = q[2, 1] = .46; q[2, 3] = q[3, 2] = .8
        groups = self.partition(q)
        self.assertEqual([g for g, _, _ in groups], [(0, 1, 2), (3,)])
        self.assertAlmostEqual(groups[0][2], .2)
        for distance, expected in [(.2, 1), (.6, 4)]:
            q = torch.full((4, 4), distance); q.fill_diagonal_(0)
            self.assertEqual(len(self.partition(q)), expected)
        chain = [[0, .2, .7], [.2, 0, .2], [.7, .2, 0]]
        self.assertEqual([g for g, _, _ in self.partition(chain)], [(0, 1), (2,)])
        names = ["a", "b", "c"]; order = [2, 0, 1]
        permuted = torch.tensor(chain)[order][:, order]
        result = self.partition(permuted, [names[i] for i in order])
        self.assertEqual([tuple(names[order[i]] for i in g) for g, _, _ in result], [("a", "b"), ("c",)])

    def test_boundaries_invalid_and_arbitrary_task_count(self):
        self.assertEqual(self.partition([[0, .3], [.3, 0]])[0][2], 1)
        self.assertEqual(len(self.partition([[0, .5], [.5, 0]])), 2)
        for invalid in ([[0, float("nan")], [float("nan"), 0]], [[0, .1], [.2, 0]]):
            with self.assertRaises(ValueError): self.partition(invalid)
        names = [f"task{i}" for i in range(7)]
        q = torch.zeros((7, 7))
        self.assertEqual(len(complete_linkage_partition(q, names, .3, .5)[0][0]), 7)

    def test_two_task_equivalence_projection_and_penalty(self):
        with tempfile.TemporaryDirectory() as d:
            # Independent, full and partial rows, including zero rows.
            weights = [torch.tensor([[1., 0.], [1., 0.], [0., 0.], [1., 0.]], requires_grad=True),
                       torch.tensor([[.2, 0.], [.9, 0.], [0., 0.], [.4, 0.]], requires_grad=True)]
            old = RowTaskSharing(d, ["ks", "er"], sharing_mode="soft",
                                 pair_full_share_max_relative_distance=.3,
                                 pair_independent_min_relative_distance=.5)
            new = RowClusterSharing(d, ["ks", "er"])
            old.initialize(weights, 4); new.initialize(weights, 4)
            torch.testing.assert_close(new.sharing_coefficients[:, 0].float(), old.sharing_coefficients)
            torch.testing.assert_close(new.cluster_loss(weights), old.cluster_loss(weights))
            loss = new.cluster_loss(weights); loss.backward()
            centre = ((weights[0] + weights[1]) / 2).detach()
            for w in weights:
                expected = 2 * new.sharing_coefficients[:, 0].float().unsqueeze(1) * (w.detach() - centre)
                torch.testing.assert_close(w.grad, expected)
            a = [w.detach().clone() for w in weights]; b = [w.detach().clone() for w in weights]
            old.share(a); new.share(b)
            for x, y in zip(a, b): torch.testing.assert_close(x, y)
            torch.testing.assert_close((b[0] + b[1]) / 2, centre)
            torch.testing.assert_close(b[0] - b[1],
                (1 - new.sharing_coefficients[:, 0].float()).unsqueeze(1) * (weights[0] - weights[1]))
            self.assertEqual(new.summary()["task_row_memberships"], 8)
            bad = [w.detach().clone() for w in weights]; bad[0][0, 0] = float("inf")
            with self.assertRaises(ValueError): new.propose(bad)

    def test_simultaneous_triple_and_singleton(self):
        with tempfile.TemporaryDirectory() as d:
            sharing = RowClusterSharing(d, ["ks", "si", "er", "ic"])
            weights = [torch.tensor([[x, 0.]]) for x in (1., 1.1, 1.2, -1.)]
            sharing.initialize(weights, 4)
            sharing.share(weights)
            for w in weights[:3]: torch.testing.assert_close(w, torch.tensor([[1.1, 0.]]))
            torch.testing.assert_close(weights[3], torch.tensor([[-1., 0.]]))
            self.assertEqual(sharing.summary()["task_row_membership_counts"],
                             {"fully_shared": 3, "partially_shared": 0, "independent": 1})

    def test_beta_stability_and_cap(self):
        with tempfile.TemporaryDirectory() as d:
            sharing = RowClusterSharing(d, ["a", "b"], warmup_min_epochs=1,
                warmup_max_epochs=5, warmup_stability_patience=1, warmup_beta_change_threshold=0.02)
            # Same partition, changing beta: partition stability alone cannot freeze.
            x = torch.tensor([[1., 0.]])
            self.assertFalse(sharing.observe_adaptive_warmup([x, torch.tensor([[.5, 0.]])], 1))
            self.assertFalse(sharing.observe_adaptive_warmup([x, torch.tensor([[.4, 0.]])], 2))
            self.assertTrue(sharing.observe_adaptive_warmup([x, torch.tensor([[.4, 0.]])], 3))
            with tempfile.TemporaryDirectory() as other:
                capped = RowClusterSharing(other, ["a", "b"], warmup_min_epochs=1,
                    warmup_max_epochs=1)
                self.assertTrue(capped.observe_adaptive_warmup([x, x], 1))
                self.assertEqual(capped.freeze_reason, "maximum adaptive warm-up reached")

    def test_default_pair_warmup_matches_legacy_despite_beta_and_partition_changes(self):
        with tempfile.TemporaryDirectory() as d:
            new = RowClusterSharing(d, ["ks", "er"])
            old = RowTaskSharing(d, ["ks", "er"], warmup_mode="adaptive", sharing_mode="soft",
                                 pair_full_share_max_relative_distance=.3,
                                 pair_independent_min_relative_distance=.5)
            x = torch.tensor([[1., 0.]])
            # Alternate a shared pair and two singletons while beta changes.
            for epoch, value in enumerate((.9, -.9, .9, -.9), 1):
                weights = [x, torch.tensor([[value, 0.]])]
                self.assertEqual(new.observe_adaptive_warmup(weights, epoch),
                                 old.observe_adaptive_warmup(weights, epoch))
            self.assertEqual(new.assignment_epoch, 4)
            self.assertEqual(old.assignment_epoch, 4)
            self.assertEqual(new.freeze_reason, "assignment stability reached")

    def test_training_evaluation_and_freeze(self):
        for tasks in ("ks_si_er_ic", "ks_er_ic", "ks_ic", "ic"):
            with self.subTest(tasks=tasks), tempfile.TemporaryDirectory() as d:
                dataset = SyntheticSubsetDataset(tasks)
                trainer = MultiTasksModelTrainerNCMTL(
                    model=build_model(tasks), device=torch.device("cpu"), task_type=tasks,
                    training_cfg={**training_config(), "num_epochs": 3},
                    results_root=str(Path(d) / "results"), checkpoints_root=str(Path(d) / "checkpoints"),
                    training_data=dataset, validation_data=dataset,
                    ncmtl_cfg=ncmtl_config(sharing_granularity="row", row_sharing_mode="soft",
                        row_assignment_strategy="complete_linkage", row_warmup_mode="adaptive",
                        row_warmup_min_epochs=1, row_warmup_max_epochs=2,
                        row_warmup_stability_patience=1, log_candidate_row_distances=True))
                with patch.object(trainer, "plot_metrics"):
                    trainer.train()
                sharing = trainer.row_task_sharing
                if sharing is not None:
                    self.assertTrue(sharing.initialized)
                    self.assertTrue((Path(trainer.results_dir) / "row_cluster_normalized_distances.jsonl").exists())
                    assignments = sharing.assignments.clone(); beta = sharing.sharing_coefficients.clone()
                    trainer._process_data_loader(trainer.val_dataloader, train_mode=False)
                    torch.testing.assert_close(assignments, sharing.assignments)
                    torch.testing.assert_close(beta, sharing.sharing_coefficients)
                    self.assertEqual(json.loads(Path(trainer.cluster_summary_path).read_text())["strategy"], "complete_linkage")
                evaluator = MultiTasksModelEvaluator(model=build_model(tasks), device=torch.device("cpu"),
                    task_type=tasks, evaluation_cfg={"batch_size": 6, "pin_memory": False},
                    results_root=str(Path(d) / "results"), checkpoints_root=str(Path(d) / "checkpoints"),
                    dataset=dataset, checkpoint_tag="epoch",
                    results_run_id=Path(trainer.results_dir).name, checkpoint_run_id=Path(trainer.ckpt_dir).name)
                self.assertEqual(len(evaluator.write_metrics().accuracy_task), len(tasks.split("_")))
                evaluator.write_predictions_csv()


if __name__ == "__main__":
    unittest.main()
