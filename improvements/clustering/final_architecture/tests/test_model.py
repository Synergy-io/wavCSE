"""Focused checks for the selected architecture, without experiment imports."""
import copy
from itertools import combinations
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import TensorDataset
import yaml

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))
from improvements.clustering.final_architecture import run
from improvements.clustering.final_architecture.models.model import DownstreamMultiTaskModelNCMTL
from improvements.clustering.final_architecture.trainers.trainer import MultiTasksModelTrainerNCMTL
from improvements.clustering.final_architecture.utils.row_cluster_sharing import RowClusterSharing, complete_linkage_partition


def config():
    return yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/config.yml").read_text())


def model(tasks):
    return DownstreamMultiTaskModelNCMTL(
        upstream_model_type="wavlm_large", task_type=tasks, embedding_dim_shared1=8,
        embedding_dim_shared2=4, layer_pooling_type="mean", layer_pooling_param=None,
        dropout_prob_shared1=0., dropout_prob_shared2=0.)


class FinalArchitectureTests(unittest.TestCase):
    def test_all_task_subsets_and_initialization(self):
        dimensions = {"ks": 12, "si": 1251, "er": 4, "ic": 31}
        for n in range(1, 5):
            for group in combinations(dimensions, n):
                m = model("_".join(group))
                result = m(torch.randn(2, 3, 1024))
                self.assertEqual([x.shape[1] for x in result.logits], [dimensions[t] for t in group])
                weights = m.get_candidate_weight_tensors()
                for w in weights[1:]:
                    self.assertTrue(torch.equal(weights[0], w))
                    self.assertNotEqual(weights[0].data_ptr(), w.data_ptr())
        for invalid in ("ks_ks", "unknown", "ks__er", ""):
            with self.assertRaises(ValueError): model(invalid)

    def test_hierarchical_groupings_boundaries_and_ties(self):
        names = ["ks", "si", "er", "ic"]
        q = torch.full((4, 4), .8, dtype=torch.float64); q.fill_diagonal_(0)
        q[0, 2] = q[2, 0] = .2; q[1, 3] = q[3, 1] = .2
        groups = complete_linkage_partition(q, names, .25, .4)
        self.assertEqual({frozenset(g) for g, _, _ in groups}, {frozenset((0, 2)), frozenset((1, 3))})
        for group, _, beta in groups: self.assertEqual(beta, 1)
        self.assertEqual(complete_linkage_partition([[0, .25], [.25, 0]], ["a", "b"], .25, .4)[0][2], 1)
        self.assertEqual(len(complete_linkage_partition([[0, .4], [.4, 0]], ["a", "b"], .25, .4)), 2)
        chain = torch.tensor([[0., .2, .6], [.2, 0., .2], [.6, .2, 0.]], dtype=torch.float64)
        original = complete_linkage_partition(chain, ["a", "b", "c"], .25, .4)
        order = [2, 0, 1]
        permuted = complete_linkage_partition(chain[order][:, order], ["c", "a", "b"], .25, .4)
        self.assertEqual({frozenset(g) for g, _, _ in original},
                         {frozenset(order[i] for i in g) for g, _, _ in permuted})
        self.assertEqual(len(original), 2)
        self.assertEqual(len(complete_linkage_partition(torch.zeros(7, 7), list("abcdefg"), .25, .4)[0][0]), 7)

    def test_projection_penalty_gradient_and_singleton(self):
        with tempfile.TemporaryDirectory() as d:
            sharing = RowClusterSharing(d, ["ks", "si", "er", "ic"])
            weights = [torch.tensor([[x, 0.]], requires_grad=True) for x in (1., 1.1, 1.2, -1.)]
            sharing.initialize(weights, 4)
            loss = sharing.cluster_loss(weights)
            loss.backward()
            centre = torch.stack(weights[:3]).mean(0).detach()
            for w in weights[:3]: torch.testing.assert_close(w.grad, 2 * (w.detach() - centre))
            before = weights[3].clone()
            sharing.share(weights)
            for w in weights[:3]: torch.testing.assert_close(w, centre)
            torch.testing.assert_close(weights[3], before)
            self.assertEqual(sharing.summary()["task_row_membership_counts"]["independent"], 1)

    def test_partial_sharing_and_zero_rows(self):
        with tempfile.TemporaryDirectory() as d:
            sharing = RowClusterSharing(d, ["ks", "er"])
            a = torch.tensor([[1., 0.], [0., 0.]])
            b = torch.tensor([[.5, 0.], [0., 0.]])
            sharing.initialize([a, b], 4)
            beta = sharing.sharing_coefficients[:, 0].float().unsqueeze(1)
            delta = a - b; centre = (a + b) / 2
            sharing.share([a, b])
            torch.testing.assert_close(a - b, (1 - beta) * delta)
            torch.testing.assert_close((a + b) / 2, centre)

    def test_beta_stability_and_forced_cap(self):
        with tempfile.TemporaryDirectory() as d:
            s = RowClusterSharing(d, ["ks", "er"], warmup_min_epochs=1, warmup_stability_patience=1)
            a = torch.tensor([[1., 0.]])
            self.assertFalse(s.observe_adaptive_warmup([a, torch.tensor([[.5, 0.]])], 1))
            self.assertFalse(s.observe_adaptive_warmup([a, torch.tensor([[.45, 0.]])], 2))
            self.assertTrue(s.observe_adaptive_warmup([a, torch.tensor([[.45, 0.]])], 3))
        with tempfile.TemporaryDirectory() as d:
            s = RowClusterSharing(d, ["ks", "er"], warmup_min_epochs=1, warmup_max_epochs=1)
            self.assertTrue(s.observe_adaptive_warmup([a, a], 1))
            self.assertEqual(s.freeze_reason, "maximum adaptive warm-up reached")
        with tempfile.TemporaryDirectory() as d:
            s = RowClusterSharing(d, ["ks", "er"])
            with self.assertRaises(ValueError): s.propose([a, a * float("nan")])

    def test_config_defaults_paths_and_overrides_from_other_directory(self):
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as d:
            try:
                os.chdir(d)
                c, path = run.resolve_config([])
                self.assertEqual(path, run.FINAL_DIR / "configs/config.yml")
                self.assertEqual(c["task_type"], "ks_si_er")
                self.assertEqual(c["ncmtl"]["row_warmup_beta_change_threshold"], .02)
                self.assertEqual(Path(c["paths"]["results_root"]), run.FINAL_DIR / "results/ks_si_er")
                c, _ = run.resolve_config(["--task_type", "ic", "--seed", "44", "--device_index", "0"])
                self.assertEqual((c["task_type"], c["seed"], c["device"]["index"]), ("ic", 44, 0))
            finally:
                os.chdir(previous)

    def test_local_train_and_checkpoint_evaluation_through_freeze(self):
        for tasks in ("ks_si_er_ic", "ks_si_er", "ks_ic", "ic"):
            with self.subTest(tasks=tasks), tempfile.TemporaryDirectory() as d:
                torch.manual_seed(42)
                m = model(tasks)
                inputs = torch.randn(2 * len(tasks.split("_")), 3, 1024)
                # Initial model predictions give valid labels for every task.
                m.eval()
                with torch.no_grad(): labels = torch.stack(m(inputs).prediction, dim=1)
                data = TensorDataset(inputs, labels)
                c = config()
                train = {**c["training"], "num_epochs": 3, "batch_size": len(inputs),
                         "drop_last_train": False, "shuffle_train": False}
                ncmtl = {**c["ncmtl"], "row_warmup_min_epochs": 1, "row_warmup_max_epochs": 2,
                         "row_warmup_stability_patience": 1}
                t = MultiTasksModelTrainerNCMTL(model=m, device=torch.device("cpu"), task_type=tasks,
                    training_cfg=train, training_data=data, validation_data=data,
                    results_root=str(Path(d) / "results"), checkpoints_root=str(Path(d) / "checkpoints"), ncmtl_cfg=ncmtl)
                with patch.object(t, "plot_metrics"): t.train()
                if t.row_task_sharing is not None:
                    self.assertTrue(t.row_task_sharing.initialized)
                    saved = t.row_task_sharing.assignments.clone()
                    t._process_data_loader(t.val_dataloader, train_mode=False)
                    torch.testing.assert_close(saved, t.row_task_sharing.assignments)
                for tag in ("opt", "best", "epoch"):
                    ev = run.MultiTasksModelEvaluator(model=model(tasks), device=torch.device("cpu"),
                        task_type=tasks, evaluation_cfg=c["evaluation"], dataset=data,
                        results_root=str(Path(d) / "results"), checkpoints_root=str(Path(d) / "checkpoints"),
                        checkpoint_tag=tag, results_run_id=Path(t.results_dir).name, checkpoint_run_id=Path(t.ckpt_dir).name)
                    self.assertEqual(len(ev.write_metrics().accuracy_task), len(tasks.split("_")))
                    ev.write_predictions_csv()

    def test_full_runner_with_local_data_and_shared_imports(self):
        with tempfile.TemporaryDirectory() as d:
            c = config()
            c["device"]["type"] = "cpu"
            c["model"] = {"embedding_dim_shared1": 8, "embedding_dim_shared2": 4,
                          "dropout_prob_shared1": 0., "dropout_prob_shared2": 0.}
            c["training"].update(num_epochs=3, batch_size=4, drop_last_train=False)
            c["ncmtl"].update(row_warmup_min_epochs=1, row_warmup_max_epochs=2, row_warmup_stability_patience=1)
            c["mlflow"]["enabled"] = False
            c["paths"].update(results_root=str(Path(d) / "results"), checkpoints_root=str(Path(d) / "checkpoints"))
            path = Path(d) / "config.yml"
            path.write_text(yaml.safe_dump(c))
            inputs = torch.randn(4, 3, 1024)
            # ER gives a small output space; supervised labels match initialization.
            torch.manual_seed(c["seed"])
            m = model("er")
            with torch.no_grad(): labels = torch.stack(m(inputs).prediction, dim=1)
            data = TensorDataset(inputs, labels)
            with patch.object(run, "LoadEmbedding") as loader, patch.object(run, "FINAL_DIR", Path(d)), patch.object(MultiTasksModelTrainerNCMTL, "plot_metrics"):
                loader.return_value.load_embedding.return_value = (data, data, data)
                result = run.main(["--config", str(path), "--task_type", "er"])
            self.assertTrue((result / "eval_metrics_opt.txt").exists())
            import utils.load_config as shared_config
            self.assertTrue(str(REPO_ROOT / "downstream") in shared_config.__file__)


if __name__ == "__main__":
    unittest.main()
