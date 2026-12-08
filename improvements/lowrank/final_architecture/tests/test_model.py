import os
from pathlib import Path
import sys
import tempfile
import unittest

import torch

REPO_ROOT = Path(__file__).resolve().parents[4]
ARCHITECTURE_DIR = Path(__file__).resolve().parents[1]
sys.path = [
    entry
    for entry in sys.path
    if Path(entry or os.getcwd()).resolve() != ARCHITECTURE_DIR
]
sys.path[:0] = [str(REPO_ROOT / "downstream"), str(REPO_ROOT)]

from improvements.lowrank.final_architecture.models.model import (
    DownstreamMultiTaskModelRAMUSA,
)
from improvements.lowrank.final_architecture.trainers.trainer import (
    MultiTasksModelTrainerRAMUSA,
)
from improvements.lowrank.final_architecture.utils.ramusa import (
    compute_truncated_trace_penalty,
    update_effective_rank,
)


class RAMUSAModelTests(unittest.TestCase):
    def test_model_uses_three_task_adapter_matrix(self):
        model = DownstreamMultiTaskModelRAMUSA(
            upstream_model_type="wavlm_base",
            task_type="ks_si_er",
            embedding_dim_shared1=8,
            embedding_dim_shared2=6,
            layer_pooling_type="mean",
            dropout_prob_shared1=0.0,
            dropout_prob_shared2=0.0,
            adapter_dim=4,
        )
        output = model(torch.randn(2, 3, 768))
        self.assertEqual(len(output.logits), 3)
        self.assertEqual(tuple(model.build_ramusa_parameter_matrix().shape), (24, 3))

    def test_fixed_threshold_rank_and_truncated_penalty(self):
        matrix = torch.diag(torch.tensor([4.0, 2.0, 1.0]))
        self.assertEqual(update_effective_rank(matrix, tau=2.0), 2)
        self.assertAlmostEqual(compute_truncated_trace_penalty(matrix, rank=1).item(), 3.0)

    def test_model_rejects_task_combinations(self):
        with self.assertRaisesRegex(ValueError, "ks_si_er"):
            DownstreamMultiTaskModelRAMUSA(
                upstream_model_type="wavlm_base",
                task_type="ks_er",
                embedding_dim_shared1=8,
                embedding_dim_shared2=6,
                layer_pooling_type="mean",
                dropout_prob_shared1=0.0,
                dropout_prob_shared2=0.0,
            )

    def test_trainer_updates_rank_using_fixed_tau(self):
        model = DownstreamMultiTaskModelRAMUSA(
            upstream_model_type="wavlm_base",
            task_type="ks_si_er",
            embedding_dim_shared1=8,
            embedding_dim_shared2=6,
            layer_pooling_type="mean",
            dropout_prob_shared1=0.0,
            dropout_prob_shared2=0.0,
            adapter_dim=4,
        )
        with torch.no_grad():
            for adapter in model.adapters:
                adapter.weight.zero_()
            model.adapters[0].weight[0, 0] = 2.0
            model.adapters[1].weight[0, 0] = 1.0

        one_sample = (
            torch.randn(3, 768),
            torch.tensor([0, -1, -1]),
        )
        training_cfg = {
            "num_epochs": 1,
            "batch_size": 1,
            "learning_rate": 0.001,
            "shuffle_train": False,
            "shuffle_val": False,
            "drop_last_train": False,
            "drop_last_val": False,
            "pin_memory": False,
            "num_workers": 0,
            "l1_lambda": 0.0,
            "l2_lambda": 0.0,
        }
        with tempfile.TemporaryDirectory() as output_dir:
            trainer = MultiTasksModelTrainerRAMUSA(
                model=model,
                device=torch.device("cpu"),
                task_type="ks_si_er",
                training_cfg=training_cfg,
                ramusa_cfg={
                    "lambda": 0.1,
                    "tau": 1.0,
                    "num_stages": 1,
                    "epochs_per_stage": 1,
                },
                results_root=str(Path(output_dir) / "results"),
                checkpoints_root=str(Path(output_dir) / "checkpoints"),
                training_data=[one_sample],
                validation_data=[one_sample],
                ignore_index=-1,
            )
            trainer._finish_stage(previous_rank=0)
            self.assertEqual(trainer.effective_rank, 1)
            self.assertEqual(trainer.tau, 1.0)


if __name__ == "__main__":
    unittest.main()
