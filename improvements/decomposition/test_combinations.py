"""Small CPU checks for every supported FTN task combination."""

import os
import tempfile
import unittest
from itertools import combinations
from types import SimpleNamespace
import csv
import argparse

import torch
from torch.utils.data import TensorDataset

from improvements.decomposition.models.ftn_model import DownstreamMultiTaskModelFTN
from improvements.decomposition.trainers.ftn_trainer import MultiTasksModelTrainerFTN
from improvements.decomposition.trainers.ftn_trainer import _TaskLossDispatcher
from improvements.decomposition.run_ftn import ALL_COMBINATIONS, _task_type_from_args, _write_summary
from evaluator.evaluator_model import MultiTasksModelEvaluator


COMBINATIONS = tuple(
    "_".join(tasks)
    for size in range(1, 5)
    for tasks in combinations(("ks", "si", "er", "ic"), size)
)
OUTPUT_DIMS = {"ks": 12, "si": 1251, "er": 4, "ic": 31}


class CombinationTests(unittest.TestCase):
    def test_cli_task_selection(self):
        parser = argparse.ArgumentParser()
        for task_type in COMBINATIONS:
            tasks = ["SID" if task == "si" else task.upper() for task in task_type.split("_")]
            self.assertEqual(
                _task_type_from_args(SimpleNamespace(tasks=tasks, task_type=None), parser),
                task_type,
            )
        self.assertEqual(
            _task_type_from_args(SimpleNamespace(tasks=None, task_type=None), parser),
            "ks_si_er",
        )

    def test_forward_backward_and_smoke_training(self):
        torch.manual_seed(42)
        with tempfile.TemporaryDirectory() as root:
            for task_type in COMBINATIONS:
                with self.subTest(task_type=task_type):
                    model = DownstreamMultiTaskModelFTN(
                        upstream_model_type="wavlm_large",
                        task_type=task_type,
                        embedding_dim_shared1=8,
                        embedding_dim_shared2=8,
                        layer_pooling_type="smp",
                        layer_pooling_param=1.0,
                        dropout_prob_shared1=0.0,
                        dropout_prob_shared2=0.0,
                        ftn_rank=2,
                    )
                    tasks = task_type.split("_")
                    self.assertEqual(tuple(model.active_tasks), tuple(tasks))
                    self.assertEqual(len(model.task_updates), len(tasks))
                    self.assertEqual(len(model.get_delta_cosine_similarities()), len(tasks) * (len(tasks) - 1) // 2)
                    self.assertEqual(
                        _TaskLossDispatcher(tasks, 0.05).smoothing_by_task(),
                        {task: 0.05 if task == "er" else 0.0 for task in tasks},
                    )
                    x = torch.randn(2, 25, 1024, requires_grad=True)
                    output = model(x)
                    self.assertEqual(len(output.logits), len(tasks))
                    for task, logits, head in zip(tasks, output.logits, model.classifiers):
                        self.assertEqual(tuple(logits.shape), (2, OUTPUT_DIMS[task]))
                        self.assertEqual(head.out_features, OUTPUT_DIMS[task])
                    loss = sum(logits.square().mean() for logits in output.logits)
                    loss.backward()
                    self.assertTrue(torch.all(x.grad.abs().sum(dim=(0, 2)) > 0))
                    self.assertIsNotNone(model.hidden_layer.weight.grad)
                    for update in model.task_updates:
                        self.assertIsNotNone(update.up.weight.grad)
                    with self.assertRaises(ValueError):
                        model(torch.randn(2, 24, 1024))

                    labels = torch.full((len(tasks), len(tasks)), -1, dtype=torch.long)
                    labels[torch.arange(len(tasks)), torch.arange(len(tasks))] = 0
                    dataset = TensorDataset(torch.randn(len(tasks), 25, 1024), labels)
                    run_root = os.path.join(root, task_type)
                    trainer = MultiTasksModelTrainerFTN(
                        model=model, device=torch.device("cpu"), task_type=task_type,
                        training_cfg={"num_epochs": 1, "batch_size": len(tasks),
                                      "learning_rate": 0.001, "saved_checkpoint_count": 1,
                                      "drop_last_train": False, "shuffle_train": False,
                                      "pin_memory": False},
                        results_root=os.path.join(run_root, "results"),
                        checkpoints_root=os.path.join(run_root, "checkpoints"),
                        training_data=dataset, validation_data=dataset,
                        diagnostics_cfg={"shared_gradient_analysis": False},
                    )
                    trainer.train()
                    evaluator = MultiTasksModelEvaluator(
                        model=model, device=torch.device("cpu"), task_type=task_type,
                        evaluation_cfg={"batch_size": len(tasks), "pin_memory": False},
                        results_root=os.path.join(run_root, "results"), dataset=dataset,
                        checkpoints_root=os.path.join(run_root, "checkpoints"),
                        checkpoint_tag="opt",
                        results_run_id=os.path.basename(trainer.results_dir),
                        checkpoint_run_id=os.path.basename(trainer.ckpt_dir),
                    )
                    stats = evaluator.write_metrics()
                    self.assertEqual(len(stats.accuracy_task), len(tasks))
                    self.assertEqual(stats.total_samples_task, {i: 1 for i in range(len(tasks))})
                    self.assertTrue(os.path.isfile(evaluator.metrics_path_all))

    def test_summary_adds_ic_without_losing_existing_results(self):
        self.assertEqual(ALL_COMBINATIONS, COMBINATIONS)
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "summary.csv")
            with open(path, "w", newline="") as handle:
                handle.write("Combination,KS Accuracy,SID Accuracy,ER Accuracy\n")
                handle.write("ks_si_er,0.91,0.92,0.93\n")
            _write_summary(root, "ks_ic", SimpleNamespace(accuracy_task={0: 0.8, 1: 0.7}))
            with open(path, newline="") as handle:
                rows = {row["Combination"]: row for row in csv.DictReader(handle)}
            self.assertEqual(len(rows), 15)
            self.assertEqual(rows["ks_si_er"]["SID Accuracy"], "0.92")
            self.assertEqual(rows["ks_si_er"]["IC Accuracy"], "N/A")
            self.assertEqual(rows["ks_ic"]["KS Accuracy"], "0.8")
            self.assertEqual(rows["ks_ic"]["IC Accuracy"], "0.7")


if __name__ == "__main__":
    unittest.main()
