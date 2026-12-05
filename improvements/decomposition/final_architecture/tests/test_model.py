"""Small CPU checks for every supported FTN task combination."""

import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(_REPO_ROOT))
from improvements.decomposition.final_architecture import run as final_run

import tempfile
import unittest
from itertools import combinations
from types import SimpleNamespace
import csv
import argparse
from unittest import mock
import yaml

import torch
from torch.utils.data import TensorDataset

from improvements.decomposition.final_architecture.models.model import DownstreamMultiTaskModelFTN
from improvements.decomposition.final_architecture.trainers.trainer import MultiTasksModelTrainerFTN
from improvements.decomposition.final_architecture.trainers.trainer import _TaskLossDispatcher
from improvements.decomposition.final_architecture.run import ALL_COMBINATIONS, _task_type_from_args, _write_summary
from evaluator.evaluator_model import MultiTasksModelEvaluator


COMBINATIONS = tuple(
    "_".join(tasks)
    for size in range(1, 5)
    for tasks in combinations(("ks", "si", "er", "ic"), size)
)
OUTPUT_DIMS = {"ks": 12, "si": 1251, "er": 4, "ic": 31}


class CombinationTests(unittest.TestCase):
    def test_model_matches_original_and_loads_checkpoints(self):
        from improvements.decomposition.models.ftn_model import (
            DownstreamMultiTaskModelFTN as OriginalModel,
        )

        for task_type in COMBINATIONS:
            with self.subTest(task_type=task_type):
                kwargs = dict(
                    upstream_model_type="wavlm_large", task_type=task_type,
                    embedding_dim_shared1=8, embedding_dim_shared2=8,
                    layer_pooling_type="smp", layer_pooling_param=1.0,
                    dropout_prob_shared1=0.4, dropout_prob_shared2=0.6,
                    ftn_rank=2,
                )
                old, new = OriginalModel(**kwargs), DownstreamMultiTaskModelFTN(**kwargs)
                new.load_state_dict(old.state_dict(), strict=True)
                x = torch.randn(2, 25, 1024)
                for model in (old, new):
                    model.train()
                    torch.manual_seed(42)
                    output = model(x)
                    sum(logits.square().mean() for logits in output.logits).backward()
                    if model is old:
                        expected = output
                    else:
                        for left, right in zip(expected.logits, output.logits):
                            torch.testing.assert_close(left, right, rtol=0, atol=0)
                for left, right in zip(old.parameters(), new.parameters()):
                    torch.testing.assert_close(left.grad, right.grad, rtol=0, atol=0)

    def test_config_and_shared_import_paths(self):
        import utils.load_config
        config = final_run.load_config(os.path.join(final_run._THIS_DIR, "configs/config.yml"))
        original = final_run.load_config(str(_REPO_ROOT / "improvements/decomposition/configs/ftn_config.yml"))
        for key in original:
            if key != "paths":
                self.assertEqual(config[key], original[key])
        self.assertEqual(config["paths"]["root_data_path"], original["paths"]["root_data_path"])
        self.assertEqual(config["paths"]["root_emb_path"], original["paths"]["root_emb_path"])
        self.assertEqual(Path(utils.load_config.__file__).resolve().parent, _REPO_ROOT / "downstream/utils")
        self.assertEqual(final_run._config_path("custom.yml"), os.path.abspath("custom.yml"))
        self.assertEqual(final_run._owner_relative_path("results"), os.path.join(final_run._THIS_DIR, "results"))

    def test_runner_train_and_evaluate(self):
        # Exercise the complete new runner with synthetic embeddings, temporary
        # outputs and disabled external tracking. Production settings stay intact.
        with tempfile.TemporaryDirectory() as root:
            config = final_run.load_config(os.path.join(final_run._THIS_DIR, "configs/config.yml"))
            config["device"] = {"type": "cpu", "index": 0}
            config["model"].update(embedding_dim_shared1=8, embedding_dim_shared2=8, ftn_rank=2)
            config["training"].update(num_epochs=1, batch_size=3, drop_last_train=False)
            config["evaluation"]["batch_size"] = 3
            config["paths"].update(results_root=os.path.join(root, "results"), checkpoints_root=os.path.join(root, "checkpoints"))
            config["task_type"] = "ks"
            path = os.path.join(root, "config.yml")
            with open(path, "w") as handle:
                yaml.safe_dump(config, handle)
            labels = torch.full((3, 3), -1, dtype=torch.long)
            labels[torch.arange(3), torch.arange(3)] = 0
            data = TensorDataset(torch.randn(3, 25, 1024), labels)
            with mock.patch.object(final_run, "LoadEmbedding") as loader, \
                 mock.patch.object(final_run, "mlflow"), \
                 mock.patch.multiple(final_run.mlflow_utils, setup_mlflow=mock.DEFAULT,
                                     log_config_params=mock.DEFAULT, log_eval_stats=mock.DEFAULT,
                                     log_epoch_stats=mock.DEFAULT), \
                 mock.patch.object(final_run, "setup_logging"), \
                 mock.patch.object(sys, "argv", ["run.py", "--config", path,
                                                "--task_type", "ks_si_er", "--seed", "7",
                                                "--device_index", "0"]):
                loader.return_value.load_embedding.return_value = (data, data, data)
                final_run.main()
            results = list(Path(root, "results", "KS_SI_ER").iterdir())
            self.assertEqual(len(results), 1)
            import json
            saved = json.loads((results[0] / "configuration.json").read_text())
            self.assertEqual(saved["config"]["seed"], 7)
            self.assertEqual(saved["config"]["task_type"], "ks_si_er")
            self.assertEqual(saved["config"]["device"]["index"], 0)
            for tag in ("opt", "best", "epoch"):
                self.assertTrue((results[0] / f"eval_metrics_{tag}.json").is_file())

    def test_task_defaults_and_validation(self):
        parser = argparse.ArgumentParser()
        args = SimpleNamespace(tasks=None, task_type=None)
        self.assertEqual(_task_type_from_args(args, parser, "er_ic"), "er_ic")
        for invalid in ("ks_ks", "unknown", "er_ks", ""):
            with self.subTest(invalid=invalid), self.assertRaises(SystemExit):
                _task_type_from_args(SimpleNamespace(tasks=None, task_type=invalid), parser)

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
