"""Train and evaluate configurable FTN-inspired wavCSE task combinations.

Usage:
    python run.py --task_type ks_si_er --config configs/config.yml \
        --device_index 0
"""

import argparse
import csv
import fcntl
import json
import logging
import os
import random
import sys
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from dotenv import load_dotenv


_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = str(Path(__file__).resolve().parents[3])
_IMPROVEMENTS_DIR = os.path.join(_REPO_ROOT, "improvements")
_DOWNSTREAM_DIR = os.path.join(_REPO_ROOT, "downstream")

# downstream/utils is a namespace package; the local utils package would
# otherwise take precedence even when downstream appears first on sys.path.
sys.path[:] = [path for path in sys.path if os.path.abspath(path) != _THIS_DIR]
for path in (_REPO_ROOT, _DOWNSTREAM_DIR, _IMPROVEMENTS_DIR):
    if path in sys.path:
        sys.path.remove(path)
    sys.path.insert(0, path)

import mlflow
import mlflow_utils
from seed_utils import set_seed

from dataset.load_embedding import LoadEmbedding
from improvements.decomposition.final_architecture.models.model import DownstreamMultiTaskModelFTN
from improvements.decomposition.final_architecture.trainers.trainer import (
    MultiTasksModelTrainerFTN,
    _TaskLossDispatcher,
)
from evaluator.evaluator_model import MultiTasksModelEvaluator
from utils.load_config import load_config
from utils.parse_transformer_layers import parse_transformer_layers
from utils.setup_device import set_device
from utils.setup_logging import setup_logging

TASK_LABELS = {"ks": "KS Accuracy", "si": "SID Accuracy", "er": "ER Accuracy", "ic": "IC Accuracy"}
ALL_COMBINATIONS = tuple(
    "_".join(tasks)
    for size in range(1, len(DownstreamMultiTaskModelFTN.TASK_ORDER) + 1)
    for tasks in combinations(DownstreamMultiTaskModelFTN.TASK_ORDER, size)
)


class _LiveMlflowTrainer(MultiTasksModelTrainerFTN):
    """Add MLflow diagnostics and configurable clipping to the standard trainer."""

    def _epoch_report_line(self, epoch, phase, stats):
        learning_rate = None
        if phase == "val":
            learning_rate = float(self.optimizer.param_groups[0]["lr"])
        mlflow_utils.log_epoch_stats(
            epoch, phase, stats, self.task_array, learning_rate=learning_rate
        )

        balanced_accuracy = sum(stats.accuracy_task.values()) / len(
            stats.accuracy_task
        )
        diagnostics = {f"{phase}_balanced_task_acc": balanced_accuracy}

        if phase == "train":
            diagnostics.update(self.consume_shared_gradient_stats())
            gradient_stats = self.consume_gradient_norm_stats()
            if gradient_stats is not None:
                diagnostics.update(
                    {
                        "train_grad_norm_mean_before_clip": gradient_stats["mean"],
                        "train_grad_norm_max_before_clip": gradient_stats["max"],
                    }
                )

        if phase == "val":
            shared_weight_norm = self.model.get_shared_weight_norm()
            diagnostics["shared_fc2_weight_norm"] = shared_weight_norm
            diagnostics.update(
                {
                    f"delta_norm_{task}": norm
                    for task, norm in self.model.get_delta_norms().items()
                }
            )
            diagnostics.update(
                {
                    f"relative_delta_norm_{task}": norm
                    for task, norm in self.model.get_relative_delta_norms().items()
                }
            )
            diagnostics.update(
                {
                    f"delta_cosine_similarity_{pair}": similarity
                    for pair, similarity in (
                        self.model.get_delta_cosine_similarities().items()
                    )
                }
            )
        mlflow.log_metrics(diagnostics, step=epoch)
        return super()._epoch_report_line(epoch, phase, stats)


class _LabelSmoothingEvaluator(MultiTasksModelEvaluator):
    """Evaluate with the same per-task loss criteria used by FTN training."""

    def __init__(self, *args, er_label_smoothing: float, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_fn = _TaskLossDispatcher(self.task_array, er_label_smoothing)

    def _process_batch(self, batch):
        self.loss_fn.reset()
        return super()._process_batch(batch)


def _owner_relative_path(path: str) -> str:
    expanded = os.path.expanduser(path)
    if os.path.isabs(expanded):
        return expanded
    return os.path.join(_THIS_DIR, expanded)


def _config_path(path: str) -> str:
    expanded = os.path.expanduser(path)
    if os.path.isabs(expanded):
        return expanded
    return os.path.abspath(expanded)


def _parameter_counts(model: DownstreamMultiTaskModelFTN) -> dict[str, int]:
    per_task = [sum(p.numel() for p in update.parameters()) for update in model.task_updates]
    if len(set(per_task)) != 1:
        raise ValueError(f"Expected equal per-task adapter sizes, got {per_task}")
    adapter_total = sum(per_task)
    return {
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        "shared_fc2_parameters": sum(
            p.numel() for p in model.hidden_layer.parameters()
        ),
        "task_adapter_parameters_per_task": per_task[0],
        "task_adapter_parameters_total": adapter_total,
        "ftn_specific_parameters_total": adapter_total,
        "task_update_parameters_per_task": per_task[0],
        "task_update_parameters_total": adapter_total,
        "ftn_total_rank": model.ftn_rank * len(model.active_tasks),
        "rank": model.ftn_rank,
        "ftn_rank": model.ftn_rank,
        **{f"ftn_rank_{task}": model.ftn_rank for task in model.active_tasks},
    }


def _task_type_from_args(args, parser, default_task_type="ks_si_er"):
    aliases = {"KS": "ks", "SID": "si", "SI": "si", "ER": "er", "IC": "ic"}
    if args.tasks and args.task_type:
        parser.error("Use either --tasks or --task_type")
    if args.tasks:
        try:
            selected = {aliases[task.upper()] for task in args.tasks}
        except KeyError:
            parser.error("--tasks accepts only KS SID ER IC")
        if len(selected) != len(args.tasks):
            parser.error("Duplicate tasks are not allowed")
        return "_".join(task for task in DownstreamMultiTaskModelFTN.TASK_ORDER if task in selected)
    task_type = args.task_type if args.task_type is not None else default_task_type
    if not isinstance(task_type, str):
        parser.error("task_type must be an ordered subset of ks_si_er_ic")
    tasks = task_type.split("_")
    if not tasks or len(set(tasks)) != len(tasks) or tasks != [
        task for task in DownstreamMultiTaskModelFTN.TASK_ORDER if task in tasks
    ]:
        parser.error("--task_type must be an ordered subset of ks_si_er_ic")
    return task_type


def _write_summary(results_root, task_type, stats):
    path = os.path.join(results_root, "summary.csv")
    columns = ["Combination", *TASK_LABELS.values()]
    def empty_row(combination):
        active = combination.split("_")
        return {"Combination": combination, **{
            column: ("" if task in active else "N/A")
            for task, column in TASK_LABELS.items()
        }}

    # Separate runs may finish together on different GPUs. Serialize the
    # read-modify-write so one run cannot discard another run's summary row.
    with open(path + ".lock", "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = {}
        if os.path.isfile(path):
            with open(path, newline="") as handle:
                rows = {row["Combination"]: row for row in csv.DictReader(handle)}
        row = empty_row(task_type)
        for index, task in enumerate(task_type.split("_")):
            row[TASK_LABELS[task]] = stats.accuracy_task[index]
        rows[task_type] = row
        with open(path, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for combination in ALL_COMBINATIONS:
                writer.writerow({**empty_row(combination), **rows.get(combination, {})})


def _set_seed(seed: int) -> None:
    """Seed experiment RNGs without forcing unsupported deterministic kernels."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate FTN-inspired wavCSE decomposition"
    )
    parser.add_argument("--task_type", help="Ordered task subset, e.g. ks_er; defaults to config task_type")
    parser.add_argument("--tasks", nargs="+", help="Active tasks: KS SID ER IC")
    parser.add_argument(
        "--config",
        default=os.path.join(_THIS_DIR, "configs", "config.yml"),
        help="Path to the FTN YAML configuration",
    )
    parser.add_argument(
        "--device_index", type=int, default=None, help="Override the config GPU index"
    )
    parser.add_argument("--seed", type=int, default=None, help="Override the config seed")
    args = parser.parse_args()

    load_dotenv(os.path.join(_REPO_ROOT, ".env"))
    cfg = load_config(_config_path(args.config))
    task_type = _task_type_from_args(args, parser, cfg["task_type"])
    cfg["task_type"] = task_type
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.device_index is not None:
        cfg["device"]["index"] = args.device_index
    setup_logging(
        log_level=cfg["log_level"],
        base_log_dir=os.path.join(_THIS_DIR, "logs"),
    )
    seed = int(cfg.get("seed", 42))
    _set_seed(seed)
    logging.info("Experiment seed: %d", seed)

    device_index = (
        args.device_index if args.device_index is not None else cfg["device"]["index"]
    )
    if cfg["device"]["type"].lower() == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested, but PyTorch cannot access a GPU. "
                "Check nvidia-smi and the CUDA driver before starting this run."
            )
        if device_index < 0 or device_index >= torch.cuda.device_count():
            raise ValueError(
                f"GPU index {device_index} is unavailable; "
                f"PyTorch sees {torch.cuda.device_count()} CUDA device(s)."
            )
    device = set_device(cfg["device"]["type"], device_index)

    transformer_layers = parse_transformer_layers(
        transformer_layers=cfg["upstream"]["selected_transformer_layers"],
        upstream_model_type=cfg["upstream"]["model_type"],
    )
    if cfg["upstream"]["model_type"] != "wavlm_large" or transformer_layers != list(range(25)):
        raise ValueError("FTN experiments require wavlm_large and ordered hidden states 0..24")
    layer_pooling_type = cfg["pooling"]["layer_pooling_type"]
    layer_pooling_param = (
        len(transformer_layers)
        if layer_pooling_type in {"weighted", "gated"}
        else cfg["pooling"]["layer_pooling_param"]
    )

    results_root = os.path.join(_owner_relative_path(cfg["paths"]["results_root"]), task_type.upper())
    checkpoints_root = os.path.join(_owner_relative_path(cfg["paths"]["checkpoints_root"]), task_type.upper())

    mlflow_utils.setup_mlflow(cfg)
    model_cfg = cfg["model"]
    er_label_smoothing = float(cfg["training"].get("er_label_smoothing", 0.0))
    run_name = (
        f"ftn_r{model_cfg['ftn_rank']}_erls{int(er_label_smoothing * 100):03d}_"
        f"{task_type}_"
        f"{datetime.now().strftime('%Y_%m_%d_%H_%M_%S')}"
    )

    with mlflow.start_run(run_name=run_name):
        mlflow_utils.log_config_params(cfg)
        mlflow.log_param("task_type", task_type)
        mlflow.log_param("architecture", "shared_fc2_private_adapter")
        mlflow.log_param("er_label_smoothing", er_label_smoothing)

        loader = LoadEmbedding(
            root_data_path=cfg["paths"]["root_data_path"],
            root_emb_path=cfg["paths"]["root_emb_path"],
            upstream_model_type=cfg["upstream"]["model_type"],
            frame_pooling_type=cfg["pooling"]["frame_pooling_type"],
            frame_pooling_param=cfg["pooling"]["frame_pooling_param"],
            transformer_layer_array=transformer_layers,
            device=device,
        )
        train_data, val_data, test_data = loader.load_embedding(
            task_type=task_type,
            subset_percentage=cfg["dataset"]["subset_percentage"],
        )
        for split_name, dataset in (("train", train_data), ("validation", val_data), ("test", test_data)):
            if len(dataset) == 0:
                raise ValueError(f"Empty {split_name} split for {task_type}")
            sample, labels = dataset[0]
            if tuple(sample.shape) != (25, 1024) or labels.numel() != len(task_type.split("_")):
                raise ValueError(f"Incompatible {split_name} embedding/labels: {tuple(sample.shape)}, {tuple(labels.shape)}")

        model = DownstreamMultiTaskModelFTN(
            upstream_model_type=cfg["upstream"]["model_type"],
            task_type=task_type,
            embedding_dim_shared1=model_cfg["embedding_dim_shared1"],
            embedding_dim_shared2=model_cfg["embedding_dim_shared2"],
            layer_pooling_type=layer_pooling_type,
            layer_pooling_param=layer_pooling_param,
            dropout_prob_shared1=model_cfg["dropout_prob_shared1"],
            dropout_prob_shared2=model_cfg["dropout_prob_shared2"],
            ftn_rank=model_cfg["ftn_rank"],
        ).to(device)
        mlflow.log_params(_parameter_counts(model))

        trainer = _LiveMlflowTrainer(
            model=model,
            device=device,
            task_type=task_type,
            training_cfg=cfg["training"],
            results_root=results_root,
            checkpoints_root=checkpoints_root,
            training_data=train_data,
            validation_data=val_data,
            ignore_index=cfg["dataset"]["ignore_index"],
            diagnostics_cfg=cfg.get("diagnostics", {}),
        )
        with open(os.path.join(trainer.results_dir, "configuration.json"), "w") as handle:
            json.dump({"task_type": task_type, "selected_transformer_layers": transformer_layers, "config": cfg}, handle, indent=2, default=str)
        trainer.train()

        results_run_id = os.path.basename(trainer.results_dir)
        checkpoint_run_id = os.path.basename(trainer.ckpt_dir)
        for tag in ("opt", "best", "epoch"):
            evaluator = _LabelSmoothingEvaluator(
                model=model,
                device=device,
                task_type=task_type,
                evaluation_cfg=cfg["evaluation"],
                results_root=results_root,
                dataset=test_data,
                checkpoints_root=checkpoints_root,
                checkpoint_tag=tag,
                ignore_index=cfg["dataset"]["ignore_index"],
                results_run_id=results_run_id,
                checkpoint_run_id=checkpoint_run_id,
                er_label_smoothing=er_label_smoothing,
            )
            stats = evaluator.write_metrics()
            with open(os.path.join(trainer.results_dir, f"eval_metrics_{tag}.json"), "w") as handle:
                json.dump({"checkpoint": tag, "task_type": task_type, "accuracy_all": stats.accuracy_all,
                           "loss_all": stats.avg_loss_all, "tasks": {task: {"accuracy": stats.accuracy_task[i],
                           "loss": stats.avg_loss_task[i], "samples": stats.total_samples_task[i]}
                           for i, task in enumerate(trainer.task_array)}}, handle, indent=2)
            if tag == "opt":
                _write_summary(os.path.dirname(results_root), task_type, stats)
            evaluator.write_predictions_csv()
            mlflow_utils.log_eval_stats(stats, tag, trainer.task_array)

        mlflow.log_metrics(
            {
                f"final_delta_norm_{task}": norm
                for task, norm in model.get_delta_norms().items()
            }
        )
        mlflow.log_metrics(
            {
                f"final_relative_delta_norm_{task}": norm
                for task, norm in model.get_relative_delta_norms().items()
            }
        )
        mlflow.log_metric(
            "final_shared_fc2_weight_norm", model.get_shared_weight_norm()
        )
        mlflow.log_artifacts(trainer.ckpt_dir, artifact_path="checkpoints")
        mlflow.log_artifacts(trainer.results_dir, artifact_path="results")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logging.exception("FTN run failed")
        raise
