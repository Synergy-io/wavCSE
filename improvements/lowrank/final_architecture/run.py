"""Train and evaluate the selected fixed-threshold RAMUSA architecture."""

import argparse
import logging
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch
import yaml
from dotenv import load_dotenv

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = Path(__file__).resolve().parents[3]
_DOWNSTREAM_DIR = _REPO_ROOT / "downstream"
_IMPROVEMENTS_DIR = _REPO_ROOT / "improvements"

sys.path = [
    entry
    for entry in sys.path
    if Path(entry or os.getcwd()).resolve() != _THIS_DIR
]
sys.path[:0] = [str(_DOWNSTREAM_DIR), str(_REPO_ROOT), str(_IMPROVEMENTS_DIR)]

from dataset.load_embedding import LoadEmbedding
from evaluator.evaluator_model import MultiTasksModelEvaluator
from improvements.lowrank.final_architecture.models.model import (
    DownstreamMultiTaskModelRAMUSA,
)
from improvements.lowrank.final_architecture.trainers.trainer import (
    MultiTasksModelTrainerRAMUSA,
)
from utils.load_config import load_config
from utils.parse_transformer_layers import parse_transformer_layers
from utils.setup_device import set_device
from utils.setup_logging import setup_logging


TASK_ORDER = ("ks", "si", "er")


def parse_tasks(task_string: str) -> str:
    tasks = [token.strip().lower() for token in task_string.split("_")]
    if any(not task for task in tasks):
        raise ValueError(f"Invalid task list: {task_string!r}")
    unsupported = [task for task in tasks if task not in TASK_ORDER]
    if unsupported:
        raise ValueError(f"Unsupported RAMUSA task(s): {unsupported}")
    if len(set(tasks)) != len(tasks):
        raise ValueError(f"Duplicate RAMUSA task(s): {task_string!r}")
    canonical = tuple(task for task in TASK_ORDER if task in tasks)
    if canonical != TASK_ORDER:
        raise ValueError("This final RAMUSA architecture supports only ks_si_er.")
    return "_".join(canonical)


def _resolve_output_path(path_value: str) -> str:
    path = Path(os.path.expanduser(path_value))
    if not path.is_absolute():
        path = _THIS_DIR / path
    return str(path.resolve())


def main():
    parser = argparse.ArgumentParser(
        description="Train the selected fixed-threshold RAMUSA architecture"
    )
    parser.add_argument("--config", default=str(_THIS_DIR / "configs" / "config.yml"))
    parser.add_argument("--task_type", default=None)
    parser.add_argument("--device_index", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    config_path = Path(args.config).expanduser()
    if not config_path.is_absolute():
        config_path = Path.cwd() / config_path
    cfg = load_config(str(config_path.resolve()))
    task_value = args.task_type or "_".join(cfg["tasks"]["enabled"])
    try:
        task_type = parse_tasks(task_value)
    except ValueError as error:
        parser.error(str(error))

    seed = int(args.seed if args.seed is not None else cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    load_dotenv(str(_REPO_ROOT / ".env"))
    setup_logging(cfg["log_level"])
    device_index = (
        args.device_index
        if args.device_index is not None
        else cfg["device"]["index"]
    )
    device = set_device(cfg["device"]["type"], device_index)
    layers = parse_transformer_layers(
        cfg["upstream"]["selected_transformer_layers"],
        cfg["upstream"]["model_type"],
    )
    pooling_type = cfg["pooling"]["layer_pooling_type"]
    pooling_param = cfg["pooling"].get("layer_pooling_param")
    if pooling_type in ("weighted", "gated"):
        pooling_param = len(layers)

    loader = LoadEmbedding(
        root_data_path=os.path.expanduser(cfg["paths"]["root_data_path"]),
        root_emb_path=os.path.expanduser(cfg["paths"]["root_emb_path"]),
        upstream_model_type=cfg["upstream"]["model_type"],
        frame_pooling_type=cfg["pooling"]["frame_pooling_type"],
        frame_pooling_param=cfg["pooling"].get("frame_pooling_param"),
        transformer_layer_array=layers,
        device=device,
    )
    train_data, val_data, test_data = loader.load_embedding(
        task_type, subset_percentage=cfg["dataset"]["subset_percentage"]
    )

    output_paths = {
        key: _resolve_output_path(cfg["paths"][key])
        for key in ("results_root", "checkpoints_root")
    }
    model = DownstreamMultiTaskModelRAMUSA(
        upstream_model_type=cfg["upstream"]["model_type"],
        task_type=task_type,
        embedding_dim_shared1=cfg["model"]["embedding_dim_shared1"],
        embedding_dim_shared2=cfg["model"]["embedding_dim_shared2"],
        layer_pooling_type=pooling_type,
        layer_pooling_param=pooling_param,
        dropout_prob_shared1=cfg["model"]["dropout_prob_shared1"],
        dropout_prob_shared2=cfg["model"]["dropout_prob_shared2"],
        adapter_dim=cfg["model"].get("adapter_dim"),
    ).to(device)
    trainer = MultiTasksModelTrainerRAMUSA(
        model=model,
        device=device,
        task_type=task_type,
        training_cfg=cfg["training"],
        ramusa_cfg=cfg["ramusa"],
        results_root=output_paths["results_root"],
        checkpoints_root=output_paths["checkpoints_root"],
        training_data=train_data,
        validation_data=val_data,
        ignore_index=cfg["dataset"]["ignore_index"],
    )
    logging.info(
        "seed=%d | device=%s | tasks=%s | stages=%d | fixed_tau=%g | lambda=%g",
        seed,
        device,
        task_type,
        cfg["ramusa"]["num_stages"],
        cfg["ramusa"]["tau"],
        cfg["ramusa"]["lambda"],
    )
    trainer.train()

    run_id = os.path.basename(trainer.results_dir)
    for checkpoint_tag in ("opt", "best"):
        evaluator = MultiTasksModelEvaluator(
            model=model,
            device=device,
            task_type=task_type,
            evaluation_cfg=cfg["evaluation"],
            results_root=output_paths["results_root"],
            dataset=test_data,
            checkpoints_root=output_paths["checkpoints_root"],
            checkpoint_tag=checkpoint_tag,
            ignore_index=cfg["dataset"]["ignore_index"],
            results_run_id=run_id,
            checkpoint_run_id=run_id,
        )
        evaluator.write_metrics()
        evaluator.write_predictions_csv()


if __name__ == "__main__":
    main()
