"""Train/evaluate the final complete-linkage architecture inside this repository."""

import argparse
from contextlib import nullcontext
from datetime import datetime
import json
import logging
from pathlib import Path
import sys

from dotenv import load_dotenv

FINAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[3]
DOWNSTREAM_DIR = REPO_ROOT / "downstream"
# Legacy downstream modules import top-level utils/model/trainer/dataset names.
# Keep this folder's local utils package out of that namespace.
sys.path = [p for p in sys.path if Path(p or ".").resolve() != FINAL_DIR]
for p in (REPO_ROOT / "improvements", REPO_ROOT, DOWNSTREAM_DIR):
    sys.path.insert(0, str(p))

from dataset.load_embedding import LoadEmbedding
from evaluator.evaluator_model import MultiTasksModelEvaluator
from improvements.clustering.final_architecture.models.model import DownstreamMultiTaskModelNCMTL
from improvements.clustering.final_architecture.trainers.trainer import MultiTasksModelTrainerNCMTL
from improvements.seed_utils import set_seed
from improvements.tensorboard_utils import tensorboard_trainer
from utils.load_config import load_config
from utils.parse_transformer_layers import parse_transformer_layers
from utils.setup_device import set_device
from utils.setup_logging import setup_logging


def resolve_config(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(FINAL_DIR / "configs/config.yml"))
    parser.add_argument("--task_type", default=None, help="Unique tasks from ks, si, er, ic")
    parser.add_argument("--device_index", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)
    # Explicit relative config paths refer to the caller's working directory.
    config_path = Path(args.config).expanduser().resolve()
    cfg = load_config(str(config_path))
    task_type = args.task_type if args.task_type is not None else cfg["task_type"]
    tasks = task_type.split("_")
    if not tasks or len(tasks) != len(set(tasks)) or not set(tasks) <= DownstreamMultiTaskModelNCMTL.SUPPORTED_TASKS:
        parser.error("task_type must contain unique tasks from ks, si, er, ic")
    cfg["task_type"] = task_type
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.device_index is not None:
        cfg["device"]["index"] = args.device_index
    if cfg["device"]["index"] < 0:
        parser.error("device_index must be nonnegative")
    for key in ("results_root", "checkpoints_root"):
        configured = Path(cfg["paths"][key]).expanduser()
        path = configured if configured.is_absolute() else FINAL_DIR / configured
        cfg["paths"][key] = str(path.resolve() / task_type)
    return cfg, config_path


def tracking_context(cfg):
    if not cfg["mlflow"]["enabled"]:
        return nullcontext(None)
    try:
        import mlflow
        from improvements import mlflow_utils
        mlflow_utils.setup_mlflow(cfg)
        name = f"clustering_final_{cfg['task_type']}_{datetime.now().strftime('%Y_%m_%d_%H_%M_%S')}"
        return mlflow.start_run(run_name=name)
    except Exception as error:
        logging.warning("MLflow unavailable; local training continues: %s", error)
        return nullcontext(None)


def main(argv=None):
    cfg, config_path = resolve_config(argv)
    load_dotenv(REPO_ROOT / ".env")
    set_seed(cfg["seed"])
    setup_logging(run_name=f"final_{cfg['task_type']}", log_level=cfg["log_level"],
                  base_log_dir=str(FINAL_DIR / "logs"))
    device = set_device(device_type=cfg["device"]["type"], device_index=cfg["device"]["index"])
    layers = parse_transformer_layers(cfg["upstream"]["selected_transformer_layers"], cfg["upstream"]["model_type"])
    loader = LoadEmbedding(
        root_data_path=cfg["paths"]["root_data_path"], root_emb_path=cfg["paths"]["root_emb_path"],
        upstream_model_type=cfg["upstream"]["model_type"],
        frame_pooling_type=cfg["pooling"]["frame_pooling_type"],
        frame_pooling_param=cfg["pooling"]["frame_pooling_param"],
        transformer_layer_array=layers, device=device)
    train, val, test = loader.load_embedding(task_type=cfg["task_type"], subset_percentage=cfg["dataset"]["subset_percentage"])
    with tracking_context(cfg) as active_run:
        if active_run is not None:
            try:
                from improvements import mlflow_utils
                mlflow_utils.log_config_params(cfg)
            except Exception as error:
                logging.warning("MLflow config logging failed: %s", error)
        model = DownstreamMultiTaskModelNCMTL(
            upstream_model_type=cfg["upstream"]["model_type"], task_type=cfg["task_type"],
            layer_pooling_type=cfg["pooling"]["layer_pooling_type"],
            layer_pooling_param=(len(layers) if cfg["pooling"]["layer_pooling_type"] in ("weighted", "gated")
                                 else cfg["pooling"]["layer_pooling_param"]),
            **cfg["model"]).to(device)
        trainer = tensorboard_trainer(MultiTasksModelTrainerNCMTL)(
            model=model, device=device, task_type=cfg["task_type"], training_cfg=cfg["training"],
            results_root=cfg["paths"]["results_root"], checkpoints_root=cfg["paths"]["checkpoints_root"],
            training_data=train, validation_data=val, ignore_index=cfg["dataset"]["ignore_index"],
            ncmtl_cfg=cfg["ncmtl"], tensorboard_cfg=cfg["tensorboard"])
        with open(Path(trainer.results_dir) / "run_configuration.json", "w") as handle:
            json.dump({"config_source": str(config_path), "task_type": cfg["task_type"],
                       "device_index": cfg["device"]["index"], "actual_device": str(device), "config": cfg}, handle, indent=2)
        trainer.train()
        for tag in ("opt", "best", "epoch"):
            evaluator = MultiTasksModelEvaluator(
                model=model, device=device, task_type=cfg["task_type"], evaluation_cfg=cfg["evaluation"],
                results_root=cfg["paths"]["results_root"], checkpoints_root=cfg["paths"]["checkpoints_root"],
                dataset=test, checkpoint_tag=tag, ignore_index=cfg["dataset"]["ignore_index"],
                results_run_id=Path(trainer.results_dir).name, checkpoint_run_id=Path(trainer.ckpt_dir).name)
            stats = evaluator.write_metrics()
            evaluator.write_predictions_csv()
            if active_run is not None:
                try:
                    from improvements import mlflow_utils
                    mlflow_utils.log_eval_stats(stats, tag, trainer.task_array)
                except Exception as error:
                    logging.warning("MLflow evaluation logging failed: %s", error)
        if active_run is not None:
            try:
                import mlflow
                mlflow.log_artifacts(trainer.results_dir, artifact_path="results")
                for tag in ("best", "opt"):
                    path = trainer.model_checkpoint_path.replace(".pth", f"_{tag}.pth")
                    if Path(path).is_file():
                        mlflow.log_artifact(path, artifact_path="checkpoints")
            except Exception as error:
                logging.warning("MLflow artifact logging failed: %s", error)
    return Path(trainer.results_dir)


if __name__ == "__main__":
    main()
