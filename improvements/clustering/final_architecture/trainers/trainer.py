"""Selected NCMTL trainer: complete-linkage row clusters and adaptive beta freezing."""

import json
import logging
import math
import os
from typing import Dict

import torch
import torch.nn as nn

from trainer.trainer_model import MultiTasksModelTrainer
from trainer.trainer_utils import BatchStats, masked_accuracy, masked_ce_loss
from improvements.clustering.final_architecture.utils.row_cluster_sharing import RowClusterSharing
from improvements.clustering.final_architecture.utils.candidate_row_distances import CandidateRowDistanceLogger


class MultiTasksModelTrainerNCMTL(MultiTasksModelTrainer):
    """Final row-sharing architecture; reuses the shared training loop."""

    def __init__(self, *args, ncmtl_cfg, **kwargs):
        super().__init__(*args, **kwargs)
        if len(set(self.task_array)) != self.num_tasks or not set(self.task_array) <= self.model.SUPPORTED_TASKS:
            raise ValueError("Use distinct tasks from ks, si, er, ic")
        self.label_smoothing = float(self.training_cfg["label_smoothing"])
        if not 0 <= self.label_smoothing < 1:
            raise ValueError("label_smoothing must be in [0,1)")
        self.training_loss_fn = nn.CrossEntropyLoss(label_smoothing=self.label_smoothing)
        self.validation_loss_fn = nn.CrossEntropyLoss()
        clip = self.training_cfg.get("gradient_clip_norm")
        self.gradient_clip_norm = None if clip is None else float(clip)
        if self.gradient_clip_norm is not None and (not math.isfinite(self.gradient_clip_norm) or self.gradient_clip_norm <= 0):
            raise ValueError("gradient_clip_norm must be positive and finite or null")
        self.alpha = float(ncmtl_cfg["alpha"])
        if not math.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError("alpha must be finite and nonnegative")
        self.current_epoch = 0
        self.current_batch = 0
        self._expected_training_batches = None
        self._latest_row_distance_snapshot = None
        self.row_task_sharing = (
            RowClusterSharing(
                self.results_dir, self.task_array,
                cluster_full_share_max_relative_distance=ncmtl_cfg["cluster_full_share_max_relative_distance"],
                cluster_independent_min_relative_distance=ncmtl_cfg["cluster_independent_min_relative_distance"],
                warmup_beta_change_threshold=ncmtl_cfg["row_warmup_beta_change_threshold"],
                warmup_min_epochs=ncmtl_cfg["row_warmup_min_epochs"],
                warmup_max_epochs=ncmtl_cfg["row_warmup_max_epochs"],
                warmup_stability_threshold=ncmtl_cfg["row_warmup_stability_threshold"],
                warmup_stability_patience=ncmtl_cfg["row_warmup_stability_patience"],
                row_chunk_size=ncmtl_cfg["row_cluster_chunk_size"],
            ) if self.num_tasks > 1 else None
        )
        self.row_distance_logger = (
            CandidateRowDistanceLogger(self.results_dir, self.task_array)
            if ncmtl_cfg["log_candidate_row_distances"] and self.num_tasks > 1 else None
        )
        logging.info("complete_linkage_start | tasks=%s | candidate_dim=%d | alpha=%g | parameters=%s",
                     self.task_array, self.model.candidate_dim, self.alpha, ncmtl_cfg)

    def _process_data_loader(self, data_loader, train_mode):
        if train_mode:
            self.current_epoch += 1
            self.current_batch = 0
            self._latest_row_distance_snapshot = None
            self._expected_training_batches = len(data_loader)
            sharing = self.row_task_sharing
            if sharing is not None and not sharing.initialized and sharing.ready_to_freeze:
                sharing.initialize(self.model.get_candidate_weight_tensors(), sharing.assignment_epoch)
                sharing.share(self.model.get_candidate_weight_tensors())
                logging.info("row_clusters_frozen | epoch=%d | summary=%s",
                             sharing.assignment_epoch, sharing.summary())
        stats = super()._process_data_loader(data_loader, train_mode=train_mode)
        if train_mode and self._latest_row_distance_snapshot is not None:
            self.row_distance_logger.write(self._latest_row_distance_snapshot)
        if train_mode and self.row_task_sharing is not None and not self.row_task_sharing.initialized:
            sharing = self.row_task_sharing
            ready = sharing.observe_adaptive_warmup(self.model.get_candidate_weight_tensors(), self.current_epoch)
            logging.info("row_cluster_warmup | epoch=%d | stable_transitions=%d | ready=%s",
                         self.current_epoch, sharing.stable_transition_count, ready)
        return stats

    def _process_batch(self, batch, train_mode: bool) -> BatchStats:
        input_seq, labels_list = self._unpack_batch(batch)
        self.optimizer.zero_grad(set_to_none=True)

        outputs = self.model(input_seq=input_seq)
        logits_tuple = outputs.logits
        pred_tuple = outputs.prediction
        loss_weight = 1.0 / float(self.num_tasks)
        loss_all = torch.tensor(0.0, device=self.device)

        loss_task: Dict[int, float] = {}
        batch_task: Dict[int, int] = {}
        correct_task: Dict[int, int] = {}
        samples_task: Dict[int, int] = {}
        valid_count_task: Dict[int, int] = {}

        per_task_losses = {}
        prediction_loss_fn = (
            self.training_loss_fn if train_mode else self.validation_loss_fn
        )
        for task_index in range(self.num_tasks):
            loss, valid = masked_ce_loss(
                logits=logits_tuple[task_index],
                labels=labels_list[task_index],
                loss_fn=prediction_loss_fn,
                ignore_index=self.ignore_index,
            )
            per_task_losses[task_index] = loss
            valid_count_task[task_index] = valid

        for task_index in range(self.num_tasks):
            raw_loss = per_task_losses[task_index]
            task_loss, loss_all, present = self._calculate_total_loss(
                raw_loss, loss_all, loss_weight
            )
            loss_task[task_index] = float(task_loss.item()) if raw_loss is not None else 0.0
            batch_task[task_index] = int(present)

        cluster_loss = (self.row_task_sharing.cluster_loss(self.model.get_candidate_weight_tensors())
                        if self.row_task_sharing is not None
                        else self.model.candidate_layers[0].weight.new_zeros(()))
        loss_all = loss_all + self.alpha * cluster_loss

        l1_reg = torch.tensor(0.0, device=self.device)
        l2_reg = torch.tensor(0.0, device=self.device)
        for parameter in self.model.parameters():
            l1_reg = l1_reg + torch.sum(torch.abs(parameter))
            l2_reg = l2_reg + torch.sum(torch.square(parameter))
        loss_all = loss_all + self.l1_lambda * l1_reg + self.l2_lambda * l2_reg

        if train_mode:
            self.current_batch += 1
            loss_all.backward()
            if self.gradient_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=self.gradient_clip_norm,
                    error_if_nonfinite=True,
                )
            self.optimizer.step()
            if (
                self.row_distance_logger is not None
                and self._expected_training_batches is not None
                and self.current_batch == self._expected_training_batches
            ):
                # Capture task divergence after learning but before NCMTL copies
                # cluster centres back into the candidate matrices.
                self._latest_row_distance_snapshot = self.row_distance_logger.capture(
                    self.model,
                    epoch=self.current_epoch,
                    batch=self.current_batch,
                )
                if self.row_task_sharing is not None:
                    self.row_task_sharing.capture_distance_diagnostics(
                        self.model.get_candidate_weight_tensors(), self.current_epoch, self.current_batch)
            if self.current_batch == self._expected_training_batches:
                logging.info("ncmtl_cluster_penalty | epoch=%d | unscaled=%g | alpha_scaled=%g",
                             self.current_epoch, float(cluster_loss.detach()), float(self.alpha * cluster_loss.detach()))
            if self.row_task_sharing is not None:
                self.row_task_sharing.share(self.model.get_candidate_weight_tensors())

        correct_all = 0
        samples_all = 0
        for task_index in range(self.num_tasks):
            correct, samples = masked_accuracy(
                pred_tuple[task_index],
                labels_list[task_index],
                ignore_index=self.ignore_index,
            )
            correct_task[task_index] = correct
            samples_task[task_index] = samples
            correct_all += correct
            samples_all += samples

        self._save_debug_counts("train" if train_mode else "val", valid_count_task)
        return BatchStats(
            loss_all=float(loss_all.item()),
            batch_all=1,
            loss_task=loss_task,
            batch_task=batch_task,
            correct_task=correct_task,
            samples_task=samples_task,
            correct_all=correct_all,
            samples_all=samples_all,
            valid_count_task=valid_count_task,
        )

    def _epoch_report_line(self, epoch, phase, stats):
        try:
            import mlflow
            from improvements import mlflow_utils

            if mlflow.active_run() is not None:
                learning_rate = None
                if phase == "val":
                    learning_rate = float(self.optimizer.param_groups[0]["lr"])
                mlflow_utils.log_epoch_stats(
                    epoch, phase, stats, self.task_array, learning_rate=learning_rate
                )
        except Exception as error:
            logging.warning("NCMTL live MLflow metric logging failed: %s", error)
        return super()._epoch_report_line(epoch, phase, stats)

    def train(self):
        super().train()
        summary = (self.row_task_sharing.summary() if self.row_task_sharing is not None else
                   {"strategy": "no_sharing_single_task", "frozen": False,
                    "independent_rows": self.model.candidate_dim})
        with open(os.path.join(self.results_dir, "cluster_summary.json"), "w") as handle:
            json.dump({"task_type": self.task_type, **summary}, handle, indent=2)
