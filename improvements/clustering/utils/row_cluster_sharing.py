"""Frozen per-row complete-linkage task clusters and distance-gated projection."""

import csv
import json
import math
from collections import Counter
from itertools import combinations
from pathlib import Path

import torch


def complete_linkage_partition(distances, task_names, full_distance, independent_distance):
    """Pure deterministic clustering of one symmetric normalized distance matrix.

    Returns task-index groups, their diameters, and beta. Singleton beta is zero.
    Ties and cluster IDs are ordered by task names, independent of input order.
    """
    if not (math.isfinite(full_distance) and math.isfinite(independent_distance)
            and 0 <= full_distance < independent_distance):
        raise ValueError("Cluster distance thresholds must be finite, nonnegative and increasing")
    n = len(task_names)
    if n < 1 or len(set(task_names)) != n:
        raise ValueError("Task names must be nonempty and distinct")
    q = torch.as_tensor(distances, dtype=torch.float64).detach().cpu()
    if q.shape != (n, n) or not torch.isfinite(q).all() or (q < 0).any():
        raise ValueError("Expected a finite nonnegative [tasks, tasks] distance matrix")
    if not torch.allclose(q, q.T) or not torch.allclose(q.diag(), torch.zeros(n, dtype=q.dtype)):
        raise ValueError("Distance matrix must be symmetric with zero diagonal")
    q = q.tolist()
    key = lambda group: tuple(sorted(task_names[i] for i in group))
    groups = sorted([(i,) for i in range(n)], key=key)
    while len(groups) > 1:
        choices = [(max(q[i][j] for i in a for j in b), key(a), key(b), x, y)
                   for x, a in enumerate(groups) for y, b in enumerate(groups) if x < y]
        distance, _, _, x, y = min(choices)
        if distance >= independent_distance:
            break
        merged = tuple(sorted(groups[x] + groups[y], key=lambda i: task_names[i]))
        groups = sorted([g for i, g in enumerate(groups) if i not in (x, y)] + [merged], key=key)
    result = []
    for group in groups:
        diameter = max((q[i][j] for i, j in combinations(group, 2)), default=0.0)
        beta = (max(0.0, min(1.0, (independent_distance - diameter)
                              / (independent_distance - full_distance))) if len(group) > 1 else 0.0)
        result.append((group, diameter, beta))
    return result


class RowClusterSharing:
    """Interface used by the trainer; old closest-pair sharing stays separate."""

    def __init__(self, results_dir, task_names, warmup_mode="adaptive",
                 warmup_min_epochs=3, warmup_max_epochs=10,
                 warmup_stability_threshold=0.90, warmup_stability_patience=2,
                 sharing_mode="soft", cluster_full_share_max_relative_distance=0.30,
                 cluster_independent_min_relative_distance=0.50,
                 warmup_beta_change_threshold=None, row_chunk_size=128, **legacy_options):
        self.task_names = list(task_names)
        if not self.task_names or len(set(self.task_names)) != len(self.task_names):
            raise ValueError("Complete linkage requires distinct task names")
        self.full_distance = float(cluster_full_share_max_relative_distance)
        self.independent_distance = float(cluster_independent_min_relative_distance)
        if not (math.isfinite(self.full_distance) and math.isfinite(self.independent_distance)
                and 0 <= self.full_distance < self.independent_distance):
            raise ValueError("Cluster distance thresholds must be finite, nonnegative and increasing")
        if sharing_mode != "soft":
            raise ValueError("Complete linkage currently supports row_sharing_mode: soft")
        if warmup_mode not in {"fixed", "adaptive"}:
            raise ValueError("row_warmup_mode must be fixed or adaptive")
        self.warmup_mode = warmup_mode
        self.warmup_min_epochs = int(warmup_min_epochs)
        self.warmup_max_epochs = int(warmup_max_epochs)
        self.stability_threshold = float(warmup_stability_threshold)
        self.patience = int(warmup_stability_patience)
        self.beta_threshold = None if warmup_beta_change_threshold is None else float(warmup_beta_change_threshold)
        self.row_chunk_size = int(row_chunk_size)
        if not (1 <= self.warmup_min_epochs <= self.warmup_max_epochs and self.patience >= 1
                and 0 <= self.stability_threshold <= 1
                and (self.beta_threshold is None or (math.isfinite(self.beta_threshold) and self.beta_threshold >= 0))
                and self.row_chunk_size >= 1):
            raise ValueError("Invalid complete-linkage warm-up or chunk settings")
        self.directory = Path(results_dir)
        self.assignments = None
        self.sharing_coefficients = None
        self.assignment_epoch = None
        self.ready_to_freeze = False
        self.freeze_reason = None
        self.stable_transition_count = 0
        self._previous = None
        self._groups = []
        self._device_groups = {}
        self._summary = None
        self.warmup_path = self.directory / "row_cluster_warmup_stability.csv"
        with self.warmup_path.open("w", newline="") as handle:
            csv.writer(handle).writerow(["epoch", "partition_agreement", "mean_absolute_beta_change",
                                        "stable_transition_count", "decision"])

    @property
    def initialized(self):
        return self.assignments is not None

    @torch.no_grad()
    def propose(self, weights):
        if len(weights) != len(self.task_names) or not weights:
            raise ValueError("One candidate matrix is required per task")
        shape = weights[0].shape
        if len(shape) != 2 or shape[0] < 1 or any(w.shape != shape for w in weights):
            raise ValueError("Candidate matrices must have matching nonempty [rows, dimensions] shapes")
        if any(not torch.isfinite(w).all() for w in weights):
            raise ValueError("Nonfinite candidate weights")
        rows, n = shape[0], len(weights)
        assignments = torch.empty((rows, n), dtype=torch.long)
        beta = torch.zeros((rows, n), dtype=torch.float64)
        diameters = torch.zeros_like(beta)
        for start in range(0, rows, self.row_chunk_size):
            end = min(rows, start + self.row_chunk_size)
            chunk = [w.detach()[start:end] for w in weights]
            norms = [torch.linalg.vector_norm(w, dim=1) for w in chunk]
            q = torch.zeros((end - start, n, n), dtype=torch.float64)
            for i, j in combinations(range(n), 2):
                distance = (torch.linalg.vector_norm(chunk[i] - chunk[j], dim=1)
                            / (norms[i] + norms[j]).clamp_min(1e-12)).cpu().double()
                q[:, i, j] = q[:, j, i] = distance
            for offset in range(end - start):
                for label, (group, diameter, coefficient) in enumerate(complete_linkage_partition(
                        q[offset], self.task_names, self.full_distance, self.independent_distance)):
                    assignments[start + offset, list(group)] = label
                    beta[start + offset, list(group)] = coefficient
                    diameters[start + offset, list(group)] = diameter
        return assignments, beta, diameters

    def observe_adaptive_warmup(self, weights, epoch):
        if self.warmup_mode != "adaptive" or self.initialized or self.ready_to_freeze:
            return False
        proposed = self.propose(weights)
        agreement = beta_change = None
        if self._previous is not None:
            agreement = float((proposed[0] == self._previous[0]).all(dim=1).double().mean())
            beta_change = float((proposed[1] - self._previous[1]).abs().mean())
            # Preserve the original pairwise warm-up policy: its sole pair
            # identity is always unchanged, even if its distance gate changes.
            if len(self.task_names) == 2 and self.beta_threshold is None:
                agreement = 1.0
        if epoch >= self.warmup_min_epochs:
            stable = (agreement is not None and agreement >= self.stability_threshold
                      and (self.beta_threshold is None or beta_change <= self.beta_threshold))
            self.stable_transition_count = self.stable_transition_count + 1 if stable else 0
        decision = "continue"
        if self.stable_transition_count >= self.patience or epoch >= self.warmup_max_epochs:
            self.ready_to_freeze = True
            self.assignment_epoch = int(epoch)
            stable_reason = ("partition and beta stability reached" if self.beta_threshold is not None
                             else "assignment stability reached")
            self.freeze_reason = (stable_reason if self.stable_transition_count >= self.patience
                                  else "maximum adaptive warm-up reached")
            decision = "freeze_stable" if self.stable_transition_count >= self.patience else "freeze_max_epoch"
            self._write_json("row_cluster_warmup_summary.json", {
                "actual_warmup_epochs": epoch, "freeze_reason": self.freeze_reason,
                "partition_agreement": agreement, "mean_absolute_beta_change": beta_change,
                "minimum_epochs": self.warmup_min_epochs, "maximum_epochs": self.warmup_max_epochs,
                "partition_threshold": self.stability_threshold, "beta_change_threshold": self.beta_threshold,
                "assignment_basis": ("sole_pair_identity" if len(self.task_names) == 2 and self.beta_threshold is None
                                     else "complete_partition"),
                "patience": self.patience,
            })
        with self.warmup_path.open("a", newline="") as handle:
            csv.writer(handle).writerow([epoch, agreement, beta_change, self.stable_transition_count, decision])
        self._previous = proposed
        return self.ready_to_freeze

    def _write_json(self, name, value):
        (self.directory / name).write_text(json.dumps(value, indent=2) + "\n")

    def initialize(self, weights, epoch):
        if self.initialized:
            return
        self.assignments, self.sharing_coefficients, self.diameters = self.propose(weights)
        self.assignment_epoch = int(epoch)
        self.freeze_reason = self.freeze_reason or "fixed warm-up completed"
        grouped_rows = {}
        size_counts, cluster_counts = Counter(), Counter()
        memberships = {"fully_shared": 0, "partially_shared": 0, "independent": 0}
        any_shared = set()
        with (self.directory / "row_cluster_assignments.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["row", "cluster_id", "tasks", "size", "diameter", "beta", "decision"])
            for row, labels in enumerate(self.assignments.tolist()):
                cluster_counts[len(set(labels))] += 1
                for label in sorted(set(labels)):
                    members = tuple(i for i, value in enumerate(labels) if value == label)
                    coefficient = float(self.sharing_coefficients[row, members[0]])
                    diameter = float(self.diameters[row, members[0]])
                    size_counts[len(members)] += 1
                    decision = ("independent" if coefficient == 0 else
                                "fully_shared" if coefficient == 1 else "partially_shared")
                    memberships[decision] += len(members)
                    writer.writerow([row, label, "|".join(self.task_names[i] for i in members),
                                     len(members), diameter, coefficient, decision])
                    if coefficient > 0:
                        any_shared.add(row)
                        grouped_rows.setdefault(members, []).append(row)
        self._groups = [(members, torch.tensor(indices, dtype=torch.long))
                        for members, indices in grouped_rows.items()]
        self._summary = {
            "strategy": "complete_linkage", "tasks": self.task_names,
            "frozen": True, "frozen_epoch": self.assignment_epoch, "freeze_reason": self.freeze_reason,
            "num_rows": len(self.assignments), "task_row_memberships": self.assignments.numel(),
            "cluster_size_counts": dict(size_counts), "clusters_per_row_distribution": dict(cluster_counts),
            "task_row_membership_counts": memberships,
            "rows_with_any_sharing": len(any_shared),
            "rows_without_sharing": len(self.assignments) - len(any_shared),
            "pair_co_membership_counts": self.assignment_counts(),
            "shared_pair_co_membership_counts": self.shared_assignment_counts(),
            "full_share_max_relative_distance": self.full_distance,
            "independent_min_relative_distance": self.independent_distance,
            "beta_task_membership_statistics": self.sharing_coefficient_statistics(),
        }
        self._write_json("row_cluster_assignment_summary.json", self._summary)
        # Explicit membership/coefficient state for analysis; model checkpoints remain weights-only.
        self._write_json("row_cluster_state.json", {
            "tasks": self.task_names, "assignments": self.assignments.tolist(),
            "coefficients": self.sharing_coefficients.tolist(), "diameters": self.diameters.tolist(),
            "assignment_epoch": self.assignment_epoch,
        })

    def summary(self):
        return self._summary or {"strategy": "complete_linkage", "frozen": False,
                                 "tasks": self.task_names, "freeze_reason": self.freeze_reason}

    def assignment_counts(self):
        return {f"{a}_{b}": int((self.assignments[:, i] == self.assignments[:, j]).sum())
                if self.initialized else 0
                for (i, a), (j, b) in combinations(enumerate(self.task_names), 2)}

    def shared_assignment_counts(self):
        return {f"{a}_{b}": int(((self.assignments[:, i] == self.assignments[:, j])
                                & (self.sharing_coefficients[:, i] > 0)).sum())
                if self.initialized else 0
                for (i, a), (j, b) in combinations(enumerate(self.task_names), 2)}

    def sharing_coefficient_statistics(self):
        x = self.sharing_coefficients
        if x is None:
            return dict.fromkeys(("mean", "median", "std", "min", "max"), 0.0)
        return {"mean": float(x.mean()), "median": float(x.median()),
                "std": float(x.std(unbiased=False)), "min": float(x.min()), "max": float(x.max())}

    def _prepared_groups(self, weights):
        key = (weights[0].device, weights[0].dtype)
        if key not in self._device_groups:
            self._device_groups[key] = [
                (members, indices.to(key[0]), self.sharing_coefficients[indices, members[0]]
                 .to(device=key[0], dtype=key[1]).unsqueeze(1))
                for members, indices in self._groups]
        return self._device_groups[key]

    @torch.no_grad()
    def share(self, weights):
        if not self.initialized:
            return
        for members, indices, beta in self._prepared_groups(weights):
            values = [weights[i].index_select(0, indices) for i in members]
            centre = torch.stack(values).mean(dim=0)
            for i, value in zip(members, values):
                weights[i].index_copy_(0, indices, value + beta * (centre - value))

    def cluster_loss(self, weights):
        loss = weights[0].new_zeros(())
        if not self.initialized:
            return loss
        for members, indices, beta in self._prepared_groups(weights):
            values = [weights[i].index_select(0, indices) for i in members]
            centre = torch.stack(values).mean(dim=0).detach()
            loss = loss + sum(torch.sum(beta * (value - centre).square()) for value in values)
        return loss

    def record_observed_stability(self, epoch, raw_values):
        # The existing read-only logger already saves raw pre-projection distances.
        # Raw distances alone cannot recompute normalized cluster partitions.
        return None

    @torch.no_grad()
    def capture_distance_diagnostics(self, weights, epoch, batch):
        """Read-only post-optimizer/pre-projection normalized distance snapshot."""
        norms = [torch.linalg.vector_norm(w.detach(), dim=1) for w in weights]
        snapshot = {"epoch": epoch, "batch": batch, "stage": "post_optimizer_pre_sharing",
                    "tasks": self.task_names, "values": {}}
        for i, j in combinations(range(len(weights)), 2):
            q = (torch.linalg.vector_norm(weights[i].detach() - weights[j].detach(), dim=1)
                 / (norms[i] + norms[j]).clamp_min(1e-12)).cpu()
            if not torch.isfinite(q).all():
                raise ValueError("Nonfinite normalized diagnostic distances")
            snapshot["values"][f"{self.task_names[i]}_{self.task_names[j]}"] = q.tolist()
        with (self.directory / "row_cluster_normalized_distances.jsonl").open("a") as handle:
            handle.write(json.dumps(snapshot) + "\n")
