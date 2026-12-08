"""Mathematical helpers for fixed-threshold RAMUSA."""

import torch


def compute_truncated_trace_penalty(
    task_parameter_matrix: torch.Tensor, rank: int
) -> torch.Tensor:
    """Return the sum of singular values after the first ``rank`` values."""
    singular_values = torch.linalg.svdvals(task_parameter_matrix)
    if not 0 <= rank <= singular_values.numel():
        raise ValueError(
            f"rank must satisfy 0 <= rank <= {singular_values.numel()}, got {rank}"
        )
    return singular_values[rank:].sum()


def update_effective_rank(task_parameter_matrix: torch.Tensor, tau: float) -> int:
    """Count singular values at or above the fixed RAMUSA threshold."""
    if tau < 0:
        raise ValueError("tau must be non-negative")
    singular_values = torch.linalg.svdvals(task_parameter_matrix)
    return int((singular_values >= tau).sum().item())
