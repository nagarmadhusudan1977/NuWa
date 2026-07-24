"""Non-target class suppression (head focus) for visual task specialization."""

from __future__ import annotations

import torch

from nuwa.core.interfaces import SubTask, VitAdapter


def apply_head_focus(
    adapter: VitAdapter, sub_task: SubTask, non_target_bias: float = -1e9
) -> None:
    """Mutate the model classifier head in-place to suppress non-target predictions.

    Zeros out weight rows for non-target classes and assigns a large negative bias
    to them. Target class weights and biases are left unmodified.

    Args:
        adapter: VitAdapter wrapping the vision transformer model.
        sub_task: SubTask containing the list of target class IDs.
        non_target_bias: Bias value to assign to non-target classes (default -1e9).

    Raises:
        ValueError: If any target class ID is out of range for the classifier head.
    """
    head = adapter.head()
    num_classes = head.weight.shape[0]

    # Pre-validation check to prevent partial mutation
    for class_id in sub_task.class_ids:
        if class_id < 0 or class_id >= num_classes:
            raise ValueError(
                f"Class ID {class_id} is out of bounds for classifier head with {num_classes} classes."
            )

    target_set = set(sub_task.class_ids)
    non_target_indices = [i for i in range(num_classes) if i not in target_set]

    if not non_target_indices:
        return

    with torch.no_grad():
        # Set weights of non-target classes to zero
        head.weight[non_target_indices] = 0.0

        # Set biases of non-target classes to a large negative bias
        if head.bias is not None:
            head.bias[non_target_indices] = non_target_bias
