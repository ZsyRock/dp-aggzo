"""Shared classification metrics for DP-AggZO experiments."""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _validate_inputs(
    logits: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and normalize the inputs used by the public metric helper."""

    logits_array = np.asarray(logits)
    labels_array = np.asarray(labels)

    if logits_array.ndim != 2:
        raise ValueError(
            f"logits must have shape (num_examples, num_classes); got {logits_array.shape}"
        )
    if labels_array.ndim != 1:
        raise ValueError(
            f"labels must have shape (num_examples,); got {labels_array.shape}"
        )
    if logits_array.shape[0] != labels_array.shape[0]:
        raise ValueError(
            "logits and labels must contain the same number of examples; "
            f"got {logits_array.shape[0]} and {labels_array.shape[0]}"
        )
    if logits_array.shape[0] == 0:
        raise ValueError("logits and labels must not be empty")
    if logits_array.shape[1] < 2:
        raise ValueError("logits must contain scores for at least two classes")
    if not np.issubdtype(logits_array.dtype, np.number):
        raise ValueError("logits must be numeric")
    if not np.all(np.isfinite(logits_array)):
        raise ValueError("logits must contain only finite values")
    if not np.issubdtype(labels_array.dtype, np.integer):
        raise ValueError("labels must contain integer class indices")

    num_classes = logits_array.shape[1]
    if np.any(labels_array < 0) or np.any(labels_array >= num_classes):
        raise ValueError(f"labels must be class indices in [0, {num_classes - 1}]")

    return logits_array.astype(np.float64, copy=False), labels_array.astype(
        np.int64, copy=False
    )


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted_logits = logits - np.max(logits, axis=1, keepdims=True)
    exponentials = np.exp(shifted_logits)
    return exponentials / np.sum(exponentials, axis=1, keepdims=True)


def classification_metrics_from_logits(
    logits: np.ndarray, labels: np.ndarray
) -> Dict[str, float]:
    """Compute common classification metrics from model logits and labels.

    ``logits`` must have shape ``(num_examples, num_classes)`` and ``labels``
    must contain integer class indices with shape ``(num_examples,)``. Macro
    precision, recall, and F1 include every class represented by a logit
    column. Binary AUROC uses the positive-class probability; multiclass AUROC
    uses macro one-vs-rest probabilities. If the labels omit any required
    class, AUROC is undefined and is returned as ``NaN``.
    """

    logits_array, labels_array = _validate_inputs(logits, labels)
    num_classes = logits_array.shape[1]
    class_indices = np.arange(num_classes)
    predictions = np.argmax(logits_array, axis=1)
    probabilities = _softmax(logits_array)

    metrics = {
        "accuracy": float(accuracy_score(labels_array, predictions)),
        "macro_precision": float(
            precision_score(
                labels_array,
                predictions,
                labels=class_indices,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_recall": float(
            recall_score(
                labels_array,
                predictions,
                labels=class_indices,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_f1": float(
            f1_score(
                labels_array,
                predictions,
                labels=class_indices,
                average="macro",
                zero_division=0,
            )
        ),
    }

    if np.unique(labels_array).size != num_classes:
        macro_auroc = float("nan")
    else:
        try:
            if num_classes == 2:
                macro_auroc = float(roc_auc_score(labels_array, probabilities[:, 1]))
            else:
                macro_auroc = float(
                    roc_auc_score(
                        labels_array,
                        probabilities,
                        labels=class_indices,
                        average="macro",
                        multi_class="ovr",
                    )
                )
        except ValueError:
            macro_auroc = float("nan")

    metrics["macro_auroc"] = macro_auroc
    return metrics


__all__ = ["classification_metrics_from_logits"]
