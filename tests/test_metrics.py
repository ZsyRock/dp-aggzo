import numpy as np
import pytest

from dp_aggzo.metrics import classification_metrics_from_logits

EXPECTED_KEYS = {
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "macro_auroc",
}


def test_binary_metrics_use_scores_for_auroc() -> None:
    labels = np.array([0, 0, 1, 1])
    logits = np.array(
        [
            [4.0, 0.1],
            [4.0, 0.2],
            [4.0, 0.8],
            [4.0, 0.9],
        ]
    )

    metrics = classification_metrics_from_logits(logits, labels)

    assert set(metrics) == EXPECTED_KEYS
    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["macro_auroc"] == pytest.approx(1.0)


def test_multiclass_metrics_use_macro_ovr_auroc() -> None:
    labels = np.array([0, 1, 2, 0, 1, 2])
    logits = np.array(
        [
            [4.0, 1.0, 0.0],
            [0.0, 4.0, 1.0],
            [1.0, 0.0, 4.0],
            [3.0, 2.0, 0.0],
            [0.0, 3.0, 2.0],
            [2.0, 0.0, 3.0],
        ]
    )

    metrics = classification_metrics_from_logits(logits, labels)

    assert metrics == pytest.approx(
        {
            "accuracy": 1.0,
            "macro_precision": 1.0,
            "macro_recall": 1.0,
            "macro_f1": 1.0,
            "macro_auroc": 1.0,
        }
    )


@pytest.mark.parametrize(
    ("logits", "labels"),
    [
        (np.array([[2.0, 1.0], [1.0, 2.0]]), np.array([0, 0])),
        (
            np.array([[3.0, 1.0, 0.0], [0.0, 3.0, 1.0], [2.0, 0.0, 1.0]]),
            np.array([0, 1, 0]),
        ),
    ],
)
def test_missing_class_returns_nan_auroc(
    logits: np.ndarray, labels: np.ndarray
) -> None:
    metrics = classification_metrics_from_logits(logits, labels)

    assert np.isnan(metrics["macro_auroc"])
    assert np.isfinite(metrics["accuracy"])
    assert np.isfinite(metrics["macro_precision"])
    assert np.isfinite(metrics["macro_recall"])
    assert np.isfinite(metrics["macro_f1"])


@pytest.mark.parametrize(
    ("logits", "labels", "message"),
    [
        (np.array([1.0, 2.0]), np.array([0, 1]), "logits must have shape"),
        (np.ones((2, 2)), np.array([[0], [1]]), "labels must have shape"),
        (np.ones((3, 2)), np.array([0, 1]), "same number of examples"),
        (np.ones((2, 1)), np.array([0, 0]), "at least two classes"),
    ],
)
def test_shape_errors(logits: np.ndarray, labels: np.ndarray, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        classification_metrics_from_logits(logits, labels)
