from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _validate_arrays(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> None:
    if y_true.ndim != 2:
        raise ValueError(
            f"y_true must be 2-D, got shape {y_true.shape}"
        )

    if y_prob.ndim != 2:
        raise ValueError(
            f"y_prob must be 2-D, got shape {y_prob.shape}"
        )

    if y_true.shape != y_prob.shape:
        raise ValueError(
            "y_true and y_prob must have identical shapes. "
            f"Got {y_true.shape} and {y_prob.shape}."
        )

    if not np.isfinite(y_prob).all():
        raise ValueError(
            "y_prob contains NaN or infinite values."
        )


def _resolve_class_indices(
    num_classes: int,
    class_indices: Optional[Iterable[int]],
) -> List[int]:
    if class_indices is None:
        return list(range(num_classes))

    indices = [
        int(i)
        for i in class_indices
    ]

    if len(indices) == 0:
        raise ValueError(
            "class_indices cannot be empty."
        )

    if len(indices) != len(set(indices)):
        raise ValueError(
            "class_indices contains duplicates."
        )

    for idx in indices:
        if idx < 0 or idx >= num_classes:
            raise IndexError(
                f"Class index {idx} is outside "
                f"0..{num_classes - 1}."
            )

    return indices


def multilabel_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    class_indices: Optional[Iterable[int]] = None,
) -> Dict[str, float]:
    """
    Compute support-aware multilabel metrics.

    AUROC:
        A class is included only if both positive and
        negative samples are present.

    AUPRC:
        A class is included only if at least one positive
        sample is present.

    F1 / precision / recall:
        Classes with zero positive support are excluded
        from the macro average.

    This prevents absent diagnoses in a held-out domain
    from being silently treated as zero-performance classes.
    """

    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    _validate_arrays(
        y_true,
        y_prob,
    )

    indices = _resolve_class_indices(
        y_true.shape[1],
        class_indices,
    )

    y_pred = (
        y_prob >= float(threshold)
    ).astype(np.int64)

    auroc_values = []
    auprc_values = []

    f1_values = []
    precision_values = []
    recall_values = []

    brier_values = []

    n_positive_supported = 0

    for c in indices:
        yt = y_true[:, c]
        yp = y_prob[:, c]
        yhat = y_pred[:, c]

        positives = int(
            np.sum(yt == 1)
        )

        negatives = int(
            np.sum(yt == 0)
        )

        # --------------------------------------------------
        # AUROC requires both classes.
        # --------------------------------------------------
        if positives > 0 and negatives > 0:
            auroc_values.append(
                roc_auc_score(
                    yt,
                    yp,
                )
            )

        # --------------------------------------------------
        # AUPRC requires positive examples.
        # --------------------------------------------------
        if positives > 0:
            n_positive_supported += 1

            auprc_values.append(
                average_precision_score(
                    yt,
                    yp,
                )
            )

            f1_values.append(
                f1_score(
                    yt,
                    yhat,
                    zero_division=0,
                )
            )

            precision_values.append(
                precision_score(
                    yt,
                    yhat,
                    zero_division=0,
                )
            )

            recall_values.append(
                recall_score(
                    yt,
                    yhat,
                    zero_division=0,
                )
            )

        # --------------------------------------------------
        # Brier score remains defined even when a class
        # is absent in this particular split.
        # --------------------------------------------------
        brier_values.append(
            brier_score_loss(
                yt,
                yp,
            )
        )

    def safe_mean(
        values,
    ) -> float:
        return (
            float(
                np.mean(values)
            )
            if values
            else float("nan")
        )

    return {
        "macro_auroc": safe_mean(
            auroc_values
        ),
        "macro_auprc": safe_mean(
            auprc_values
        ),
        "macro_f1": safe_mean(
            f1_values
        ),
        "macro_precision": safe_mean(
            precision_values
        ),
        "macro_recall": safe_mean(
            recall_values
        ),
        "brier": safe_mean(
            brier_values
        ),
        "requested_classes": int(
            len(indices)
        ),
        "auroc_evaluable_classes": int(
            len(auroc_values)
        ),
        "auprc_evaluable_classes": int(
            len(auprc_values)
        ),
        "positive_supported_classes": int(
            n_positive_supported
        ),
    }


def per_class_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    class_codes: Optional[List[str]] = None,
) -> List[Dict]:
    """
    Return one metrics dictionary per output class.
    """

    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    _validate_arrays(
        y_true,
        y_prob,
    )

    num_classes = y_true.shape[1]

    if class_codes is None:
        class_codes = [
            str(i)
            for i in range(
                num_classes
            )
        ]

    if len(class_codes) != num_classes:
        raise ValueError(
            "class_codes length does not match "
            "number of model outputs."
        )

    y_pred = (
        y_prob >= float(threshold)
    ).astype(np.int64)

    output = []

    for c in range(
        num_classes
    ):
        yt = y_true[:, c]
        yp = y_prob[:, c]
        yhat = y_pred[:, c]

        positives = int(
            np.sum(yt == 1)
        )

        negatives = int(
            np.sum(yt == 0)
        )

        auroc = float("nan")

        if (
            positives > 0
            and negatives > 0
        ):
            auroc = float(
                roc_auc_score(
                    yt,
                    yp,
                )
            )

        auprc = float("nan")
        f1 = float("nan")
        precision = float("nan")
        recall = float("nan")

        if positives > 0:
            auprc = float(
                average_precision_score(
                    yt,
                    yp,
                )
            )

            f1 = float(
                f1_score(
                    yt,
                    yhat,
                    zero_division=0,
                )
            )

            precision = float(
                precision_score(
                    yt,
                    yhat,
                    zero_division=0,
                )
            )

            recall = float(
                recall_score(
                    yt,
                    yhat,
                    zero_division=0,
                )
            )

        output.append(
            {
                "class_index": c,
                "snomed_code": str(
                    class_codes[c]
                ),
                "positive_records": positives,
                "negative_records": negatives,
                "prevalence": float(
                    positives
                    / len(yt)
                ),
                "auroc": auroc,
                "auprc": auprc,
                "f1": f1,
                "precision": precision,
                "recall": recall,
                "brier": float(
                    brier_score_loss(
                        yt,
                        yp,
                    )
                ),
            }
        )

    return output