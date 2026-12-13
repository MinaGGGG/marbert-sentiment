from collections.abc import Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from src.utils import CLASS_NAMES


def compute_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> dict:
    """Compute paper metrics (Accuracy, F1^PN) and guideline metrics."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=[0, 1, 2], zero_division=0
    )
    # Paper metric F1^PN (Appendix A.2): macro-F1 over Negative (0) and Positive (2) only.
    f1_pn = float((f1[0] + f1[2]) / 2.0)
    macro_f1 = float(np.mean(f1))
    weighted_f1 = float(f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0))
    per_class = {}
    for idx, name in enumerate(CLASS_NAMES):
        per_class[name] = {
            "precision": float(prec[idx]),
            "recall": float(rec[idx]),
            "f1": float(f1[idx]),
            "support": int(sup[idx]),
        }

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1, 2]).tolist()
    report_str = classification_report(
        y_true_arr, y_pred_arr, labels=[0, 1, 2], target_names=CLASS_NAMES, digits=4, zero_division=0
    )   

    return {
        "accuracy": acc,
        "f1_pn": f1_pn,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
        "confusion_matrix": cm,
        "classification_report": report_str,
    }
