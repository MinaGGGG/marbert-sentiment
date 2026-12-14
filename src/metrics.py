"""Evaluation metrics including the paper's F1-PN sentiment metric."""

from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from src.settings import LABELS, LABEL_TO_ID


def compute_metrics(y_true, y_pred) -> dict:
    """Compute accuracy, paper F1-PN, macro F1, per-class metrics, and confusion matrix."""
    label_ids = [LABEL_TO_ID[name] for name in LABELS]
    acc = float(accuracy_score(y_true, y_pred))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=label_ids,
        average=None,
        zero_division=0,
    )

    per_class = {}
    for idx, name in enumerate(LABELS):
        per_class[name] = {
            "precision": float(precision[idx]),
            "recall": float(recall[idx]),
            "f1": float(f1[idx]),
            "support": int(support[idx]),
        }

    # Paper Section 4.1 / Appendix A.2: F1-PN is the unweighted mean of Positive and Negative F1.
    f1_pn = float((per_class["Positive"]["f1"] + per_class["Negative"]["f1"]) / 2.0)
    macro_f1 = float(f1.mean())
    cm = confusion_matrix(y_true, y_pred, labels=label_ids).tolist()

    return {
        "accuracy": acc,
        "f1_pn": f1_pn,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": cm,
    }
