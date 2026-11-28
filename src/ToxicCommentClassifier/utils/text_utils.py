import re
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score as compute_f1

LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]


def clean_text(text) -> str:
    """Normalize raw comment text consistently across training and inference."""
    text = "" if pd.isna(text) else str(text).lower()
    text = re.sub(r"\n", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text)
    return re.sub(r"\s+", " ", text).strip() or "unknown"


def find_optimal_thresholds(y_true, y_prob, labels=LABELS) -> dict[str, float]:
    """Find per-label probability thresholds in [0.10, 0.89] that maximize F1 score."""
    y_true_arr = np.asarray(y_true)
    y_prob_arr = np.asarray(y_prob)
    thresholds = {}
    for i, label in enumerate(labels):
        best_f1 = 0.0
        best_thresh = 0.5
        for thresh in np.arange(0.10, 0.90, 0.01):
            preds = (y_prob_arr[:, i] >= thresh).astype(int)
            f1 = compute_f1(y_true_arr[:, i], preds, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_thresh = float(round(thresh, 2))
        thresholds[label] = best_thresh
    return thresholds
