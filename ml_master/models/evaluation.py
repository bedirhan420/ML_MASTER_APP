"""Metrik hesaplama ve skorlayıcılar."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, make_scorer,
                             mean_absolute_error, mean_absolute_percentage_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score)


def specificity(y_true, y_pred) -> float:
    """İkili sınıflandırmada TN/(TN+FP); çok sınıfta sınıf bazlı ortalama."""
    cm = confusion_matrix(y_true, y_pred)
    values = []
    for i in range(cm.shape[0]):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = cm.sum() - tp - fp - fn
        values.append(tn / (tn + fp) if (tn + fp) else 0.0)
    if cm.shape[0] == 2:
        return float(values[1])  # pozitif sınıf (1) için özgüllük = negatif sınıfın doğru tanınma oranı
    return float(np.mean(values))


REGRESSION_SCORING = {
    "R2": "r2", "MAE": "neg_mean_absolute_error",
    "MSE": "neg_mean_squared_error", "RMSE": "neg_root_mean_squared_error",
}
CLASSIFICATION_SCORING = {
    "Accuracy": "accuracy", "Precision": "precision_weighted", "Recall": "recall_weighted",
    "F1": "f1_weighted", "Specificity": make_scorer(specificity),
}
NEGATED = {"MAE", "MSE", "RMSE"}  # sklearn bunları negatif döndürür


def regression_metrics(y_true, y_pred) -> Dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    metrics = {
        "R2": r2_score(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
    }
    if not np.any(np.asarray(y_true) == 0):
        metrics["MAPE (%)"] = mean_absolute_percentage_error(y_true, y_pred) * 100
    return {k: float(v) for k, v in metrics.items()}


def classification_metrics(y_true, y_pred, proba: Optional[np.ndarray] = None) -> Dict[str, float]:
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "F1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "Specificity": specificity(y_true, y_pred),
    }
    if proba is not None:
        try:
            if proba.shape[1] == 2:
                metrics["ROC AUC"] = roc_auc_score(y_true, proba[:, 1])
            else:
                metrics["ROC AUC (OvR)"] = roc_auc_score(y_true, proba, multi_class="ovr",
                                                         labels=np.arange(proba.shape[1]))
        except ValueError:
            pass  # test setinde tek sınıf varsa AUC tanımsız
    return {k: float(v) for k, v in metrics.items()}


def format_metrics(metrics: Dict[str, float]) -> str:
    width = max((len(k) for k in metrics), default=0)
    return "\n".join(f"{k:<{width}}  {v:.4f}" for k, v in metrics.items())
