"""Model teşhis grafikleri.

pyplot kullanılmaz; ``matplotlib.figure.Figure`` doğrudan oluşturulur. Bu sayede
grafikler arka plan iş parçacığında güvenle üretilip arayüze gömülebilir.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve
from sklearn.preprocessing import label_binarize

from .evaluation import NEGATED

FigureList = List[Tuple[str, Figure]]


def _fig(w=7.0, h=5.0) -> Figure:
    return Figure(figsize=(w, h), layout="constrained")


def final_estimator(pipeline):
    model = pipeline.named_steps.get("model", pipeline) if hasattr(pipeline, "named_steps") else pipeline
    return model[-1] if hasattr(model, "steps") else model


def feature_importance_figure(pipeline, feature_names: Sequence[str], top: int = 20) -> Optional[Tuple[str, Figure]]:
    model = final_estimator(pipeline)
    if hasattr(model, "feature_importances_"):
        values, title, signed = np.asarray(model.feature_importances_), "Özellik önemi", False
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_)
        if coef.ndim > 1 and coef.shape[0] > 1:
            values, title, signed = np.abs(coef).mean(axis=0), "Katsayı büyüklüğü (sınıf ortalaması)", False
        else:
            values, title, signed = coef.ravel(), "Katsayılar (ölçeklenmiş veride)", True
    else:
        return None
    if len(values) != len(feature_names):
        return None  # ör. polinom özelliklerinde isimler eşleşmez
    series = pd.Series(values, index=feature_names)
    series = series.reindex(series.abs().sort_values(ascending=False).index[:top])[::-1]
    fig = _fig(7, max(3.0, 0.3 * len(series) + 1))
    ax = fig.add_subplot(111)
    colors = ["#2a9d8f" if v >= 0 else "#e76f51" for v in series.values] if signed else "#457b9d"
    ax.barh(series.index.astype(str), series.values, color=colors)
    ax.set_title(title)
    ax.axvline(0, color="black", lw=0.6)
    return "Özellik önemi", fig


def loss_curve_figure(pipeline) -> Optional[Tuple[str, Figure]]:
    model = final_estimator(pipeline)
    if not hasattr(model, "loss_curve_"):
        return None
    fig = _fig(7, 4.5)
    ax = fig.add_subplot(111)
    ax.plot(model.loss_curve_, label="Eğitim kaybı")
    if getattr(model, "validation_scores_", None) is not None:
        ax2 = ax.twinx()
        ax2.plot(model.validation_scores_, color="darkorange", label="Doğrulama skoru")
        ax2.set_ylabel("Doğrulama skoru")
        ax2.legend(loc="center right")
    ax.set(xlabel="Epoch", ylabel="Kayıp", title=f"MLP öğrenme eğrisi ({model.n_iter_} epoch)")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.4)
    return "Öğrenme eğrisi", fig


def regression_figures(y_true, y_pred, pipeline, feature_names) -> FigureList:
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    residuals = y_true - y_pred
    figures: FigureList = []

    fig = _fig()
    ax = fig.add_subplot(111)
    ax.scatter(y_true, y_pred, alpha=0.6, s=18, edgecolors="k", linewidths=0.3)
    lo, hi = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], "r--", lw=1.5, label="Mükemmel tahmin")
    ax.set(xlabel="Gerçek", ylabel="Tahmin", title="Gerçek ve tahmin")
    ax.legend()
    figures.append(("Gerçek vs tahmin", fig))

    fig = _fig(11, 4.5)
    ax1, ax2 = fig.subplots(1, 2)
    ax1.scatter(y_pred, residuals, alpha=0.6, s=18, color="seagreen", edgecolors="k", linewidths=0.3)
    ax1.axhline(0, color="r", ls="--")
    ax1.set(xlabel="Tahmin", ylabel="Artık (gerçek - tahmin)", title="Artıklar")
    sns.histplot(residuals, kde=True, ax=ax2, color="darkorange")
    ax2.set(xlabel="Artık", title="Artık dağılımı")
    figures.append(("Artıklar", fig))

    for extra in (feature_importance_figure(pipeline, feature_names), loss_curve_figure(pipeline)):
        if extra:
            figures.append(extra)
    return figures


def classification_figures(y_true, y_pred, proba, class_names, pipeline, feature_names) -> FigureList:
    figures: FigureList = []
    labels = np.arange(len(class_names))
    names = [str(c) for c in class_names]

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig = _fig(11, 4.8)
    ax1, ax2 = fig.subplots(1, 2)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=names, yticklabels=names, ax=ax1, cbar=False)
    ax1.set(xlabel="Tahmin", ylabel="Gerçek", title="Karışıklık matrisi")
    with np.errstate(invalid="ignore", divide="ignore"):
        norm = np.nan_to_num(cm / cm.sum(axis=1, keepdims=True))
    sns.heatmap(norm, annot=True, fmt=".2f", cmap="Blues", xticklabels=names, yticklabels=names, ax=ax2,
                vmin=0, vmax=1, cbar=False)
    ax2.set(xlabel="Tahmin", ylabel="Gerçek", title="Satıra göre oran (recall)")
    figures.append(("Karışıklık matrisi", fig))

    if proba is not None and len(np.unique(y_true)) > 1:
        roc_fig, pr_fig = _fig(), _fig()
        roc_ax, pr_ax = roc_fig.add_subplot(111), pr_fig.add_subplot(111)
        if len(class_names) == 2:
            curves = [(names[1], (np.asarray(y_true) == 1).astype(int), proba[:, 1])]
        else:
            y_bin = label_binarize(y_true, classes=labels)
            curves = [(names[i], y_bin[:, i], proba[:, i]) for i in labels if y_bin[:, i].any()]
        for name, truth, score in curves:
            fpr, tpr, _ = roc_curve(truth, score)
            roc_ax.plot(fpr, tpr, label=f"{name} (AUC = {auc(fpr, tpr):.3f})")
            precision, recall, _ = precision_recall_curve(truth, score)
            pr_ax.plot(recall, precision, label=f"{name} (AUC = {auc(recall, precision):.3f})")
        roc_ax.plot([0, 1], [0, 1], "k--", lw=1)
        roc_ax.set(xlabel="Yanlış pozitif oranı", ylabel="Doğru pozitif oranı", title="ROC eğrisi")
        pr_ax.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall eğrisi")
        for ax in (roc_ax, pr_ax):
            ax.legend(fontsize=8)
            ax.grid(alpha=0.4)
        figures += [("ROC", roc_fig), ("Precision-Recall", pr_fig)]

    fig = _fig(7, 4)
    ax = fig.add_subplot(111)
    true_counts = np.bincount(np.asarray(y_true, dtype=int), minlength=len(names))
    pred_counts = np.bincount(np.asarray(y_pred, dtype=int), minlength=len(names))
    x = np.arange(len(names))
    ax.bar(x - 0.2, true_counts, 0.4, label="Gerçek")
    ax.bar(x + 0.2, pred_counts, 0.4, label="Tahmin")
    ax.set_xticks(x, names, rotation=30 if len(names) > 5 else 0)
    ax.set(title="Sınıf dağılımı (değerlendirme seti)", ylabel="Adet")
    ax.legend()
    figures.append(("Sınıf dağılımı", fig))

    for extra in (feature_importance_figure(pipeline, feature_names), loss_curve_figure(pipeline)):
        if extra:
            figures.append(extra)
    return figures


def cv_scores_figure(fold_scores: pd.DataFrame) -> Tuple[str, Figure]:
    fig = _fig(8, 4.5)
    ax = fig.add_subplot(111)
    fold_scores.plot(kind="bar", ax=ax, rot=0)
    ax.set(xlabel="Fold", ylabel="Skor", title="Fold bazında skorlar")
    ax.legend(fontsize=8, ncol=3)
    ax.grid(axis="y", alpha=0.4)
    return "Fold skorları", fig


def tuning_figure(results: pd.DataFrame, metrics: Sequence[str], best_index: int) -> Tuple[str, Figure]:
    n = len(metrics)
    cols = 2
    rows = int(np.ceil(n / cols))
    fig = _fig(11, 3.4 * rows)
    axes = np.atleast_1d(fig.subplots(rows, cols)).ravel()
    for ax, metric in zip(axes, metrics):
        values = results[f"mean_test_{metric}"]
        values = -values if metric in NEGATED else values
        ax.plot(range(len(values)), values, marker="o", ms=3)
        ax.scatter([best_index], [values.iloc[best_index]], color="crimson", s=80, zorder=5, label="seçilen")
        ax.set(title=metric, xlabel="Kombinasyon")
        ax.grid(alpha=0.4)
        ax.legend(fontsize=8)
    for ax in axes[n:]:
        ax.axis("off")
    return "Arama sonuçları", fig
