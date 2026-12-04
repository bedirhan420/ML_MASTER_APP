"""Denetimli öğrenme eğitim servisi.

UI'dan bağımsızdır: ``TrainConfig`` alır, ``TrainResult`` döner. Bu sayede
arka plan iş parçacığında çalıştırılabilir ve test edilebilir.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import (GridSearchCV, KFold, ParameterGrid, RandomizedSearchCV,
                                     StratifiedKFold, train_test_split)
from sklearn.preprocessing import LabelEncoder

from ..core.exceptions import ValidationError
from ..utils.runtime import parallel_context
from . import diagnostics
from .evaluation import (CLASSIFICATION_SCORING, NEGATED, REGRESSION_SCORING, classification_metrics,
                         format_metrics, regression_metrics)
from .preparation import FeatureEncoder, ModelBundle, build_pipeline
from .specs import ModelSpec, Task

SEED = 114


@dataclass
class TrainConfig:
    x_columns: List[str]
    y_column: str
    scaler: str = "standard"
    validation: str = "holdout"   # "holdout" | "cv"
    test_size: float = 0.2
    cv_folds: int = 5
    mode: str = "manual"          # "manual" | "tuning"
    params: Dict[str, Any] = field(default_factory=dict)
    grid: Dict[str, Any] = field(default_factory=dict)
    search: str = "grid"          # "grid" | "random"
    n_iter: int = 20


@dataclass
class TrainResult:
    summary: str
    metrics: Dict[str, float]
    figures: List[tuple]
    bundle: ModelBundle
    table: Optional[pd.DataFrame] = None
    warnings: List[str] = field(default_factory=list)


class Trainer:
    def __init__(self, spec: ModelSpec):
        if spec.task == Task.CLUSTERING:
            raise ValueError("Kümeleme modelleri ClusterService ile eğitilir.")
        self.spec = spec
        self.is_classification = spec.task == Task.CLASSIFICATION

    # ------------------------------------------------------------------ API
    def train(self, df: pd.DataFrame, config: TrainConfig) -> TrainResult:
        X, y, encoder, label_encoder = self._prepare(df, config)
        notes: List[str] = []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            if config.mode == "tuning":
                result = self._tune(X, y, config)
            elif config.validation == "cv":
                result = self._cross_validate(X, y, config)
            else:
                result = self._holdout(X, y, config)
        if any(issubclass(w.category, ConvergenceWarning) for w in caught):
            notes.append("Model yakınsamadı. Maks. iterasyonu artırın ya da ölçeklemeyi açın.")

        pipeline, metrics, figures, header, table, eval_data = result
        classes = label_encoder.classes_ if label_encoder is not None else None
        figures += self._diagnostic_figures(*eval_data, classes, pipeline, encoder.feature_names)

        bundle = ModelBundle(self.spec.name, self.spec.task.value, pipeline, encoder,
                             config.y_column, classes, metrics)
        lines = [f"Model: {self.spec.name}", f"Satır: {len(X)}  |  Özellik: {X.shape[1]}  |  "
                 f"Ölçekleme: {config.scaler}", header, "", format_metrics(metrics)]
        if classes is not None and len(classes) <= 20:
            lines += ["", "Sınıflar: " + ", ".join(f"{i}={c}" for i, c in enumerate(classes))]
        if notes:
            lines += [""] + [f"Not: {n}" for n in notes]
        return TrainResult("\n".join(lines), metrics, figures, bundle, table, notes)

    # ------------------------------------------------------------ hazırlık
    def _prepare(self, df: pd.DataFrame, config: TrainConfig):
        if not config.y_column:
            raise ValidationError("Hedef (Y) sütununu seçin.")
        x_cols = [c for c in config.x_columns if c != config.y_column]
        if not x_cols:
            raise ValidationError("Hedef dışında en az bir X sütunu seçin.")
        data = df[x_cols + [config.y_column]]
        data = data[data[config.y_column].notna()]
        if len(data) < 10:
            raise ValidationError("Eğitim için en az 10 satır gerekli (hedefte eksik olanlar hariç).")

        encoder = FeatureEncoder()
        X = encoder.fit_transform(data, x_cols).to_numpy()
        y_raw = data[config.y_column]
        label_encoder = None
        if self.is_classification:
            if y_raw.nunique() > 50:
                raise ValidationError("Hedefte 50'den fazla sınıf var. Regresyon mu yapmak istiyorsunuz?")
            if y_raw.nunique() < 2:
                raise ValidationError("Hedefte en az 2 sınıf olmalı.")
            label_encoder = LabelEncoder()
            numeric_target = pd.api.types.is_numeric_dtype(y_raw)
            y = label_encoder.fit_transform(y_raw if numeric_target else y_raw.astype(str))
        else:
            if not pd.api.types.is_numeric_dtype(y_raw):
                raise ValidationError("Regresyon için hedef sütun sayısal olmalı.")
            y = y_raw.to_numpy(dtype=float)
        return X, y, encoder, label_encoder

    def _cv(self, folds: int, y=None):
        if self.is_classification:
            min_class = np.bincount(y).min() if y is not None else folds
            folds = max(2, min(folds, min_class))
            return StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
        return KFold(n_splits=folds, shuffle=True, random_state=SEED)

    def _split(self, X, y, test_size):
        stratify = y if self.is_classification and np.bincount(y).min() >= 2 else None
        return train_test_split(X, y, test_size=test_size, random_state=SEED, stratify=stratify)

    def _full_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Formda olmayan parametreler için tanımlı varsayılanları kullan."""
        merged = {p.name: p.default for p in self.spec.params}
        merged.update({k: v for k, v in params.items() if v is not None or k not in merged})
        return merged

    def _build(self, params: Dict[str, Any], scaler: str):
        return build_pipeline(self.spec.build(self._full_params(params)), scaler)

    def _run_pre_fit(self, X, y, config: TrainConfig):
        params = self._full_params(config.params)
        if self.spec.pre_fit is None:
            return params, []
        scoring = "accuracy" if self.is_classification else "r2"
        return self.spec.pre_fit(X, y, params, lambda est: build_pipeline(est, config.scaler),
                                 self._cv(config.cv_folds, y), scoring)

    def _predict(self, pipeline, X):
        pred = pipeline.predict(X)
        proba = None
        if self.is_classification and hasattr(pipeline, "predict_proba"):
            try:
                proba = pipeline.predict_proba(X)
            except (AttributeError, NotImplementedError):
                proba = None
        return pred, proba

    def _metrics(self, y_true, pred, proba):
        if self.is_classification:
            return classification_metrics(y_true, np.asarray(pred, dtype=int), proba)
        return regression_metrics(y_true, pred)

    # ---------------------------------------------------------- stratejiler
    def _holdout(self, X, y, config: TrainConfig):
        if not 0.05 <= config.test_size <= 0.5:
            raise ValidationError("Test oranı %5 ile %50 arasında olmalı.")
        X_train, X_test, y_train, y_test = self._split(X, y, config.test_size)
        params, figures = self._run_pre_fit(X_train, y_train, config)
        pipeline = self._build(params, config.scaler)
        pipeline.fit(X_train, y_train)
        pred, proba = self._predict(pipeline, X_test)
        metrics = self._metrics(y_test, pred, proba)
        train_pred, _ = self._predict(pipeline, X_train)
        train_score = self._metrics(y_train, train_pred, None)
        key = "Accuracy" if self.is_classification else "R2"
        header = (f"Doğrulama: ayrılmış test seti (%{config.test_size * 100:.0f}, {len(y_test)} satır)\n"
                  f"Eğitim {key}: {train_score[key]:.4f}  |  Test {key}: {metrics[key]:.4f}"
                  + ("  ← aşırı uyum olabilir" if train_score[key] - metrics[key] > 0.15 else ""))
        return pipeline, metrics, figures, header, None, (y_test, pred, proba)

    def _cross_validate(self, X, y, config: TrainConfig):
        cv = self._cv(config.cv_folds, y)
        params, figures = self._run_pre_fit(X, y, config)
        template = self._build(params, config.scaler)
        oof_pred = np.zeros(len(y), dtype=float)
        oof_proba = None
        rows = []
        for train_idx, test_idx in cv.split(X, y):
            model = clone(template).fit(X[train_idx], y[train_idx])
            pred, proba = self._predict(model, X[test_idx])
            oof_pred[test_idx] = pred
            if proba is not None:
                if oof_proba is None:
                    oof_proba = np.zeros((len(y), proba.shape[1]))
                if proba.shape[1] == oof_proba.shape[1]:
                    oof_proba[test_idx] = proba
            rows.append(self._metrics(y[test_idx], pred, proba))
        fold_scores = pd.DataFrame(rows, index=[f"{i + 1}" for i in range(len(rows))])
        metrics = {f"{k} (ort.)": v for k, v in fold_scores.mean().items()}
        metrics.update({f"{k} (std)": v for k, v in fold_scores.std().items() if k in ("Accuracy", "R2")})
        pipeline = template.fit(X, y)
        if self.is_classification:
            oof_pred = oof_pred.astype(int)
        figures.append(diagnostics.cv_scores_figure(fold_scores.drop(columns=["MSE"], errors="ignore")))
        header = (f"Doğrulama: {cv.get_n_splits()}-fold çapraz doğrulama. Grafikler fold dışı (out-of-fold) "
                  "tahminlerden çizildi; kaydedilen model tüm veriyle eğitildi.")
        table = fold_scores.round(4)
        table.insert(0, "Fold", table.index)
        return pipeline, metrics, figures, header, table.reset_index(drop=True), (y, oof_pred, oof_proba)

    def _tune(self, X, y, config: TrainConfig):
        grid = {f"model__{k}": v for k, v in self.spec.build_grid(config.grid).items()}
        if not grid:
            raise ValidationError("Arama için en az bir parametreye değer girin.")
        base_params = {**config.params}
        pipeline = self._build(base_params, config.scaler)
        scoring = CLASSIFICATION_SCORING if self.is_classification else REGRESSION_SCORING
        refit = "Accuracy" if self.is_classification else "R2"
        test_size = config.test_size if config.validation == "holdout" else 0.25
        X_train, X_test, y_train, y_test = self._split(X, y, test_size)
        cv = self._cv(config.cv_folds, y_train)
        total = len(ParameterGrid(grid))
        if config.search == "random":
            search = RandomizedSearchCV(pipeline, grid, n_iter=min(config.n_iter, total), scoring=scoring,
                                        refit=refit, cv=cv, n_jobs=-1, random_state=SEED, error_score=np.nan)
        else:
            search = GridSearchCV(pipeline, grid, scoring=scoring, refit=refit, cv=cv, n_jobs=-1, error_score=np.nan)
        with parallel_context():
            search.fit(X_train, y_train)
        best = search.best_estimator_
        pred, proba = self._predict(best, X_test)
        metrics = self._metrics(y_test, pred, proba)

        results = pd.DataFrame(search.cv_results_)
        table = pd.DataFrame({"#": results.index,
                              "Parametreler": results["params"].map(
                                  lambda p: ", ".join(f"{k.replace('model__', '')}={v}" for k, v in p.items()))})
        for metric in scoring:
            col = results[f"mean_test_{metric}"]
            table[metric] = (-col if metric in NEGATED else col).round(4)
        table["Sıra"] = results[f"rank_test_{refit}"]
        table = table.sort_values("Sıra").reset_index(drop=True)
        best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        header = (f"Hiperparametre araması: {'Grid' if config.search == 'grid' else 'Randomized'}Search, "
                  f"{len(results)} / {total} kombinasyon, {cv.get_n_splits()}-fold CV\n"
                  f"En iyi CV {refit}: {search.best_score_:.4f}\n"
                  f"En iyi parametreler: {best_params}\n"
                  f"Aşağıdaki metrikler ayrılmış test setinden (%{test_size * 100:.0f}).")
        figures = [diagnostics.tuning_figure(results, list(scoring), search.best_index_)]
        return best, metrics, figures, header, table, (y_test, pred, proba)

    # ------------------------------------------------------------ grafikler
    def _diagnostic_figures(self, y_true, pred, proba, classes, pipeline, feature_names):
        try:
            if self.is_classification:
                return diagnostics.classification_figures(y_true, np.asarray(pred, dtype=int), proba,
                                                          classes, pipeline, feature_names)
            return diagnostics.regression_figures(y_true, pred, pipeline, feature_names)
        except Exception as exc:  # grafik hatası eğitimi geçersiz kılmasın
            return [("Grafik hatası", _error_figure(str(exc)))]


def _error_figure(message: str):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(6, 2))
    fig.text(0.5, 0.5, f"Grafik çizilemedi:\n{message}", ha="center", va="center", wrap=True)
    return fig
