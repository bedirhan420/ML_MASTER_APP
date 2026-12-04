"""Model girdisinin hazırlanması ve eğitilmiş modelin paketlenmesi."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from pandas.api import types as ptypes
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from ..core.exceptions import ValidationError

SCALERS = {
    "standard": ("StandardScaler (z-skor)", StandardScaler),
    "minmax": ("MinMaxScaler (0-1)", MinMaxScaler),
    "robust": ("RobustScaler (aykırı değere dayanıklı)", RobustScaler),
    "none": ("Ölçekleme yok", None),
}
MAX_CATEGORIES = 100


def build_pipeline(estimator, scaler: str = "standard") -> Pipeline:
    """Eksik değer doldurma + ölçekleme + model. Kaydedilen model ham veriyle çalışabilir."""
    steps = [("imputer", SimpleImputer(strategy="median"))]
    scaler_cls = SCALERS[scaler][1]
    if scaler_cls is not None:
        steps.append(("scaler", scaler_cls()))
    steps.append(("model", estimator))
    return Pipeline(steps)


@dataclass
class FeatureEncoder:
    """Seçilen sütunları modele uygun sayısal matrise çevirir.

    Kategorik sütunlar one-hot kodlanır; eğitimde görülen sütun düzeni saklanır,
    böylece tahmin anında aynı matris yeniden üretilebilir.
    """
    columns: List[str] = field(default_factory=list)
    feature_names: List[str] = field(default_factory=list)
    categorical: List[str] = field(default_factory=list)

    def fit_transform(self, df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        if not columns:
            raise ValidationError("En az bir girdi (X) sütunu seçin.")
        self.columns = list(columns)
        data = df[self.columns]
        for col in self.columns:
            if ptypes.is_datetime64_any_dtype(data[col]):
                raise ValidationError(f"'{col}' tarih sütunu. Önce Özellik Mühendisliği > Tarih parçala ile sayıya çevirin.")
        self.categorical = [c for c in self.columns
                            if not ptypes.is_numeric_dtype(data[c]) or ptypes.is_bool_dtype(data[c])]
        too_many = [c for c in self.categorical if data[c].nunique() > MAX_CATEGORIES]
        if too_many:
            raise ValidationError(
                f"Çok fazla kategori: {', '.join(too_many)} (> {MAX_CATEGORIES}). "
                "Frekans ya da target encoding kullanın veya sütunu çıkarın.")
        matrix = self._encode(data)
        self.feature_names = list(matrix.columns)
        return matrix

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in self.columns if c not in df.columns]
        if missing:
            raise ValidationError(f"Veride eksik sütunlar var: {', '.join(missing)}")
        return self._encode(df[self.columns]).reindex(columns=self.feature_names, fill_value=0)

    def _encode(self, data: pd.DataFrame) -> pd.DataFrame:
        encoded = pd.get_dummies(data, columns=self.categorical, dtype=float) if self.categorical else data
        return encoded.astype(float)


@dataclass
class ModelBundle:
    """Kaydedilen nesne: pipeline + girdi kodlayıcı + hedef bilgisi."""
    model_name: str
    task: str
    pipeline: Any
    encoder: FeatureEncoder
    target: Optional[str] = None
    classes: Optional[np.ndarray] = None
    metrics: Dict[str, float] = field(default_factory=dict)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = self.encoder.transform(df).to_numpy()
        pred = self.pipeline.predict(X)
        if self.classes is not None:
            pred = self.classes[np.asarray(pred, dtype=int)]
        return pred
