"""Veri temizleme işlemleri.

Tüm fonksiyonlar saftır: girdi DataFrame'i değiştirmez, yeni bir DataFrame döner.
Bu sayede DataStore geri alma geçmişini güvenle tutabilir.
"""
from __future__ import annotations

from typing import Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
from pandas.api import types as ptypes

from ..core.exceptions import OperationError, ValidationError
from ..utils.columns import numeric_columns

NUMERIC_FILL = {
    "mean": ("Ortalama", lambda s: s.fillna(s.mean())),
    "median": ("Medyan", lambda s: s.fillna(s.median())),
    "zero": ("Sıfır", lambda s: s.fillna(0)),
    "ffill": ("Önceki değer", lambda s: s.ffill()),
    "interpolate": ("Doğrusal ara değer", lambda s: s.interpolate(limit_direction="both")),
    "skip": ("Dokunma", lambda s: s),
}


def _mode_fill(s: pd.Series) -> pd.Series:
    mode = s.mode(dropna=True)
    return s if mode.empty else s.fillna(mode.iloc[0])


CATEGORICAL_FILL = {
    "mode": ("En sık değer", _mode_fill),
    "constant": ("'Bilinmiyor'", lambda s: s.fillna("Bilinmiyor")),
    "ffill": ("Önceki değer", lambda s: s.ffill()),
    "skip": ("Dokunma", lambda s: s),
}


def fill_missing(
    df: pd.DataFrame,
    numeric_strategy: str = "mean",
    categorical_strategy: str = "mode",
    columns: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    out = df.copy()
    targets = list(columns) if columns else list(out.columns)
    numeric = set(numeric_columns(out))
    for col in targets:
        if not out[col].isna().any():
            continue
        if col in numeric:
            out[col] = NUMERIC_FILL[numeric_strategy][1](out[col])
        elif ptypes.is_datetime64_any_dtype(out[col]):
            out[col] = out[col].ffill().bfill()
        else:
            out[col] = CATEGORICAL_FILL[categorical_strategy][1](out[col])
    return out


def drop_missing_rows(df: pd.DataFrame, columns: Optional[Sequence[str]] = None) -> pd.DataFrame:
    return df.dropna(subset=list(columns) if columns else None).reset_index(drop=True)


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop_duplicates().reset_index(drop=True)


def iqr_outlier_mask(series: pd.Series, k: float = 1.5) -> pd.Series:
    """IQR yöntemine göre aykırı değerler için True döner. NaN'ler aykırı sayılmaz."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return (series < q1 - k * iqr) | (series > q3 + k * iqr)


def zscore_outlier_mask(series: pd.Series, threshold: float = 3.0) -> pd.Series:
    std = series.std()
    if not std or np.isnan(std):
        return pd.Series(False, index=series.index)
    return ((series - series.mean()) / std).abs() > threshold


OUTLIER_METHODS = {"iqr": iqr_outlier_mask, "zscore": zscore_outlier_mask}


def outlier_rows(df: pd.DataFrame, columns: Iterable[str], method: str = "iqr", factor: float = 1.5) -> pd.Series:
    cols = [c for c in columns if c in numeric_columns(df)]
    if not cols:
        raise ValidationError("Aykırı değer analizi için sayısal sütun seçin.")
    mask_fn = OUTLIER_METHODS[method]
    mask = pd.Series(False, index=df.index)
    for col in cols:
        mask |= mask_fn(df[col], factor).fillna(False)
    return mask


def remove_outliers(df: pd.DataFrame, columns: Iterable[str], method: str = "iqr", factor: float = 1.5) -> pd.DataFrame:
    mask = outlier_rows(df, columns, method, factor)
    return df.loc[~mask].reset_index(drop=True)


def cap_outliers(df: pd.DataFrame, columns: Iterable[str], factor: float = 1.5) -> pd.DataFrame:
    """Satır silmek yerine değerleri IQR sınırlarına kırpar (winsorize)."""
    out = df.copy()
    for col in columns:
        if col not in numeric_columns(out):
            continue
        q1, q3 = out[col].quantile(0.25), out[col].quantile(0.75)
        iqr = q3 - q1
        out[col] = out[col].clip(q1 - factor * iqr, q3 + factor * iqr)
    return out


def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    new_names = (
        pd.Index(out.columns.astype(str))
        .str.strip().str.lower()
        .str.replace(r"[^\w]+", "_", regex=True)
        .str.strip("_")
    )
    out.columns = _deduplicate(list(new_names))
    return out


def _deduplicate(names: List[str]) -> List[str]:
    seen: dict = {}
    result = []
    for name in names:
        name = name or "col"
        if name in seen:
            seen[name] += 1
            result.append(f"{name}_{seen[name]}")
        else:
            seen[name] = 0
            result.append(name)
    return result


def drop_columns(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    return df.drop(columns=list(columns))


def rename_column(df: pd.DataFrame, old: str, new: str) -> pd.DataFrame:
    new = new.strip()
    if not new:
        raise ValidationError("Yeni sütun adı boş olamaz.")
    if new in df.columns and new != old:
        raise ValidationError(f"'{new}' adında bir sütun zaten var.")
    return df.rename(columns={old: new})


def split_column(df: pd.DataFrame, column: str, separator: str, mode: str = "first") -> pd.DataFrame:
    """mode='first': sütunu ilk parçayla değiştirir (eski davranış).
    mode='expand': her parça için yeni sütun oluşturur.
    """
    if not separator:
        raise ValidationError("Ayırıcı karakter boş olamaz.")
    out = df.copy()
    text = out[column].astype("string")
    if mode == "expand":
        parts = text.str.split(separator, regex=False, expand=True)
        for i in parts.columns:
            out[f"{column}_{i + 1}"] = parts[i].str.strip()
    else:
        out[column] = text.str.split(separator, regex=False).str[0].str.strip()
    return out


def replace_values(df: pd.DataFrame, column: str, old: str, new: str, whole_value: bool = True) -> pd.DataFrame:
    out = df.copy()
    series = out[column]
    if whole_value:
        # Sayısal sütunlarda tipi koruyarak tam değer eşleşmesi
        from ..utils.params import parse_scalar
        old_v, new_v = parse_scalar(old), parse_scalar(new) if new != "" else np.nan
        if ptypes.is_numeric_dtype(series) and isinstance(old_v, (int, float)):
            out[column] = series.replace(old_v, new_v)
        else:
            out[column] = series.replace(old, np.nan if new == "" else new)
    else:
        out[column] = series.astype("string").str.replace(old, new, regex=False)
    return out


DTYPE_CONVERTERS = {
    "int": ("Tam sayı", lambda s: pd.to_numeric(s, errors="coerce").round().astype("Int64")),
    "float": ("Ondalıklı sayı", lambda s: pd.to_numeric(s, errors="coerce")),
    "str": ("Metin", lambda s: s.astype("string")),
    "category": ("Kategori", lambda s: s.astype("category")),
    "bool": ("Mantıksal", lambda s: _to_bool(s)),
    "datetime": ("Tarih", lambda s: pd.to_datetime(s, errors="coerce")),
}

_TRUE = {"1", "true", "yes", "evet", "e", "y", "t", "doğru"}
_FALSE = {"0", "false", "no", "hayır", "h", "n", "f", "yanlış"}


def _to_bool(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip().str.lower()
    result = pd.Series(pd.NA, index=series.index, dtype="boolean")
    result[text.isin(_TRUE)] = True
    result[text.isin(_FALSE)] = False
    return result


def convert_dtype(df: pd.DataFrame, column: str, target: str) -> tuple[pd.DataFrame, int]:
    """Dönüştürür ve dönüştürülemeyip boş kalan değer sayısını döner."""
    if target not in DTYPE_CONVERTERS:
        raise ValidationError(f"Bilinmeyen tip: {target}")
    out = df.copy()
    before_na = int(out[column].isna().sum())
    try:
        out[column] = DTYPE_CONVERTERS[target][1](out[column])
    except (TypeError, ValueError) as exc:
        raise OperationError(f"Dönüştürme başarısız: {exc}") from exc
    lost = int(out[column].isna().sum()) - before_na
    return out, max(lost, 0)


def drop_rows(df: pd.DataFrame, index_labels: Sequence) -> pd.DataFrame:
    return df.drop(index=list(index_labels)).reset_index(drop=True)
