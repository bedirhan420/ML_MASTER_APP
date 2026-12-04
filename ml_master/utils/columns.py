"""Sütun tipi tespiti için ortak yardımcılar."""
from __future__ import annotations

from typing import List

import pandas as pd
from pandas.api import types as ptypes

from .params import ColumnFilter

CATEGORICAL_MAX_UNIQUE = 10


def numeric_columns(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if ptypes.is_numeric_dtype(df[c]) and not ptypes.is_bool_dtype(df[c])]


def categorical_columns(df: pd.DataFrame) -> List[str]:
    return [
        c for c in df.columns
        if isinstance(df[c].dtype, pd.CategoricalDtype)
        or ptypes.is_object_dtype(df[c])
        or ptypes.is_string_dtype(df[c])
        or ptypes.is_bool_dtype(df[c])
    ]


def datetime_like_columns(df: pd.DataFrame) -> List[str]:
    return [
        c for c in df.columns
        if ptypes.is_datetime64_any_dtype(df[c]) or ptypes.is_object_dtype(df[c]) or ptypes.is_string_dtype(df[c])
    ]


def filter_columns(df: pd.DataFrame, column_filter: ColumnFilter) -> List[str]:
    if column_filter == ColumnFilter.NUMERIC:
        return numeric_columns(df)
    if column_filter == ColumnFilter.CATEGORICAL:
        return categorical_columns(df)
    if column_filter == ColumnFilter.DATETIME_LIKE:
        return datetime_like_columns(df)
    return [str(c) for c in df.columns]


def is_categorical(series: pd.Series, max_unique: int = CATEGORICAL_MAX_UNIQUE) -> bool:
    """Metin/kategori sütunları ya da az sayıda farklı değeri olan tam sayılar kategoriktir."""
    if ptypes.is_bool_dtype(series) or isinstance(series.dtype, pd.CategoricalDtype):
        return True
    if ptypes.is_object_dtype(series) or ptypes.is_string_dtype(series):
        return True
    if ptypes.is_integer_dtype(series) and series.nunique(dropna=True) <= max_unique:
        return True
    return False


def statistical_type(series: pd.Series) -> str:
    dtype = series.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        return "Sıralı kategorik" if dtype.ordered else "Nominal kategorik"
    if ptypes.is_bool_dtype(dtype):
        return "İkili (boolean)"
    if ptypes.is_datetime64_any_dtype(dtype) or ptypes.is_timedelta64_dtype(dtype):
        return "Tarih / zaman"
    if ptypes.is_numeric_dtype(dtype):
        unique_count = series.nunique()
        if len(series) and unique_count <= 25 and unique_count / len(series) < 0.1:
            return "Kesikli (az sayıda değer)"
        return "Sürekli sayısal" if ptypes.is_float_dtype(dtype) else "Ayrık sayısal"
    if ptypes.is_object_dtype(dtype) or ptypes.is_string_dtype(dtype):
        return "Nominal kategorik / metin"
    return "Bilinmiyor"
