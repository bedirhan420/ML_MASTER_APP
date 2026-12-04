"""Sıralama, filtreleme ve gruplama sorguları.

Sorgu sonucu veriyi değiştirmez; kullanıcı isterse sonucu yeni veri seti
olarak uygulayabilir.
"""
from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Optional

import pandas as pd
from pandas.api import types as ptypes

from ..core.exceptions import ValidationError
from ..utils.params import parse_scalar

COMPARATORS = {
    "=": operator.eq, "!=": operator.ne,
    "<": operator.lt, "<=": operator.le,
    ">": operator.gt, ">=": operator.ge,
}
TEXT_OPERATORS = ("içerir", "ile başlar", "boş", "boş değil")
OPERATORS = tuple(COMPARATORS) + TEXT_OPERATORS

AGGREGATIONS = {
    "count": "Adet", "mean": "Ortalama", "sum": "Toplam",
    "min": "Min", "max": "Maks", "median": "Medyan", "std": "Std",
}
GROUP_FILTER = "keep_groups"  # orijinal uygulamadaki "koşulu sağlayan grupları tut" davranışı


@dataclass
class Query:
    sort_by: Optional[str] = None
    ascending: bool = True
    filter_column: Optional[str] = None
    filter_operator: Optional[str] = None
    filter_value: str = ""
    group_by: Optional[str] = None
    aggregation: Optional[str] = None


def build_mask(df: pd.DataFrame, column: str, op: str, raw_value: str) -> pd.Series:
    series = df[column]
    if op == "boş":
        return series.isna()
    if op == "boş değil":
        return series.notna()
    if op == "içerir":
        return series.astype("string").str.contains(raw_value, case=False, regex=False).fillna(False)
    if op == "ile başlar":
        return series.astype("string").str.startswith(raw_value).fillna(False)
    if op not in COMPARATORS:
        raise ValidationError(f"Bilinmeyen koşul: {op}")
    if raw_value == "":
        raise ValidationError("Filtre değeri girin.")
    value = parse_scalar(raw_value)
    if ptypes.is_numeric_dtype(series):
        if not isinstance(value, (int, float)):
            raise ValidationError(f"'{column}' sayısal; filtre değeri sayı olmalı.")
    elif ptypes.is_datetime64_any_dtype(series):
        value = pd.to_datetime(raw_value)
    else:
        series = series.astype("string")
        value = raw_value
    return COMPARATORS[op](series, value).fillna(False).astype(bool)


def run_query(df: pd.DataFrame, query: Query) -> pd.DataFrame:
    result = df
    mask = None
    if query.filter_column and query.filter_operator:
        mask = build_mask(df, query.filter_column, query.filter_operator, query.filter_value)

    if query.group_by and query.aggregation == GROUP_FILTER:
        if mask is None:
            raise ValidationError("Grup filtresi için bir filtre koşulu tanımlayın.")
        keep = mask.groupby(df[query.group_by]).transform("any")
        result = df[keep]
    elif mask is not None:
        result = df[mask]

    if query.group_by and query.aggregation and query.aggregation != GROUP_FILTER:
        grouped = result.groupby(query.group_by, dropna=False)
        if query.aggregation == "count":
            result = grouped.size().rename("adet").reset_index()
        else:
            numeric = result.select_dtypes("number").columns.drop(query.group_by, errors="ignore")
            if len(numeric) == 0:
                raise ValidationError("Bu toplama için sayısal sütun yok.")
            result = grouped[list(numeric)].agg(query.aggregation).reset_index()

    if query.sort_by and query.sort_by in result.columns:
        result = result.sort_values(query.sort_by, ascending=query.ascending, kind="stable")
    return result
