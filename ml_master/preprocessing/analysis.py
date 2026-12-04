"""Veri inceleme görünümleri.

Her görünüm bir DataFrame döndüren küçük bir fonksiyondur ve ``ANALYSES``
tablosuna kayıtlıdır. Yeni görünüm eklemek için fonksiyon yazıp tabloya
eklemek yeterlidir.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Callable, Dict

import pandas as pd

from ..utils.columns import numeric_columns, statistical_type


@dataclass
class AnalysisView:
    key: str
    label: str
    func: Callable[[pd.DataFrame], pd.DataFrame]
    shows_data_rows: bool = False  # satır silme vb. için gerçek satırlar mı gösteriliyor
    column_list: bool = False      # satırlar sütun adı mı (sağ tık menüsü için)


def overview(df: pd.DataFrame) -> pd.DataFrame:
    memory_mb = df.memory_usage(deep=True).sum() / 1024 ** 2
    rows = [
        ("Satır sayısı", f"{len(df):,}"),
        ("Sütun sayısı", f"{df.shape[1]:,}"),
        ("Sayısal sütun", len(numeric_columns(df))),
        ("Diğer sütun", df.shape[1] - len(numeric_columns(df))),
        ("Eksik hücre", f"{int(df.isna().sum().sum()):,}"),
        ("Eksik içeren satır", f"{int(df.isna().any(axis=1).sum()):,}"),
        ("Tekrarlı satır", f"{int(df.duplicated().sum()):,}"),
        ("Bellek", f"{memory_mb:.2f} MB"),
    ]
    return pd.DataFrame(rows, columns=["Özellik", "Değer"])


def columns_view(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Sütun": df.columns.astype(str),
        "Pandas tipi": [str(t) for t in df.dtypes],
        "İstatistiksel tip": [statistical_type(df[c]) for c in df.columns],
        "Eksik": [int(df[c].isna().sum()) for c in df.columns],
        "Farklı değer": [int(df[c].nunique()) for c in df.columns],
    })


def info_view(df: pd.DataFrame) -> pd.DataFrame:
    buffer = io.StringIO()
    df.info(buf=buffer)
    return pd.DataFrame({"df.info()": buffer.getvalue().splitlines()})


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    counts = df.isna().sum()
    result = pd.DataFrame({
        "Sütun": counts.index.astype(str),
        "Eksik": counts.values,
        "Oran (%)": (counts.values / max(len(df), 1) * 100).round(2),
    })
    return result.sort_values("Eksik", ascending=False, ignore_index=True)


def missing_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df[df.isna().any(axis=1)]


def duplicate_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df[df.duplicated(keep=False)]


def unique_preview(df: pd.DataFrame, limit: int = 8) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        values = df[col].dropna().unique()
        preview = ", ".join(map(str, values[:limit])) + (" …" if len(values) > limit else "")
        rows.append((str(col), len(values), preview))
    return pd.DataFrame(rows, columns=["Sütun", "Adet", "Değerler (çift tıkla: tümü)"])


def nunique_view(df: pd.DataFrame) -> pd.DataFrame:
    counts = df.nunique().sort_values()
    return pd.DataFrame({"Sütun": counts.index.astype(str), "Farklı değer": counts.values})


def describe_view(df: pd.DataFrame) -> pd.DataFrame:
    numeric = df[numeric_columns(df)]
    if numeric.empty:
        stats = df.describe(include="all").T
    else:
        stats = numeric.describe().T
        stats["skew"] = numeric.skew()
        stats["kurtosis"] = numeric.kurt()
    stats = stats.round(4)
    stats.insert(0, "Sütun", stats.index.astype(str))
    return stats.reset_index(drop=True)


def categorical_describe(df: pd.DataFrame) -> pd.DataFrame:
    cats = df.drop(columns=numeric_columns(df))
    if cats.empty:
        return pd.DataFrame({"Bilgi": ["Kategorik sütun yok."]})
    stats = cats.astype("string").describe().T
    stats.insert(0, "Sütun", stats.index.astype(str))
    return stats.reset_index(drop=True)


def correlation_matrix(df: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    numeric = df[numeric_columns(df)]
    numeric = numeric.loc[:, numeric.nunique() > 1]
    if numeric.shape[1] < 2:
        return pd.DataFrame({"Bilgi": ["Korelasyon için değişkenliği olan en az 2 sayısal sütun gerekli."]})
    corr = numeric.corr(method=method).round(3)
    corr.insert(0, "Sütun", corr.index.astype(str))
    return corr.reset_index(drop=True)


ANALYSES: Dict[str, AnalysisView] = {v.key: v for v in [
    AnalysisView("head", "İlk 20 satır", lambda d: d.head(20), shows_data_rows=True),
    AnalysisView("all", "Tüm satırlar", lambda d: d, shows_data_rows=True),
    AnalysisView("overview", "Genel bakış", overview),
    AnalysisView("columns", "Sütunlar ve tipler", columns_view, column_list=True),
    AnalysisView("info", "Info", info_view),
    AnalysisView("missing_summary", "Eksik değer özeti", missing_summary, column_list=True),
    AnalysisView("missing_rows", "Eksik içeren satırlar", missing_rows, shows_data_rows=True),
    AnalysisView("duplicates", "Tekrarlı satırlar", duplicate_rows, shows_data_rows=True),
    AnalysisView("unique", "Benzersiz değerler", unique_preview, column_list=True),
    AnalysisView("nunique", "Benzersiz değer sayısı", nunique_view, column_list=True),
    AnalysisView("describe", "İstatistikler (sayısal)", describe_view, column_list=True),
    AnalysisView("describe_cat", "İstatistikler (kategorik)", categorical_describe, column_list=True),
    AnalysisView("corr", "Korelasyon matrisi", correlation_matrix),
]}
