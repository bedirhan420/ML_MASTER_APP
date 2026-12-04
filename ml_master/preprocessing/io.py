"""Dosya okuma/yazma. Uzantıya göre okuyucu seçilir (Strategy + kayıt tablosu)."""
from __future__ import annotations

import os
from typing import Callable, Dict

import pandas as pd

from ..core.exceptions import OperationError


def _read_csv(path: str) -> pd.DataFrame:
    # Ayırıcıyı otomatik bul (",", ";", "\t" ...). Başarısız olursa varsayılana dön.
    try:
        return pd.read_csv(path, sep=None, engine="python", encoding_errors="replace")
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError):
        return pd.read_csv(path, encoding_errors="replace")


READERS: Dict[str, Callable[[str], pd.DataFrame]] = {
    ".csv": _read_csv,
    ".txt": _read_csv,
    ".tsv": lambda p: pd.read_csv(p, sep="\t"),
    ".json": pd.read_json,
    ".xlsx": pd.read_excel,
    ".xls": pd.read_excel,
    ".parquet": pd.read_parquet,
}

WRITERS: Dict[str, Callable[[pd.DataFrame, str], None]] = {
    ".csv": lambda df, p: df.to_csv(p, index=False),
    ".xlsx": lambda df, p: df.to_excel(p, index=False),
    ".json": lambda df, p: df.to_json(p, orient="records", force_ascii=False, indent=2),
    ".parquet": lambda df, p: df.to_parquet(p, index=False),
}

OPEN_FILETYPES = [
    ("Veri dosyaları", "*.csv *.tsv *.txt *.json *.xlsx *.xls *.parquet"),
    ("CSV", "*.csv"), ("Excel", "*.xlsx *.xls"), ("JSON", "*.json"), ("Parquet", "*.parquet"),
    ("Tüm dosyalar", "*.*"),
]
SAVE_FILETYPES = [("CSV", "*.csv"), ("Excel", "*.xlsx"), ("JSON", "*.json"), ("Parquet", "*.parquet")]


def load_dataframe(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    reader = READERS.get(ext)
    if reader is None:
        raise OperationError(f"Desteklenmeyen dosya türü: {ext or '(uzantı yok)'}")
    try:
        df = reader(path)
    except ImportError as exc:
        raise OperationError(f"Bu dosya türü için ek paket gerekli: {exc}") from exc
    except Exception as exc:  # okuma hatalarını kullanıcıya anlaşılır ilet
        raise OperationError(f"Dosya okunamadı: {exc}") from exc
    if df.empty:
        raise OperationError("Dosya boş görünüyor.")
    return df.reset_index(drop=True)


def save_dataframe(df: pd.DataFrame, path: str) -> None:
    ext = os.path.splitext(path)[1].lower() or ".csv"
    writer = WRITERS.get(ext)
    if writer is None:
        raise OperationError(f"Bu biçimde kayıt desteklenmiyor: {ext}")
    try:
        writer(df, path)
    except ImportError as exc:
        raise OperationError(f"Bu biçim için ek paket gerekli: {exc}") from exc
