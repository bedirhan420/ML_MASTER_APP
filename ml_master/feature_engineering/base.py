"""Özellik mühendisliği operasyonları için soyut temel (Strategy + Template Method)."""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import pandas as pd

from ..core.exceptions import ValidationError
from ..utils.params import Param


class FeatureOperation(ABC):
    """Her operasyon: ne istediğini (params), nasıl isimlendirdiğini ve nasıl hesapladığını tanımlar."""

    name: str = ""
    category: str = ""
    description: str = ""
    #: False ise operasyon yeni sütun adı istemez (ör. tarih ayırma, satır silme)
    needs_output_name: bool = True

    @abstractmethod
    def params(self, df: pd.DataFrame) -> List[Param]:
        ...

    @abstractmethod
    def compute(self, df: pd.DataFrame, values: Dict[str, Any], output: Optional[str]) -> pd.DataFrame:
        """``df`` kopyası üzerinde çalışır ve sonucu döner."""

    def suggest_name(self, values: Dict[str, Any]) -> str:
        return ""

    # Template method: ortak doğrulama + kopyalama
    def apply(self, df: pd.DataFrame, values: Dict[str, Any], output: Optional[str] = None) -> pd.DataFrame:
        if self.needs_output_name:
            output = (output or "").strip()
            if not output:
                raise ValidationError("Yeni sütun adı boş bırakılamaz.")
            if output in df.columns:
                raise ValidationError(f"'{output}' adında bir sütun zaten var.")
        return self.compute(df.copy(), values, output)


def safe_token(value: Any) -> str:
    """Sütun adı önerilerinde kullanmak için değeri sadeleştirir."""
    return re.sub(r"[^\w.-]+", "_", str(value)).strip("_") or "x"


def require_numeric(df: pd.DataFrame, *columns: str) -> None:
    for col in columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValidationError(f"'{col}' sayısal olmalı.")
