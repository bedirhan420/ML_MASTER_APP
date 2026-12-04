"""Bildirimsel (declarative) parametre tanımları.

Özellik mühendisliği operasyonları, grafik tipleri ve modeller ihtiyaç
duydukları girdileri ``Param`` listesi olarak tanımlar. Arayüz bu listeden
formu otomatik üretir; böylece yeni bir operasyon eklemek için UI koduna
dokunmak gerekmez (Open/Closed).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from ..core.exceptions import ValidationError


class Kind(str, Enum):
    COLUMN = "column"            # tek sütun seçimi
    COLUMNS = "columns"          # çoklu sütun seçimi
    CHOICE = "choice"            # sabit seçenekler
    MULTICHOICE = "multichoice"  # sabit seçeneklerden çoklu seçim
    INT = "int"
    FLOAT = "float"
    TEXT = "text"
    LIST = "list"                # virgülle ayrılmış değerler -> list
    BOOL = "bool"
    ROWS = "rows"                # dinamik satır düzenleyici (ör. binning aralıkları)
    MAPPING = "mapping"          # kategori -> değer eşlemesi


class ColumnFilter(str, Enum):
    ANY = "any"
    NUMERIC = "numeric"
    CATEGORICAL = "categorical"
    DATETIME_LIKE = "datetime_like"


ChoiceItem = Union[Any, Tuple[Any, str]]


@dataclass
class Param:
    name: str
    label: str
    kind: Kind
    default: Any = None
    choices: Sequence[ChoiceItem] = ()
    column_filter: ColumnFilter = ColumnFilter.ANY
    optional: bool = False
    help: str = ""
    min: Optional[float] = None
    max: Optional[float] = None
    # ROWS için: [(anahtar, başlık, genişlik), ...]
    fields: Sequence[Tuple[str, str, int]] = ()
    # MAPPING için: hangi sütun parametresinin değerlerine göre eşleme yapılacağı
    depends_on: Optional[str] = None
    # Görünürlük koşulu: {"diğer_param": (değer1, değer2)}
    visible_when: Dict[str, Tuple[Any, ...]] = field(default_factory=dict)

    def normalized_choices(self) -> List[Tuple[Any, str]]:
        items = []
        for choice in self.choices:
            if isinstance(choice, tuple) and len(choice) == 2:
                items.append(choice)
            else:
                items.append((choice, "None" if choice is None else str(choice)))
        return items


# --- Dönüştürme yardımcıları ----------------------------------------------

def parse_scalar(text: str) -> Any:
    """'5' -> 5, '0.1' -> 0.1, 'none' -> None, diğerleri str."""
    value = text.strip()
    lowered = value.lower()
    if lowered in ("none", "null"):
        return None
    if lowered in ("true", "false"):
        return lowered == "true"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def parse_list(text: str) -> List[Any]:
    return [parse_scalar(part) for part in str(text).split(",") if part.strip()]


def parse_int_tuple(text: str, label: str = "Değer") -> Tuple[int, ...]:
    """'64, 32' -> (64, 32). MLP katman boyutları için."""
    try:
        values = tuple(int(part) for part in str(text).replace(";", ",").split(",") if part.strip())
    except ValueError as exc:
        raise ValidationError(f"{label}: virgülle ayrılmış tam sayılar girin (ör. 64, 32).") from exc
    if not values or any(v <= 0 for v in values):
        raise ValidationError(f"{label}: en az bir pozitif tam sayı gerekli.")
    return values


def convert_value(param: Param, raw: Any) -> Any:
    """Ham form değerini parametre tipine çevirir ve doğrular."""
    empty = raw is None or (isinstance(raw, str) and raw.strip() == "") or (
        isinstance(raw, (list, tuple, dict)) and len(raw) == 0
    )
    if empty:
        if param.optional or param.kind == Kind.BOOL:
            return None if param.kind != Kind.BOOL else bool(raw)
        raise ValidationError(f"'{param.label}' alanı boş bırakılamaz.")

    if param.kind == Kind.INT:
        try:
            value = int(float(str(raw).strip()))
        except ValueError as exc:
            raise ValidationError(f"'{param.label}' tam sayı olmalı.") from exc
        _check_range(param, value)
        return value
    if param.kind == Kind.FLOAT:
        try:
            value = float(str(raw).strip().replace(",", "."))
        except ValueError as exc:
            raise ValidationError(f"'{param.label}' sayı olmalı.") from exc
        _check_range(param, value)
        return value
    if param.kind == Kind.LIST:
        values = parse_list(raw)
        if not values and not param.optional:
            raise ValidationError(f"'{param.label}' için en az bir değer girin.")
        return values
    if param.kind == Kind.TEXT:
        return str(raw)
    return raw


def _check_range(param: Param, value: float) -> None:
    if param.min is not None and value < param.min:
        raise ValidationError(f"'{param.label}' en az {param.min:g} olmalı.")
    if param.max is not None and value > param.max:
        raise ValidationError(f"'{param.label}' en fazla {param.max:g} olmalı.")


def is_visible(param: Param, values: Dict[str, Any]) -> bool:
    for other, allowed in param.visible_when.items():
        if values.get(other) not in allowed:
            return False
    return True
