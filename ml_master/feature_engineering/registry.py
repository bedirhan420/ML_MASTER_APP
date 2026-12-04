"""Operasyon kayıt tablosu. Sıralama arayüzdeki sıralamadır."""
from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List

from . import operations as ops
from .base import FeatureOperation

_OPERATIONS: List[FeatureOperation] = [
    ops.ArithmeticOperation(), ops.LogOperation(), ops.PowerTransformOperation(),
    ops.InteractionOperation(), ops.ModuloOperation(),
    ops.CompareValueOperation(), ops.CompareColumnsOperation(), ops.DropRowsByConditionOperation(),
    ops.ScaleOperation(), ops.ClipOperation(),
    ops.CategoryMappingOperation(), ops.OrdinalEncodingOperation(), ops.OneHotOperation(),
    ops.FrequencyEncodingOperation(), ops.TargetEncodingOperation(), ops.RareCategoryOperation(),
    ops.ManualBinningOperation(), ops.QuantileBinningOperation(), ops.EqualWidthBinningOperation(),
    ops.IndexBinningOperation(),
    ops.ShiftOperation(), ops.DifferenceOperation(), ops.RollingOperation(), ops.CumulativeOperation(),
    ops.DateSplitOperation(), ops.DateDiffOperation(),
    ops.GroupAggregateOperation(),
    ops.TextLengthOperation(), ops.TextContainsOperation(), ops.TextExtractOperation(), ops.TextCaseOperation(),
]


def all_operations() -> List[FeatureOperation]:
    return list(_OPERATIONS)


def by_category() -> "OrderedDict[str, List[FeatureOperation]]":
    grouped: "OrderedDict[str, List[FeatureOperation]]" = OrderedDict()
    for op in _OPERATIONS:
        grouped.setdefault(op.category, []).append(op)
    return grouped


def get(name: str) -> FeatureOperation:
    lookup: Dict[str, FeatureOperation] = {op.name: op for op in _OPERATIONS}
    return lookup[name]


def register(operation: FeatureOperation) -> None:
    """Eklenti tarzı genişleme için."""
    _OPERATIONS.append(operation)
