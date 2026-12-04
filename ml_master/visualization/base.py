"""Grafik tipleri için Strategy arayüzü."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ..core.exceptions import ValidationError
from ..utils.params import Param


class PlotType(ABC):
    name: str = ""
    description: str = ""
    #: seaborn figure-level grafikler (pairplot, jointplot, clustermap) kendi figürünü üretir
    figure_level: bool = False

    @abstractmethod
    def params(self, df: pd.DataFrame) -> List[Param]:
        ...

    def draw(self, ax: Axes, df: pd.DataFrame, v: Dict[str, Any]) -> None:
        raise NotImplementedError

    def make_figure(self, df: pd.DataFrame, v: Dict[str, Any]) -> Figure:
        raise NotImplementedError

    def default_title(self, v: Dict[str, Any]) -> str:
        return self.name


def top_categories(series: pd.Series, top_n: int | None) -> list:
    counts = series.value_counts()
    return counts.index.tolist() if not top_n else counts.index[:top_n].tolist()


def require(v: Dict[str, Any], *names: str) -> None:
    for name in names:
        if not v.get(name):
            raise ValidationError(f"'{name}' seçilmedi.")
