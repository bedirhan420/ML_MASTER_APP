"""Grafik üretim servisi: tek grafik, çoklu panel ve ortak stil seçenekleri."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

from ..core.exceptions import ValidationError
from . import plots
from .base import PlotType

PALETTES = ["deep", "muted", "pastel", "colorblind", "Set2", "tab10", "viridis", "rocket"]

PLOT_TYPES: List[PlotType] = [
    plots.BarPlot(), plots.LinePlot(), plots.ScatterPlot(), plots.RegressionPlot(),
    plots.HistogramPlot(), plots.KdePlot(), plots.EcdfPlot(), plots.QQPlot(),
    plots.BoxPlot(), plots.ViolinPlot(), plots.StripPlot(),
    plots.PiePlot(), plots.CrosstabHeatmap(), plots.CorrelationHeatmap(), plots.ClusterCorrelation(),
    plots.MissingMap(), plots.PairPlot(), plots.JointPlot(),
]
_BY_NAME = {p.name: p for p in PLOT_TYPES}


def get_plot(name: str) -> PlotType:
    return _BY_NAME[name]


@dataclass
class StyleOptions:
    title: str = ""
    palette: str = "deep"
    sample: int = 0          # 0 = tüm veri
    log_x: bool = False
    log_y: bool = False
    rotate_labels: bool = False


@dataclass
class PlotSpec:
    plot_name: str
    values: Dict[str, Any]
    style: StyleOptions = field(default_factory=StyleOptions)

    @property
    def plot(self) -> PlotType:
        return get_plot(self.plot_name)

    def label(self) -> str:
        return self.style.title or self.plot.default_title(self.values)


def _prepare(df: pd.DataFrame, style: StyleOptions) -> pd.DataFrame:
    if style.sample and len(df) > style.sample:
        return df.sample(style.sample, random_state=0)
    return df


def _decorate(ax, spec: PlotSpec) -> None:
    ax.set_title(spec.label(), fontsize=11)
    if spec.style.log_x:
        ax.set_xscale("log")
    if spec.style.log_y:
        ax.set_yscale("log")
    if spec.style.rotate_labels:
        for label in ax.get_xticklabels():
            label.set_rotation(45)
            label.set_horizontalalignment("right")


def render(df: pd.DataFrame, spec: PlotSpec, figsize=(7, 5)) -> Figure:
    """Tek grafik üretir. Figure-level grafikler kendi figürlerini döner."""
    sns.set_theme(style="whitegrid", palette=spec.style.palette)
    data = _prepare(df, spec.style)
    if spec.plot.figure_level:
        fig = spec.plot.make_figure(data, spec.values)
        if spec.style.title:
            fig.suptitle(spec.style.title, y=1.0)
        return fig
    fig = Figure(figsize=figsize, layout="constrained")
    ax = fig.add_subplot(111)
    spec.plot.draw(ax, data, spec.values)
    _decorate(ax, spec)
    return fig


def render_grid(df: pd.DataFrame, specs: List[PlotSpec], columns: int = 2) -> Figure:
    """Birden fazla grafiği tek figürde ızgara olarak çizer."""
    if not specs:
        raise ValidationError("Panelde grafik yok.")
    if any(s.plot.figure_level for s in specs):
        raise ValidationError("Pairplot, jointplot ve kümelenmiş korelasyon panele eklenemez.")
    columns = max(1, min(columns, len(specs)))
    rows = math.ceil(len(specs) / columns)
    sns.set_theme(style="whitegrid", palette=specs[0].style.palette)
    fig = Figure(figsize=(5.5 * columns, 4.2 * rows), layout="constrained")
    for i, spec in enumerate(specs, 1):
        ax = fig.add_subplot(rows, columns, i)
        spec.plot.draw(ax, _prepare(df, spec.style), spec.values)
        _decorate(ax, spec)
    return fig


def close_figure(fig: Figure) -> None:
    """pyplot'a kayıtlı (figure-level) figürleri bellekten bırakır."""
    if fig is not None:
        plt.close(fig)
