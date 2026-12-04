"""Arayüz bileşenleri.

FigureView matplotlib'i yüklediği için tembel (lazy) içe aktarılır; böylece
grafik içermeyen sayfalar açılışı yavaşlatmaz.
"""
from .data_table import DataTable
from .dialogs import ask_form, show_text
from .param_form import ParamForm
from .scrollable import ScrollableFrame
from .tooltip import ToolTip

_LAZY = {"FigureView": "figure_view", "open_figure_window": "figure_view"}


def __getattr__(name):
    if name in _LAZY:
        from importlib import import_module
        return getattr(import_module(f".{_LAZY[name]}", __name__), name)
    raise AttributeError(name)


__all__ = ["DataTable", "ParamForm", "FigureView", "open_figure_window", "ScrollableFrame",
           "ToolTip", "ask_form", "show_text"]
