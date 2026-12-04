"""Matplotlib figürlerini Tk içinde gösteren bileşenler."""
from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, ttk
from typing import Optional

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from ..theme import colors


class FigureView(ttk.Frame):
    """Gömülü grafik alanı: araç çubuğu (yakınlaştırma, kaydetme) dahil."""

    def __init__(self, parent, placeholder: str = "", **kwargs):
        super().__init__(parent, **kwargs)
        self.figure: Optional[Figure] = None
        self._canvas: Optional[FigureCanvasTkAgg] = None
        self._toolbar = None
        self._placeholder = ttk.Label(self, text=placeholder, foreground=colors.muted, anchor="center")
        self._placeholder.pack(fill="both", expand=True)

    def set_figure(self, figure: Figure) -> None:
        self.clear()
        self._placeholder.pack_forget()
        self.figure = figure
        self._canvas = FigureCanvasTkAgg(figure, master=self)
        self._toolbar = NavigationToolbar2Tk(self._canvas, self, pack_toolbar=False)
        self._toolbar.update()
        self._toolbar.pack(side="bottom", fill="x")
        self._canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        self._canvas.draw_idle()

    def clear(self) -> None:
        if self._canvas is not None:
            self._canvas.get_tk_widget().destroy()
            self._toolbar.destroy()
            plt.close(self.figure)  # figure-level seaborn figürleri pyplot'ta kayıtlı kalmasın
        self._canvas = self._toolbar = self.figure = None
        self._placeholder.pack(fill="both", expand=True)

    def save(self) -> None:
        if self.figure is None:
            return
        path = filedialog.asksaveasfilename(defaultextension=".png", parent=self,
                                            filetypes=[("PNG", "*.png"), ("SVG", "*.svg"), ("PDF", "*.pdf")])
        if path:
            self.figure.savefig(path, dpi=150, bbox_inches="tight")


def open_figure_window(parent, figure: Figure, title: str = "Grafik") -> tk.Toplevel:
    window = tk.Toplevel(parent)
    window.title(title)
    width = int(figure.get_figwidth() * figure.dpi) + 40
    height = int(figure.get_figheight() * figure.dpi) + 80
    window.geometry(f"{min(width, 1400)}x{min(height, 950)}")
    view = FigureView(window)
    view.pack(fill="both", expand=True)
    view.set_figure(figure)
    window.protocol("WM_DELETE_WINDOW", lambda: (view.clear(), window.destroy()))
    return window
