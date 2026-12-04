"""Hipotez testleri sayfası."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

from ..theme import colors
from ...hypothesis import HypothesisTester
from ...utils.columns import is_categorical
from ..widgets import FigureView
from .base_page import BasePage

GUIDE = (
    "Test, sütun tiplerine göre otomatik seçilir:\n"
    "• Sayısal – sayısal: Pearson ya da Spearman korelasyonu\n"
    "• Kategorik – kategorik: Ki-kare\n"
    "• Sayısal – kategorik: t-testi / Mann-Whitney (2 grup), ANOVA / Kruskal-Wallis (3+ grup)\n"
    "10 veya daha az farklı değeri olan tam sayı sütunları kategorik kabul edilir."
)


class HypothesisPage(BasePage):
    title = "Hipotez Testleri"

    def build(self):
        top = ttk.Frame(self.content)
        top.pack(fill="x")
        self.col1, self.col2 = tk.StringVar(), tk.StringVar()
        self.alpha = tk.StringVar(value="0.05")
        ttk.Label(top, text="Değişken 1").grid(row=0, column=0, sticky="w")
        self.combo1 = ttk.Combobox(top, textvariable=self.col1, state="readonly", width=24)
        self.combo1.grid(row=0, column=1, padx=6, pady=2)
        ttk.Label(top, text="Değişken 2").grid(row=1, column=0, sticky="w")
        self.combo2 = ttk.Combobox(top, textvariable=self.col2, state="readonly", width=24)
        self.combo2.grid(row=1, column=1, padx=6, pady=2)
        ttk.Label(top, text="Anlamlılık (α)").grid(row=2, column=0, sticky="w")
        ttk.Combobox(top, textvariable=self.alpha, values=["0.01", "0.05", "0.10"], state="readonly",
                     width=8).grid(row=2, column=1, sticky="w", padx=6, pady=2)
        ttk.Button(top, text="Testi çalıştır", command=self._run).grid(row=3, column=1, sticky="w", padx=6, pady=6)
        ttk.Label(top, text=GUIDE, foreground=colors.muted, justify="left").grid(row=0, column=2, rowspan=4,
                                                                           sticky="nw", padx=(30, 0))

        paned = ttk.PanedWindow(self.content, orient="horizontal")
        paned.pack(fill="both", expand=True, pady=(8, 0))
        self.output = tk.Text(paned, wrap="word", width=55, font=("TkFixedFont", 10), state="disabled")
        paned.add(self.output, weight=1)
        self.figure_view = FigureView(paned, placeholder="Test çalıştırılınca ilgili grafik burada görünür.")
        paned.add(self.figure_view, weight=2)

    def refresh(self):
        columns = [str(c) for c in self.df.columns]
        for combo, var in ((self.combo1, self.col1), (self.combo2, self.col2)):
            combo.configure(values=columns)
            if var.get() not in columns:
                var.set("")

    def _run(self):
        col1, col2 = self.col1.get(), self.col2.get()
        result = self.ctx.guard(lambda: HypothesisTester(float(self.alpha.get())).run(self.df, col1, col2))
        if result is None:
            return
        self.output.configure(state="normal")
        self.output.delete("1.0", "end")
        self.output.insert("1.0", result.summary())
        self.output.configure(state="disabled")
        self.ctx.set_status(f"{result.test_name}: p = {result.p_value:.4g}")
        self.figure_view.set_figure(self._figure(result.kind, col1, col2))

    def _figure(self, kind: str, col1: str, col2: str) -> Figure:
        data = self.df[[col1, col2]].dropna()
        fig = Figure(figsize=(6, 4.5), layout="constrained")
        ax = fig.add_subplot(111)
        if kind == "num-num":
            sns.regplot(data=data.sample(min(len(data), 3000), random_state=0), x=col1, y=col2, ax=ax,
                        scatter_kws={"alpha": 0.5, "s": 14}, line_kws={"color": "crimson"})
        elif kind == "cat-cat":
            table = pd.crosstab(data[col1], data[col2], normalize="index")
            table.plot(kind="bar", stacked=True, ax=ax, rot=0)
            ax.set_ylabel("Oran")
        else:
            category, value = (col1, col2) if is_categorical(data[col1]) else (col2, col1)
            sns.boxplot(data=data, x=category, y=value, ax=ax)
        ax.set_title(f"{col1} – {col2}")
        return fig
