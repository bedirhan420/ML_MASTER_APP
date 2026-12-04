"""Veri görselleştirme sayfası: tek grafik ve çoklu panel."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import List, Optional

from ..theme import colors
from ...core.exceptions import ValidationError
from ...visualization import PALETTES, PLOT_TYPES, PlotSpec, StyleOptions, get_plot, render, render_grid
from ..widgets import FigureView, ParamForm, ScrollableFrame, ToolTip, open_figure_window
from .base_page import BasePage


class VisualizationPage(BasePage):
    title = "Görselleştirme"

    def build(self):
        paned = ttk.PanedWindow(self.content, orient="horizontal")
        paned.pack(fill="both", expand=True)
        side = ScrollableFrame(paned, width=360)
        paned.add(side, weight=0)
        self.view = FigureView(paned, placeholder="Grafik tipini ve sütunları seçip 'Çiz'e basın.")
        paned.add(self.view, weight=1)
        body = side.body

        box = ttk.LabelFrame(body, text="Grafik", padding=8)
        box.pack(fill="x", padx=4, pady=4)
        self.plot_var = tk.StringVar(value=PLOT_TYPES[0].name)
        combo = ttk.Combobox(box, textvariable=self.plot_var, values=[p.name for p in PLOT_TYPES],
                             state="readonly", height=20)
        combo.pack(fill="x")
        combo.bind("<<ComboboxSelected>>", lambda e: self._build_form())
        self.desc = ttk.Label(box, wraplength=320, foreground=colors.muted, justify="left")
        self.desc.pack(fill="x", pady=(6, 6))
        self.form_holder = ttk.Frame(box)
        self.form_holder.pack(fill="x")

        style = ttk.LabelFrame(body, text="Görünüm", padding=8)
        style.pack(fill="x", padx=4, pady=4)
        style.columnconfigure(1, weight=1)
        self.title_var = tk.StringVar()
        self.palette_var = tk.StringVar(value="deep")
        self.sample_var = tk.StringVar(value="0")
        self.log_x, self.log_y, self.rotate = tk.BooleanVar(), tk.BooleanVar(), tk.BooleanVar()
        ttk.Label(style, text="Başlık").grid(row=0, column=0, sticky="w")
        ttk.Entry(style, textvariable=self.title_var).grid(row=0, column=1, sticky="ew", pady=2)
        ttk.Label(style, text="Palet").grid(row=1, column=0, sticky="w")
        ttk.Combobox(style, textvariable=self.palette_var, values=PALETTES, state="readonly",
                     width=12).grid(row=1, column=1, sticky="w", pady=2)
        sample_label = ttk.Label(style, text="Örnek satır ⓘ")
        sample_label.grid(row=2, column=0, sticky="w")
        ToolTip(sample_label, "Büyük veride hız için rastgele N satır kullanır. 0 = tüm veri.")
        ttk.Entry(style, textvariable=self.sample_var, width=10).grid(row=2, column=1, sticky="w", pady=2)
        checks = ttk.Frame(style)
        checks.grid(row=3, column=0, columnspan=2, sticky="w", pady=(4, 0))
        ttk.Checkbutton(checks, text="Log X", variable=self.log_x).pack(side="left")
        ttk.Checkbutton(checks, text="Log Y", variable=self.log_y).pack(side="left", padx=8)
        ttk.Checkbutton(checks, text="Etiketleri döndür", variable=self.rotate).pack(side="left")

        actions = ttk.Frame(body)
        actions.pack(fill="x", padx=4, pady=6)
        ttk.Button(actions, text="Çiz", command=self._draw).pack(side="left", expand=True, fill="x")
        ttk.Button(actions, text="Ayrı pencere", command=self._draw_window).pack(side="left", expand=True, fill="x", padx=3)
        ttk.Button(actions, text="Kaydet…", command=self.view.save).pack(side="left", expand=True, fill="x")

        panel = ttk.LabelFrame(body, text="Çoklu panel", padding=8)
        panel.pack(fill="x", padx=4, pady=4)
        ttk.Label(panel, text="Birden fazla grafiği tek figürde karşılaştırın.", foreground=colors.muted).pack(anchor="w")
        self.panel_list = tk.Listbox(panel, height=5)
        self.panel_list.pack(fill="x", pady=4)
        row = ttk.Frame(panel)
        row.pack(fill="x")
        ttk.Label(row, text="Sütun sayısı").pack(side="left")
        self.grid_cols = tk.StringVar(value="2")
        ttk.Spinbox(row, from_=1, to=4, textvariable=self.grid_cols, width=4).pack(side="left", padx=4)
        buttons = ttk.Frame(panel)
        buttons.pack(fill="x", pady=(4, 0))
        ttk.Button(buttons, text="Ekle", command=self._add_to_panel).pack(side="left", expand=True, fill="x")
        ttk.Button(buttons, text="Çıkar", command=self._remove_from_panel).pack(side="left", expand=True, fill="x", padx=2)
        ttk.Button(buttons, text="Paneli çiz", command=self._draw_panel).pack(side="left", expand=True, fill="x")
        self.panel_specs: List[PlotSpec] = []
        self.form: Optional[ParamForm] = None

    def refresh(self):
        previous = self.form.peek() if self.form else None
        self._build_form(previous)

    def _build_form(self, values=None):
        for child in self.form_holder.winfo_children():
            child.destroy()
        plot = get_plot(self.plot_var.get())
        self.desc.configure(text=plot.description)
        self.form = ParamForm(self.form_holder, plot.params(self.df), self.df)
        if values:
            self.form.set_values({k: v for k, v in values.items() if v is not None})
        self.form.pack(fill="x")

    def _spec(self) -> PlotSpec:
        try:
            sample = int(self.sample_var.get() or 0)
        except ValueError as exc:
            raise ValidationError("Örnek satır sayısı tam sayı olmalı.") from exc
        style = StyleOptions(self.title_var.get().strip(), self.palette_var.get(), max(sample, 0),
                             self.log_x.get(), self.log_y.get(), self.rotate.get())
        return PlotSpec(self.plot_var.get(), self.form.get_values(), style)

    def _render(self):
        self.ctx.set_busy(True)
        try:
            return render(self.df, self._spec())
        finally:
            self.ctx.set_busy(False)

    def _draw(self):
        figure = self.ctx.guard(self._render, "Grafik çizilemedi")
        if figure is not None:
            self.view.set_figure(figure)
            self.ctx.set_status(f"Grafik: {self.plot_var.get()}")

    def _draw_window(self):
        figure = self.ctx.guard(self._render, "Grafik çizilemedi")
        if figure is not None:
            open_figure_window(self, figure, self.plot_var.get())

    # ------------------------------------------------------------ panel
    def _add_to_panel(self):
        spec = self.ctx.guard(self._spec)
        if spec is None:
            return
        if spec.plot.figure_level:
            self.ctx.show_error(ValidationError(f"{spec.plot.name} panele eklenemez; tek başına çizin."))
            return
        self.panel_specs.append(spec)
        self.panel_list.insert("end", f"{spec.plot.name}: {spec.label()}")

    def _remove_from_panel(self):
        for index in reversed(self.panel_list.curselection()):
            self.panel_list.delete(index)
            del self.panel_specs[index]

    def _draw_panel(self):
        def build():
            try:
                cols = int(self.grid_cols.get())
            except ValueError:
                cols = 2
            return render_grid(self.df, self.panel_specs, cols)

        figure = self.ctx.guard(build, "Panel çizilemedi")
        if figure is not None:
            open_figure_window(self, figure, "Çoklu panel")
