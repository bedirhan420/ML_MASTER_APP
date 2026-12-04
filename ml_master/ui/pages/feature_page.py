"""Özellik mühendisliği sayfası.

Sol: kategorilere ayrılmış operasyon ağacı. Orta: seçilen operasyonun formu,
sütun adı önerisi, önizleme. Sağ: sonuç tablosu.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Optional

from ..theme import colors
from ...feature_engineering import FeatureOperation, by_category, get
from ..widgets import DataTable, ParamForm, ScrollableFrame
from .base_page import BasePage

PREVIEW_ROWS = 30


class FeaturePage(BasePage):
    title = "Özellik Mühendisliği"

    def build(self):
        paned = ttk.PanedWindow(self.content, orient="horizontal")
        paned.pack(fill="both", expand=True)

        # Operasyon ağacı
        tree_frame = ttk.Frame(paned)
        paned.add(tree_frame, weight=0)
        ttk.Label(tree_frame, text="İşlemler", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        self.op_tree = ttk.Treeview(tree_frame, show="tree", selectmode="browse", height=25)
        self.op_tree.column("#0", width=230)
        self.op_tree.pack(fill="both", expand=True, pady=(4, 0))
        for category, operations in by_category().items():
            parent = self.op_tree.insert("", "end", text=category, open=True)
            for op in operations:
                self.op_tree.insert(parent, "end", iid=op.name, text=op.name)
        self.op_tree.bind("<<TreeviewSelect>>", lambda e: self._select_operation())

        # Form alanı
        self.form_area = ScrollableFrame(paned, width=380)
        paned.add(self.form_area, weight=0)
        body = self.form_area.body
        self.op_title = ttk.Label(body, text="Soldan bir işlem seçin.", font=("TkDefaultFont", 11, "bold"))
        self.op_title.pack(anchor="w", padx=6, pady=(4, 2))
        self.op_desc = ttk.Label(body, text="", wraplength=350, foreground=colors.muted, justify="left")
        self.op_desc.pack(anchor="w", padx=6, pady=(0, 8))
        self.form_holder = ttk.Frame(body)
        self.form_holder.pack(fill="x", padx=6)

        self.name_frame = ttk.Frame(body)
        self.name_label = ttk.Label(self.name_frame, text="Yeni sütun adı")
        self.name_label.pack(anchor="w")
        self.name_var = tk.StringVar()
        self.name_entry = ttk.Entry(self.name_frame, textvariable=self.name_var)
        self.name_entry.pack(fill="x")
        self.name_entry.bind("<Key>", lambda e: setattr(self, "_name_edited", True))
        self.name_frame.pack(fill="x", padx=6, pady=(10, 4))

        buttons = ttk.Frame(body)
        buttons.pack(fill="x", padx=6, pady=6)
        self.preview_btn = ttk.Button(buttons, text="Önizle", command=self._preview, state="disabled")
        self.preview_btn.pack(side="left", expand=True, fill="x")
        self.apply_btn = ttk.Button(buttons, text="Uygula", command=self._apply, state="disabled")
        self.apply_btn.pack(side="left", expand=True, fill="x", padx=(4, 0))
        self.message = ttk.Label(body, text="", wraplength=350)
        self.message.pack(anchor="w", padx=6)

        self.table = DataTable(paned, row_limit=PREVIEW_ROWS)
        paned.add(self.table, weight=1)

        self.operation: Optional[FeatureOperation] = None
        self.form: Optional[ParamForm] = None
        self._name_edited = False

    def refresh(self):
        # Sütunlar değişti: formu yeni sütun listesiyle yeniden kur, girilen değerleri koru
        if self.operation:
            previous = self.form.peek() if self.form else {}
            self._build_form(self.operation, previous)
        self.table.show(self.df.head(PREVIEW_ROWS))

    # ------------------------------------------------------------------
    def _select_operation(self):
        selection = self.op_tree.selection()
        if not selection or self.op_tree.parent(selection[0]) == "":
            return
        self.operation = get(selection[0])
        self._name_edited = False
        self.name_var.set("")
        self._build_form(self.operation)

    def _build_form(self, op: FeatureOperation, values: Optional[dict] = None):
        for child in self.form_holder.winfo_children():
            child.destroy()
        self.op_title.configure(text=op.name)
        self.op_desc.configure(text=op.description)
        self.form = ParamForm(self.form_holder, op.params(self.df), self.df, on_change=self._on_form_change)
        if values:
            self.form.set_values({k: v for k, v in values.items() if v is not None})
        self.form.pack(fill="x")
        label = "Ön ek" if op.name == "One-hot encoding" else "Yeni sütun adı"
        self.name_label.configure(text=label)
        if op.needs_output_name or op.name == "One-hot encoding":
            self.name_frame.pack(fill="x", padx=6, pady=(10, 4), before=self.preview_btn.master)
        else:
            self.name_frame.pack_forget()
        self.preview_btn.configure(state="normal")
        self.apply_btn.configure(state="normal")
        self.message.configure(text="")
        self.form_area.scroll_top()

    def _on_form_change(self, values):
        if not self._name_edited and self.operation:
            self.name_var.set(self.operation.suggest_name(values))

    def _compute(self):
        values = self.form.get_values()
        return self.operation.apply(self.df, values, self.name_var.get())

    def _new_columns(self, result):
        return [c for c in result.columns if c not in self.df.columns]

    def _preview(self):
        result = self.ctx.guard(self._compute)
        if result is None:
            return
        new_cols = self._new_columns(result)
        shown = result[new_cols + [c for c in result.columns if c not in new_cols]] if new_cols else result
        self.table.show(shown.head(PREVIEW_ROWS), note="(önizleme, veri değişmedi)")
        if new_cols:
            stats = result[new_cols[0]]
            self.message.configure(foreground=colors.text, text=(
                f"Önizleme: {len(new_cols)} yeni sütun. '{new_cols[0]}' → tip {stats.dtype}, "
                f"{stats.isna().sum():,} boş, {stats.nunique():,} farklı değer."))
        else:
            self.message.configure(foreground=colors.text, text=f"Önizleme: {len(self.df) - len(result):,} satır silinecek.")

    def _apply(self):
        result = self.ctx.guard(self._compute)
        if result is None:
            return
        new_cols = self._new_columns(result)
        description = f"{self.operation.name}: " + (", ".join(new_cols[:3]) + (" …" if len(new_cols) > 3 else "")
                                                     if new_cols else f"{len(self.df) - len(result)} satır silindi")
        self.store.update(result, description)
        self._name_edited = False
        self.message.configure(foreground=colors.success, text=f"Uygulandı. {description}")
        self.ctx.set_status(description)
