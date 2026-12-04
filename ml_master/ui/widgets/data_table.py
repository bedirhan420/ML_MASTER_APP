"""DataFrame gösteren Treeview. Büyük veride arayüzü kilitlememek için satır sınırı vardır."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Callable, List, Optional

import numpy as np
import pandas as pd
from ..theme import colors

DEFAULT_ROW_LIMIT = 1000


def _fmt(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NA or value is pd.NaT:
        return "∅"
    if isinstance(value, (float, np.floating)):
        return f"{value:.6g}"
    return str(value)


class DataTable(ttk.Frame):
    def __init__(self, parent, row_limit: int = DEFAULT_ROW_LIMIT, **kwargs):
        super().__init__(parent, **kwargs)
        self.row_limit = row_limit
        self.tree = ttk.Treeview(self, show="headings", selectmode="extended")
        vsb = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        hsb = ttk.Scrollbar(self, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        self.info = ttk.Label(self, foreground=colors.muted)
        self.tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        self.info.grid(row=2, column=0, columnspan=2, sticky="w", pady=(2, 0))
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self.tree.tag_configure("odd", background=colors.stripe)
        self._index_labels: List = []
        self._columns: List[str] = []
        self.on_heading_menu: Optional[Callable[[str, tk.Event], None]] = None
        self.tree.bind("<Button-3>", self._on_right_click)
        self.tree.bind("<Button-2>", self._on_right_click)  # macOS

    def show(self, df: pd.DataFrame, show_index: bool = False, note: str = "") -> None:
        self.tree.delete(*self.tree.get_children())
        visible = df.head(self.row_limit) if self.row_limit else df
        self._columns = [str(c) for c in df.columns]
        self._index_labels = list(visible.index)
        headers = (["#"] if show_index else []) + self._columns
        rows = [([str(label)] if show_index else []) + [_fmt(v) for v in row]
                for label, row in zip(self._index_labels, visible.to_numpy(dtype=object))]

        self.tree["columns"] = [f"c{i}" for i in range(len(headers))]
        for i, name in enumerate(headers):
            longest = max([len(name)] + [len(r[i]) for r in rows[:50]])
            self.tree.heading(f"c{i}", text=name, anchor="w")
            self.tree.column(f"c{i}", width=min(280, max(55, 8 * longest + 10)), minwidth=40,
                             stretch=False, anchor="w")
        for pos, values in enumerate(rows):
            self.tree.insert("", "end", iid=str(pos), values=values, tags=("odd",) if pos % 2 else ())

        text = f"{len(df):,} satır × {df.shape[1]} sütun"
        if len(visible) < len(df):
            text += f"  (ilk {len(visible):,} satır gösteriliyor)"
        self.info.configure(text=f"{text}   {note}".strip())

    def selected_index_labels(self) -> list:
        return [self._index_labels[int(iid)] for iid in self.tree.selection()]

    def selected_first_cell(self) -> Optional[str]:
        sel = self.tree.selection()
        return self.tree.item(sel[0], "values")[0] if sel else None

    def row_values(self, iid: str) -> tuple:
        return self.tree.item(iid, "values")

    def _on_right_click(self, event):
        if self.on_heading_menu is None:
            return
        region = self.tree.identify_region(event.x, event.y)
        column_id = self.tree.identify_column(event.x)
        if region == "heading" and column_id:
            name = self.tree.heading(column_id, "text")
            if name in self._columns:
                self.on_heading_menu(name, event)
        elif region == "cell":
            row = self.tree.identify_row(event.y)
            if row:
                self.tree.selection_set(row)
                self.on_heading_menu(None, event)
