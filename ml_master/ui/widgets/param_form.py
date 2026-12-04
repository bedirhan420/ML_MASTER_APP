"""``Param`` listesinden otomatik form üretir.

Her parametre tipi için küçük bir alan sınıfı vardır (Strategy). Formu kullanan
sayfalar yalnızca ``get_values`` ile doğrulanmış sözlüğü alır.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from ..theme import colors
from ...core.exceptions import ValidationError
from ...utils.columns import filter_columns
from ...utils.params import Kind, Param, convert_value, is_visible
from .tooltip import ToolTip

MAPPING_LIMIT = 60


class _Field:
    """Tek bir parametrenin arayüz karşılığı."""

    spans_label = False

    def __init__(self, form: "ParamForm", parent, param: Param):
        self.form, self.param = form, param
        self.widget = self.build(parent)

    def build(self, parent) -> tk.Widget:
        raise NotImplementedError

    def get(self) -> Any:
        raise NotImplementedError

    def set(self, value: Any) -> None:
        pass

    def changed(self, *_):
        self.form._on_field_change(self.param.name)


class _EntryField(_Field):
    def build(self, parent):
        default = self.param.default
        if isinstance(default, (list, tuple)):
            default = ", ".join("None" if v is None else str(v) for v in default)
        self.var = tk.StringVar(value="" if default is None else str(default))
        self.var.trace_add("write", self.changed)
        width = 10 if self.param.kind in (Kind.INT, Kind.FLOAT) else 26
        return ttk.Entry(parent, textvariable=self.var, width=width)

    def get(self):
        return self.var.get()

    def set(self, value):
        self.var.set("" if value is None else str(value))


class _BoolField(_Field):
    spans_label = True

    def build(self, parent):
        self.var = tk.BooleanVar(value=bool(self.param.default))
        self.var.trace_add("write", self.changed)
        return ttk.Checkbutton(parent, text=self.param.label, variable=self.var)

    def get(self):
        return self.var.get()

    def set(self, value):
        self.var.set(bool(value))


class _ChoiceField(_Field):
    def options(self) -> List[tuple]:
        return self.param.normalized_choices()

    def build(self, parent):
        self._options = self.options()
        labels = [label for _, label in self._options]
        self.var = tk.StringVar()
        box = ttk.Combobox(parent, textvariable=self.var, values=labels, state="readonly", width=24)
        self.set(self.param.default)
        self.var.trace_add("write", self.changed)
        return box

    def get(self):
        label = self.var.get()
        for value, text in self._options:
            if text == label:
                return value
        return None

    def set(self, value):
        for v, label in self._options:
            if v == value:
                self.var.set(label)
                return
        self.var.set("")


class _ColumnField(_ChoiceField):
    def options(self):
        cols = filter_columns(self.form.df, self.param.column_filter) if self.form.df is not None else []
        options = [(c, str(c)) for c in cols]
        return ([("", "— seçilmedi —")] if self.param.optional else []) + options

    def get(self):
        value = super().get()
        return value or None


class _ListboxField(_Field):
    def options(self) -> List[tuple]:
        return self.param.normalized_choices()

    def build(self, parent):
        self._options = self.options()
        frame = ttk.Frame(parent)
        height = max(2, min(6, len(self._options)))
        self.listbox = tk.Listbox(frame, selectmode="multiple", height=height, exportselection=False, width=26)
        for _, label in self._options:
            self.listbox.insert("end", label)
        self.listbox.pack(side="left", fill="x", expand=True)
        if len(self._options) > height:
            sb = ttk.Scrollbar(frame, orient="vertical", command=self.listbox.yview)
            sb.pack(side="right", fill="y")
            self.listbox.configure(yscrollcommand=sb.set)
        self.set(self.param.default)
        self.listbox.bind("<<ListboxSelect>>", self.changed)
        return frame

    def get(self):
        return [self._options[i][0] for i in self.listbox.curselection()]

    def set(self, value):
        self.listbox.selection_clear(0, "end")
        for i, (v, _) in enumerate(self._options):
            if value and v in value:
                self.listbox.selection_set(i)


class _ColumnsField(_ListboxField):
    def options(self):
        cols = filter_columns(self.form.df, self.param.column_filter) if self.form.df is not None else []
        return [(c, str(c)) for c in cols]


class _RowsField(_Field):
    """Dinamik satır düzenleyici (ör. binning aralıkları)."""

    def build(self, parent):
        frame = ttk.Frame(parent)
        header = ttk.Frame(frame)
        header.pack(fill="x")
        for key, title, width in self.param.fields:
            ttk.Label(header, text=title, width=width, foreground=colors.muted).pack(side="left", padx=1)
        self.rows_frame = ttk.Frame(frame)
        self.rows_frame.pack(fill="x")
        ttk.Button(frame, text="+ Satır ekle", command=self.add_row).pack(anchor="w", pady=(3, 0))
        self.rows: List[tuple] = []
        for row in self.param.default or [{}]:
            self.add_row(row)
        return frame

    def add_row(self, values: Optional[dict] = None):
        values = values or {}
        row_frame = ttk.Frame(self.rows_frame)
        row_frame.pack(fill="x", pady=1)
        entries = {}
        for key, _title, width in self.param.fields:
            var = tk.StringVar(value=str(values.get(key, "")))
            var.trace_add("write", self.changed)
            ttk.Entry(row_frame, textvariable=var, width=width).pack(side="left", padx=1)
            entries[key] = var
        record = (row_frame, entries)
        ttk.Button(row_frame, text="✕", width=3, command=lambda: self.remove_row(record)).pack(side="left", padx=2)
        self.rows.append(record)

    def remove_row(self, record):
        if record in self.rows:
            self.rows.remove(record)
            record[0].destroy()
            self.changed()

    def get(self):
        return [{k: v.get() for k, v in entries.items()} for _, entries in self.rows]


class _MappingField(_Field):
    """Bir sütunun benzersiz değerleri için değer girişi (kategori -> sayı)."""

    def build(self, parent):
        self.frame = ttk.Frame(parent)
        self.vars: Dict[Any, tk.StringVar] = {}
        self._source = None
        ttk.Label(self.frame, text="Önce sütun seçin.", foreground=colors.muted).pack(anchor="w")
        return self.frame

    def refresh(self, column: Optional[str]):
        if column == self._source:
            return
        self._source = column
        for child in self.frame.winfo_children():
            child.destroy()
        self.vars.clear()
        if not column or self.form.df is None:
            ttk.Label(self.frame, text="Önce sütun seçin.", foreground=colors.muted).pack(anchor="w")
            return
        values = self.form.df[column].dropna().unique()
        if len(values) > MAPPING_LIMIT:
            ttk.Label(self.frame, text=f"{len(values)} farklı değer var; elle eşleme için çok fazla.",
                      foreground=colors.error).pack(anchor="w")
            return
        grid = ttk.Frame(self.frame)
        grid.pack(anchor="w")
        try:
            values = sorted(values)
        except TypeError:
            pass
        for i, value in enumerate(values):
            ttk.Label(grid, text=str(value)).grid(row=i, column=0, sticky="e", padx=(0, 4))
            var = tk.StringVar(value=str(i))
            ttk.Entry(grid, textvariable=var, width=8).grid(row=i, column=1, sticky="w", pady=1)
            self.vars[value] = var

    def get(self):
        return {k: v.get() for k, v in self.vars.items()}


FIELD_TYPES = {
    Kind.COLUMN: _ColumnField, Kind.COLUMNS: _ColumnsField, Kind.CHOICE: _ChoiceField,
    Kind.MULTICHOICE: _ListboxField, Kind.INT: _EntryField, Kind.FLOAT: _EntryField,
    Kind.TEXT: _EntryField, Kind.LIST: _EntryField, Kind.BOOL: _BoolField,
    Kind.ROWS: _RowsField, Kind.MAPPING: _MappingField,
}


class ParamForm(ttk.Frame):
    def __init__(self, parent, params: List[Param], df: Optional[pd.DataFrame] = None,
                 on_change: Optional[Callable[[Dict[str, Any]], None]] = None):
        super().__init__(parent)
        self.df = df
        self.params = params
        self.on_change = on_change
        self.fields: Dict[str, _Field] = {}
        self._rows: Dict[str, List[tk.Widget]] = {}
        self._ready = False
        self.columnconfigure(1, weight=1)
        for row, param in enumerate(params):
            field = FIELD_TYPES[param.kind](self, self, param)
            self.fields[param.name] = field
            widgets = []
            if field.spans_label:
                field.widget.grid(row=row, column=0, columnspan=2, sticky="w", pady=2)
                target = field.widget
            else:
                text = param.label + (" ⓘ" if param.help else "")
                label = ttk.Label(self, text=text)
                label.grid(row=row, column=0, sticky="nw", padx=(0, 8), pady=3)
                field.widget.grid(row=row, column=1, sticky="ew", pady=2)
                widgets.append(label)
                target = label
            if param.help:
                ToolTip(target, param.help)
            widgets.append(field.widget)
            self._rows[param.name] = widgets
        self._ready = True
        self._refresh_dependents()

    # ------------------------------------------------------------------
    def peek(self) -> Dict[str, Any]:
        """Doğrulama yapmadan mevcut değerler (isim önerisi vb. için)."""
        values = {}
        for name, field in self.fields.items():
            raw = field.get()
            try:
                values[name] = convert_value(field.param, raw)
            except ValidationError:
                values[name] = raw if raw not in ("",) else None
        return values

    def get_values(self) -> Dict[str, Any]:
        snapshot = self.peek()
        values = {}
        for name, field in self.fields.items():
            if not is_visible(field.param, snapshot):
                values[name] = None
                continue
            values[name] = convert_value(field.param, field.get())
        return values

    def set_values(self, values: Dict[str, Any]) -> None:
        for name, value in values.items():
            if name in self.fields:
                self.fields[name].set(value)

    # ------------------------------------------------------------------
    def _on_field_change(self, _name: str):
        if not self._ready:
            return
        self._refresh_dependents()
        if self.on_change:
            self.on_change(self.peek())

    def _refresh_dependents(self):
        snapshot = self.peek()
        for name, field in self.fields.items():
            visible = is_visible(field.param, snapshot)
            for widget in self._rows[name]:
                if visible:
                    widget.grid()
                else:
                    widget.grid_remove()
            if isinstance(field, _MappingField) and field.param.depends_on:
                field.refresh(snapshot.get(field.param.depends_on))
