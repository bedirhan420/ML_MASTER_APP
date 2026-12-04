"""Veri hazırlama sayfası: inceleme görünümleri, temizlik, sütun işlemleri ve sorgu."""
from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk
from typing import Callable, Optional

import pandas as pd

from ..theme import colors
from ...preprocessing import analysis, cleaning
from ...preprocessing.query import AGGREGATIONS, GROUP_FILTER, OPERATORS, Query, run_query
from ...utils.params import ColumnFilter, Kind, Param
from ..widgets import DataTable, ScrollableFrame, ToolTip, ask_form, show_text
from .base_page import BasePage


class PreprocessingPage(BasePage):
    title = "Veri Hazırlama"

    def build(self):
        paned = ttk.PanedWindow(self.content, orient="horizontal")
        paned.pack(fill="both", expand=True)
        side = ScrollableFrame(paned, width=300)
        paned.add(side, weight=0)
        self.table = DataTable(paned)
        paned.add(self.table, weight=1)
        self.table.on_heading_menu = self._open_column_menu
        self.table.tree.bind("<Double-1>", self._on_double_click)
        self.table.tree.bind("<Delete>", lambda e: self._delete_selected_rows())
        self.table.tree.bind("<BackSpace>", lambda e: self._delete_selected_rows())

        body = side.body
        self._build_view_section(body)
        self._build_cleaning_section(body)
        self._build_query_section(body)
        ttk.Label(body, text="İpucu: sütun başlığına sağ tıklayarak sütun işlemlerini açın. "
                             "Satır seçip Delete ile silebilirsiniz.",
                  wraplength=270, foreground=colors.muted).pack(fill="x", padx=4, pady=8)
        self._view_key = "head"
        self._query_result: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------ bölümler
    def _build_view_section(self, parent):
        box = ttk.LabelFrame(parent, text="Görünüm", padding=8)
        box.pack(fill="x", padx=4, pady=4)
        self.view_labels = {v.label: k for k, v in analysis.ANALYSES.items()}
        self.view_var = tk.StringVar(value=analysis.ANALYSES["head"].label)
        combo = ttk.Combobox(box, textvariable=self.view_var, values=list(self.view_labels), state="readonly")
        combo.pack(fill="x")
        combo.bind("<<ComboboxSelected>>", lambda e: self.show_view(self.view_labels[self.view_var.get()]))

    def _build_cleaning_section(self, parent):
        box = ttk.LabelFrame(parent, text="Temizlik", padding=8)
        box.pack(fill="x", padx=4, pady=4)
        actions = [
            ("Eksik değerleri doldur…", self._fill_missing, "Sayısal ve kategorik sütunlar için ayrı yöntem seçin."),
            ("Eksik içeren satırları sil…", self._drop_missing, None),
            ("Tekrarlı satırları sil", self._drop_duplicates, None),
            ("Aykırı değerler…", self._outliers, "IQR ya da z-skor ile satır silin veya değerleri sınıra kırpın."),
            ("Sütun adlarını standartlaştır", self._standardize_names, "Küçük harf, boşluk yerine alt çizgi."),
            ("Seçili satırları sil", self._delete_selected_rows, "Tabloda satır seçin (Ctrl/Shift ile çoklu)."),
        ]
        for text, command, tip in actions:
            button = ttk.Button(box, text=text, command=command)
            button.pack(fill="x", pady=1)
            if tip:
                ToolTip(button, tip)

    def _build_query_section(self, parent):
        box = ttk.LabelFrame(parent, text="Sorgu", padding=8)
        box.pack(fill="x", padx=4, pady=4)
        box.columnconfigure(1, weight=1)
        self.q_sort, self.q_filter_col, self.q_group = tk.StringVar(), tk.StringVar(), tk.StringVar()
        self.q_asc = tk.BooleanVar(value=True)
        self.q_op, self.q_value, self.q_agg = tk.StringVar(value=">"), tk.StringVar(), tk.StringVar()
        self.column_combos = []

        def row(r, label, widget):
            ttk.Label(box, text=label).grid(row=r, column=0, sticky="w", pady=2, padx=(0, 6))
            widget.grid(row=r, column=1, sticky="ew", pady=2)

        sort = ttk.Combobox(box, textvariable=self.q_sort, state="readonly", width=18)
        row(0, "Sırala", sort)
        ttk.Checkbutton(box, text="Artan", variable=self.q_asc).grid(row=1, column=1, sticky="w")
        filt = ttk.Combobox(box, textvariable=self.q_filter_col, state="readonly", width=18)
        row(2, "Filtre sütunu", filt)
        row(3, "Koşul", ttk.Combobox(box, textvariable=self.q_op, values=OPERATORS, state="readonly", width=18))
        row(4, "Değer", ttk.Entry(box, textvariable=self.q_value))
        group = ttk.Combobox(box, textvariable=self.q_group, state="readonly", width=18)
        row(5, "Grupla", group)
        self.agg_labels = {"": None, **{v: k for k, v in AGGREGATIONS.items()},
                           "Koşulu sağlayan grupları tut": GROUP_FILTER}
        row(6, "Grup işlemi", ttk.Combobox(box, textvariable=self.q_agg, values=list(self.agg_labels),
                                           state="readonly", width=18))
        self.column_combos = [sort, filt, group]
        buttons = ttk.Frame(box)
        buttons.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        ttk.Button(buttons, text="Çalıştır", command=self._run_query).pack(side="left", expand=True, fill="x")
        ttk.Button(buttons, text="Temizle", command=self._clear_query).pack(side="left", expand=True, fill="x", padx=2)
        apply_btn = ttk.Button(box, text="Sonucu veri seti yap", command=self._apply_query)
        apply_btn.grid(row=8, column=0, columnspan=2, sticky="ew", pady=(2, 0))
        ToolTip(apply_btn, "Sorgu sonucu mevcut verinin yerine geçer. Geri al ile dönebilirsiniz.")

    # ------------------------------------------------------------ yenileme
    def refresh(self):
        columns = [""] + [str(c) for c in self.df.columns]
        for combo in self.column_combos:
            combo.configure(values=columns)
            if combo.get() not in columns:
                combo.set("")
        self._query_result = None
        self.show_view(self._view_key)

    def show_view(self, key: str):
        if not self.store.has_data:
            return
        self._view_key = key
        view = analysis.ANALYSES[key]
        self.view_var.set(view.label)
        result = self.ctx.guard(lambda: view.func(self.df))
        if result is not None:
            self.table.show(result, show_index=view.shows_data_rows)

    # ------------------------------------------------------------ yardımcı
    def _mutate(self, transform: Callable[[pd.DataFrame], pd.DataFrame], description: str):
        result = self.ctx.guard(lambda: self.store.apply(transform, description))
        if result is not None:
            self.ctx.set_status(f"{description}  ({len(result):,} satır × {result.shape[1]} sütun)")

    # ------------------------------------------------------------ temizlik
    def _fill_missing(self):
        missing = int(self.df.isna().sum().sum())
        if not missing:
            messagebox.showinfo("Eksik değer yok", "Veride eksik değer bulunmuyor.", parent=self)
            return
        values = ask_form(self, "Eksik değerleri doldur", [
            Param("numeric", "Sayısal sütunlar", Kind.CHOICE, "median",
                  choices=[(k, v[0]) for k, v in cleaning.NUMERIC_FILL.items()]),
            Param("categorical", "Diğer sütunlar", Kind.CHOICE, "mode",
                  choices=[(k, v[0]) for k, v in cleaning.CATEGORICAL_FILL.items()]),
            Param("columns", "Sadece bu sütunlar", Kind.COLUMNS, optional=True,
                  help="Boş bırakılırsa eksik içeren tüm sütunlara uygulanır."),
        ], self.df, intro=f"Toplam {missing:,} eksik hücre var. Medyan, aykırı değerlerden ortalamaya göre daha az etkilenir.")
        if values:
            self._mutate(lambda d: cleaning.fill_missing(d, values["numeric"], values["categorical"], values["columns"]),
                         "Eksik değerler dolduruldu")

    def _drop_missing(self):
        values = ask_form(self, "Eksik satırları sil", [
            Param("columns", "Sadece bu sütunlara bak", Kind.COLUMNS, optional=True,
                  help="Boş bırakılırsa herhangi bir sütunu eksik olan satır silinir."),
        ], self.df)
        if values is not None:
            self._mutate(lambda d: cleaning.drop_missing_rows(d, values["columns"]), "Eksik satırlar silindi")

    def _drop_duplicates(self):
        count = int(self.df.duplicated().sum())
        if not count:
            messagebox.showinfo("Tekrar yok", "Tekrarlı satır bulunmuyor.", parent=self)
            return
        self._mutate(cleaning.drop_duplicates, f"{count:,} tekrarlı satır silindi")

    def _outliers(self, column: Optional[str] = None):
        values = ask_form(self, "Aykırı değerler", [
            Param("columns", "Sütunlar", Kind.COLUMNS, default=[column] if column else None,
                  column_filter=ColumnFilter.NUMERIC, optional=True, help="Boş bırakılırsa tüm sayısal sütunlar."),
            Param("method", "Yöntem", Kind.CHOICE, "iqr",
                  choices=[("iqr", "IQR (çeyrekler arası)"), ("zscore", "Z-skor")]),
            Param("factor", "Eşik", Kind.FLOAT, 1.5, min=0.1,
                  help="IQR için genelde 1.5 (katı: 3), z-skor için 3."),
            Param("action", "İşlem", Kind.CHOICE, "remove",
                  choices=[("remove", "Satırları sil"), ("cap", "Sınıra kırp (sadece IQR)")]),
        ], self.df)
        if not values:
            return
        cols = values["columns"] or [c for c in self.df.select_dtypes("number").columns]
        if values["action"] == "cap":
            self._mutate(lambda d: cleaning.cap_outliers(d, cols, values["factor"]), "Aykırı değerler kırpıldı")
            return
        mask = self.ctx.guard(lambda: cleaning.outlier_rows(self.df, cols, values["method"], values["factor"]))
        if mask is None:
            return
        count = int(mask.sum())
        if not count:
            messagebox.showinfo("Aykırı değer yok", "Seçilen ölçüte göre aykırı satır bulunamadı.", parent=self)
            return
        if messagebox.askyesno("Onay", f"{count:,} satır (%{count / len(mask) * 100:.1f}) silinecek. Devam edilsin mi?",
                               parent=self):
            self._mutate(lambda d: d.loc[~mask].reset_index(drop=True), f"{count:,} aykırı satır silindi")

    def _standardize_names(self):
        self._mutate(cleaning.standardize_column_names, "Sütun adları standartlaştırıldı")

    def _delete_selected_rows(self):
        view = analysis.ANALYSES.get(self._view_key)
        if self._query_result is not None or not view or not view.shows_data_rows:
            messagebox.showinfo("Satır silme", "Satır silmek için 'İlk 20 satır', 'Tüm satırlar' gibi bir veri görünümü açın.",
                                parent=self)
            return
        labels = self.table.selected_index_labels()
        if not labels:
            messagebox.showinfo("Satır silme", "Önce tablodan satır seçin.", parent=self)
            return
        if messagebox.askyesno("Onay", f"{len(labels)} satır silinsin mi?", parent=self):
            self._mutate(lambda d: cleaning.drop_rows(d, labels), f"{len(labels)} satır silindi")

    # ------------------------------------------------------------ sütun menüsü
    def _open_column_menu(self, column: Optional[str], event):
        view = analysis.ANALYSES.get(self._view_key)
        if column is None:
            if not (view and view.column_list):
                return
            column = self.table.selected_first_cell()
        if column not in self.df.columns:
            return
        menu = tk.Menu(self, tearoff=0)
        menu.add_command(label=f"“{column}”", state="disabled")
        menu.add_separator()
        menu.add_command(label="Yeniden adlandır…", command=lambda: self._rename(column))
        menu.add_command(label="Tipini değiştir…", command=lambda: self._convert(column))
        menu.add_command(label="Böl…", command=lambda: self._split(column))
        menu.add_command(label="Değer değiştir…", command=lambda: self._replace(column))
        menu.add_command(label="Eksikleri doldur…", command=lambda: self._fill_column(column))
        menu.add_command(label="Aykırı değerler…", command=lambda: self._outliers(column))
        menu.add_command(label="Benzersiz değerler", command=lambda: self._show_unique(column))
        menu.add_separator()
        menu.add_command(label="Sil", command=lambda: self._delete_column(column))
        menu.tk_popup(event.x_root, event.y_root)

    def _rename(self, column):
        values = ask_form(self, "Yeniden adlandır", [Param("name", "Yeni ad", Kind.TEXT, column)])
        if values:
            self._mutate(lambda d: cleaning.rename_column(d, column, values["name"]), f"'{column}' yeniden adlandırıldı")

    def _convert(self, column):
        values = ask_form(self, "Tip dönüştür", [
            Param("target", "Yeni tip", Kind.CHOICE, "float",
                  choices=[(k, v[0]) for k, v in cleaning.DTYPE_CONVERTERS.items()]),
        ], intro=f"Şu anki tip: {self.df[column].dtype}. Dönüştürülemeyen değerler boş (NaN) olur.")
        if not values:
            return
        lost = {}

        def transform(d):
            out, lost["n"] = cleaning.convert_dtype(d, column, values["target"])
            return out

        self._mutate(transform, f"'{column}' tipi değiştirildi")
        if lost.get("n"):
            messagebox.showwarning("Kayıp değer", f"{lost['n']:,} değer dönüştürülemedi ve boş bırakıldı.", parent=self)

    def _split(self, column):
        values = ask_form(self, "Sütunu böl", [
            Param("sep", "Ayırıcı", Kind.TEXT, " "),
            Param("mode", "Sonuç", Kind.CHOICE, "expand",
                  choices=[("expand", "Her parça yeni sütun"), ("first", "Sadece ilk parça (sütunu değiştir)")]),
        ])
        if values:
            self._mutate(lambda d: cleaning.split_column(d, column, values["sep"], values["mode"]), f"'{column}' bölündü")

    def _replace(self, column):
        values = ask_form(self, "Değer değiştir", [
            Param("old", "Aranan", Kind.TEXT, ""),
            Param("new", "Yeni değer", Kind.TEXT, "", optional=True, help="Boş bırakılırsa değer NaN olur (tam eşleşmede)."),
            Param("whole", "Sadece hücrenin tamamı eşleşirse", Kind.BOOL, True,
                  help="Kapalıysa metnin içindeki geçişler de değiştirilir."),
        ])
        if values:
            self._mutate(lambda d: cleaning.replace_values(d, column, values["old"], values["new"] or "", values["whole"]),
                         f"'{column}' değerleri değiştirildi")

    def _fill_column(self, column):
        numeric = pd.api.types.is_numeric_dtype(self.df[column])
        table = cleaning.NUMERIC_FILL if numeric else cleaning.CATEGORICAL_FILL
        values = ask_form(self, f"'{column}' eksiklerini doldur", [
            Param("method", "Yöntem", Kind.CHOICE, "median" if numeric else "mode",
                  choices=[(k, v[0]) for k, v in table.items() if k != "skip"]),
        ], intro=f"{int(self.df[column].isna().sum()):,} eksik değer var.")
        if values:
            kwargs = {"numeric_strategy": values["method"]} if numeric else {"categorical_strategy": values["method"]}
            self._mutate(lambda d: cleaning.fill_missing(d, columns=[column], **kwargs), f"'{column}' dolduruldu")

    def _show_unique(self, column):
        counts = self.df[column].value_counts(dropna=False)
        text = "\n".join(f"{value!s:<40} {count:>8,}" for value, count in counts.items())
        show_text(self, f"{column}: {len(counts)} farklı değer", text)

    def _delete_column(self, column):
        if messagebox.askyesno("Onay", f"'{column}' sütunu silinsin mi?", parent=self):
            self._mutate(lambda d: cleaning.drop_columns(d, [column]), f"'{column}' silindi")

    def _on_double_click(self, _event):
        if self._view_key in ("unique", "columns", "nunique", "missing_summary"):
            column = self.table.selected_first_cell()
            if column in self.df.columns:
                self._show_unique(column)

    # ------------------------------------------------------------ sorgu
    def _build_query(self) -> Query:
        return Query(sort_by=self.q_sort.get() or None, ascending=self.q_asc.get(),
                     filter_column=self.q_filter_col.get() or None, filter_operator=self.q_op.get() or None,
                     filter_value=self.q_value.get(), group_by=self.q_group.get() or None,
                     aggregation=self.agg_labels.get(self.q_agg.get()))

    def _run_query(self):
        result = self.ctx.guard(lambda: run_query(self.df, self._build_query()))
        if result is not None:
            self._query_result = result
            self.table.show(result, show_index=True, note="(sorgu sonucu)")
            self.ctx.set_status(f"Sorgu: {len(result):,} satır")

    def _apply_query(self):
        if self._query_result is None:
            self._run_query()
        if self._query_result is not None:
            result = self._query_result.reset_index(drop=True)
            self._query_result = None
            self.ctx.guard(lambda: self.store.update(result, "Sorgu sonucu veri seti yapıldı"))

    def _clear_query(self):
        for var in (self.q_sort, self.q_filter_col, self.q_value, self.q_group, self.q_agg):
            var.set("")
        self._query_result = None
        self.show_view(self._view_key)
