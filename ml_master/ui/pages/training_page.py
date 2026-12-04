"""Model eğitimi sayfası: regresyon, sınıflandırma ve kümeleme."""
from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Optional

from ..theme import colors
from ...core.exceptions import ValidationError
from ...models import SCALERS, ClusterService, ModelSpec, Task, TrainConfig, Trainer, save_bundle
from ..widgets import DataTable, FigureView, ParamForm, ScrollableFrame, ToolTip
from .base_page import BasePage

INSTALL_HINTS = {"xgboost": "pip install xgboost", "catboost": "pip install catboost", "tabpfn": "pip install tabpfn"}


class TrainingPage(BasePage):
    title = "Model Eğitimi"

    def build(self):
        paned = ttk.PanedWindow(self.content, orient="horizontal")
        paned.pack(fill="both", expand=True)
        self.side = ScrollableFrame(paned, width=400)
        paned.add(self.side, weight=0)
        self.results = ttk.Notebook(paned)
        paned.add(self.results, weight=1)
        self._build_results()
        body = self.side.body

        # Görev ve model -------------------------------------------------
        box = ttk.LabelFrame(body, text="1. Görev ve model", padding=8)
        box.pack(fill="x", padx=4, pady=4)
        self.task_var = tk.StringVar(value=Task.REGRESSION.value)
        tasks = ttk.Frame(box)
        tasks.pack(fill="x")
        for task in Task:
            ttk.Radiobutton(tasks, text=task.label, value=task.value, variable=self.task_var,
                            command=self._on_task_change).pack(side="left", padx=(0, 10))
        self.model_var = tk.StringVar()
        self.model_combo = ttk.Combobox(box, textvariable=self.model_var, state="readonly", height=20)
        self.model_combo.pack(fill="x", pady=(6, 2))
        self.model_combo.bind("<<ComboboxSelected>>", lambda e: self._on_model_change())
        self.model_desc = ttk.Label(box, wraplength=360, foreground=colors.muted, justify="left")
        self.model_desc.pack(fill="x")
        self.missing_libs = ttk.Label(box, wraplength=360, foreground=colors.muted, justify="left")
        self.missing_libs.pack(fill="x")

        # Veri -----------------------------------------------------------
        box = ttk.LabelFrame(body, text="2. Veri", padding=8)
        box.pack(fill="x", padx=4, pady=4)
        head = ttk.Frame(box)
        head.pack(fill="x")
        ttk.Label(head, text="Girdi sütunları (X)").pack(side="left")
        ttk.Button(head, text="Temizle", width=8, command=lambda: self._select_x(False)).pack(side="right")
        ttk.Button(head, text="Tümü", width=6, command=lambda: self._select_x(True)).pack(side="right", padx=2)
        list_frame = ttk.Frame(box)
        list_frame.pack(fill="x", pady=2)
        self.x_list = tk.Listbox(list_frame, selectmode="multiple", height=8, exportselection=False)
        sb = ttk.Scrollbar(list_frame, command=self.x_list.yview)
        self.x_list.configure(yscrollcommand=sb.set)
        self.x_list.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.x_list.bind("<<ListboxSelect>>", lambda e: self._update_x_count())
        self.x_count = ttk.Label(box, foreground=colors.muted)
        self.x_count.pack(anchor="w")
        self.y_frame = ttk.Frame(box)
        self.y_frame.pack(fill="x", pady=(4, 0))
        ttk.Label(self.y_frame, text="Hedef (Y)").pack(side="left")
        self.y_var = tk.StringVar()
        self.y_combo = ttk.Combobox(self.y_frame, textvariable=self.y_var, state="readonly")
        self.y_combo.pack(side="left", fill="x", expand=True, padx=(8, 0))
        self.data_hint = ttk.Label(box, text="Kategorik X sütunları otomatik one-hot kodlanır, eksik değerler "
                                             "medyanla doldurulur.", wraplength=360, foreground=colors.muted)
        self.data_hint.pack(anchor="w", pady=(4, 0))

        # Ön işleme ve doğrulama -----------------------------------------
        box = ttk.LabelFrame(body, text="3. Ölçekleme ve doğrulama", padding=8)
        box.pack(fill="x", padx=4, pady=4)
        box.columnconfigure(1, weight=1)
        ttk.Label(box, text="Ölçekleme").grid(row=0, column=0, sticky="w")
        self.scaler_labels = {v[0]: k for k, v in SCALERS.items()}
        self.scaler_var = tk.StringVar(value=SCALERS["standard"][0])
        ttk.Combobox(box, textvariable=self.scaler_var, values=list(self.scaler_labels), state="readonly",
                     width=32).grid(row=0, column=1, sticky="ew", pady=2)
        self.validation_frame = ttk.Frame(box)
        self.validation_frame.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        self.validation_var = tk.StringVar(value="holdout")
        ttk.Radiobutton(self.validation_frame, text="Test ayır (%)", value="holdout", variable=self.validation_var
                        ).grid(row=0, column=0, sticky="w")
        self.test_size = tk.StringVar(value="20")
        ttk.Spinbox(self.validation_frame, from_=5, to=50, increment=5, textvariable=self.test_size, width=6
                    ).grid(row=0, column=1, sticky="w", padx=4)
        ttk.Radiobutton(self.validation_frame, text="Çapraz doğrulama (fold)", value="cv",
                        variable=self.validation_var).grid(row=1, column=0, sticky="w")
        self.folds = tk.StringVar(value="5")
        ttk.Spinbox(self.validation_frame, from_=2, to=20, textvariable=self.folds, width=6
                    ).grid(row=1, column=1, sticky="w", padx=4)

        # Parametreler ---------------------------------------------------
        self.params_box = ttk.LabelFrame(body, text="4. Parametreler", padding=8)
        self.params_box.pack(fill="x", padx=4, pady=4)
        self.mode_var = tk.StringVar(value="manual")
        self.mode_frame = ttk.Frame(self.params_box)
        self.mode_frame.pack(fill="x")
        ttk.Radiobutton(self.mode_frame, text="Elle", value="manual", variable=self.mode_var,
                        command=self._build_params).pack(side="left")
        tune = ttk.Radiobutton(self.mode_frame, text="Hiperparametre araması", value="tuning",
                               variable=self.mode_var, command=self._build_params)
        tune.pack(side="left", padx=10)
        ToolTip(tune, "Verilen değer kombinasyonlarını çapraz doğrulamayla dener, en iyisini ayrılmış test setinde ölçer.")
        self.params_holder = ttk.Frame(self.params_box)
        self.params_holder.pack(fill="x", pady=(6, 0))

        # Eylemler -------------------------------------------------------
        actions = ttk.Frame(body)
        actions.pack(fill="x", padx=4, pady=8)
        self.train_btn = ttk.Button(actions, text="Eğit", command=self._train, style="Accent.TButton")
        self.train_btn.pack(fill="x")
        after = ttk.Frame(actions)
        after.pack(fill="x", pady=(4, 0))
        self.save_btn = ttk.Button(after, text="Modeli kaydet…", command=self._save, state="disabled")
        self.save_btn.pack(side="left", expand=True, fill="x")
        self.predict_btn = ttk.Button(after, text="Tahminleri veriye ekle", command=self._add_predictions,
                                      state="disabled")
        self.predict_btn.pack(side="left", expand=True, fill="x", padx=(3, 0))

        self.manual_form: Optional[ParamForm] = None
        self.tuning_form: Optional[ParamForm] = None
        self.last_result = None
        self._trained_df = None
        self._on_task_change()

    def _build_results(self):
        summary_frame = ttk.Frame(self.results, padding=4)
        self.summary = tk.Text(summary_frame, wrap="word", font=("TkFixedFont", 10), state="disabled")
        sb = ttk.Scrollbar(summary_frame, command=self.summary.yview)
        self.summary.configure(yscrollcommand=sb.set)
        self.summary.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.results.add(summary_frame, text="Özet")
        self.result_table = DataTable(self.results, row_limit=2000)
        self._figure_tabs = []
        self._set_summary("Model seçip 'Eğit'e basın. Sonuçlar ve grafikler bu alanda sekmeler halinde görünür.")

    # ---------------------------------------------------------------- yenileme
    @property
    def task(self) -> Task:
        return Task(self.task_var.get())

    @property
    def spec(self) -> Optional[ModelSpec]:
        name = self.model_var.get()
        return self.ctx.registry.get(name) if name else None

    def refresh(self):
        columns = [str(c) for c in self.df.columns]
        selected = {self.x_list.get(i) for i in self.x_list.curselection()}
        self.x_list.delete(0, "end")
        for i, col in enumerate(columns):
            self.x_list.insert("end", col)
            if col in selected:
                self.x_list.selection_set(i)
        self.y_combo.configure(values=columns)
        if self.y_var.get() not in columns:
            self.y_var.set("")
        self._update_x_count()

    def _on_task_change(self):
        specs = self.ctx.registry.for_task(self.task)
        self.model_combo.configure(values=[s.name for s in specs])
        self.model_var.set(specs[0].name if specs else "")
        missing = self.ctx.registry.unavailable(self.task)
        self.missing_libs.configure(text=("Kurulu olmadığı için gizlenen: " + ", ".join(
            f"{s.name} ({INSTALL_HINTS.get(s.requires, s.requires)})" for s in missing)) if missing else "")
        clustering = self.task == Task.CLUSTERING
        if clustering:
            self.y_frame.pack_forget()
            self.validation_frame.grid_remove()
            self.predict_btn.configure(text="Küme etiketlerini veriye ekle")
        else:
            self.y_frame.pack(fill="x", pady=(4, 0), before=self.data_hint)
            self.validation_frame.grid()
            self.predict_btn.configure(text="Tahminleri veriye ekle")
        self._on_model_change()

    def _on_model_change(self):
        spec = self.spec
        self.model_desc.configure(text=spec.description if spec else "")
        if spec is None or not spec.supports_tuning:
            self.mode_var.set("manual")
            self.mode_frame.pack_forget()
        else:
            self.mode_frame.pack(fill="x", before=self.params_holder)
        self._build_params()

    def _build_params(self):
        for child in self.params_holder.winfo_children():
            child.destroy()
        self.manual_form = self.tuning_form = None
        spec = self.spec
        if spec is None:
            return
        if self.mode_var.get() == "tuning":
            top = ttk.Frame(self.params_holder)
            top.pack(fill="x", pady=(0, 6))
            ttk.Label(top, text="Yöntem").pack(side="left")
            self.search_var = tk.StringVar(value="Grid (tüm kombinasyonlar)")
            ttk.Combobox(top, textvariable=self.search_var, state="readonly", width=24,
                         values=["Grid (tüm kombinasyonlar)", "Randomized (rastgele N)"]).pack(side="left", padx=6)
            self.n_iter_var = tk.StringVar(value="20")
            ttk.Label(top, text="N").pack(side="left")
            ttk.Entry(top, textvariable=self.n_iter_var, width=5).pack(side="left", padx=4)
            self.tuning_form = ParamForm(self.params_holder, spec.tuning, self.df if self.store.has_data else None)
            self.tuning_form.pack(fill="x")
            ttk.Label(self.params_holder, text="Aranmayan parametreler varsayılan değerleriyle kullanılır.",
                      foreground=colors.muted).pack(anchor="w", pady=(4, 0))
        elif spec.params:
            self.manual_form = ParamForm(self.params_holder, spec.params, self.df if self.store.has_data else None)
            self.manual_form.pack(fill="x")
        else:
            ttk.Label(self.params_holder, text="Bu modelin ayarlanacak parametresi yok.", foreground=colors.muted).pack(anchor="w")

    def _select_x(self, select: bool):
        if select:
            self.x_list.selection_set(0, "end")
        else:
            self.x_list.selection_clear(0, "end")
        self._update_x_count()

    def _update_x_count(self):
        n = len(self.x_list.curselection())
        self.x_count.configure(text=f"{n} sütun seçili" if n else "Sütun seçilmedi")

    # ---------------------------------------------------------------- eğitim
    def _selected_x(self):
        return [self.x_list.get(i) for i in self.x_list.curselection()]

    def _int(self, var: tk.StringVar, label: str) -> int:
        try:
            return int(float(var.get()))
        except ValueError as exc:
            raise ValidationError(f"{label} tam sayı olmalı.") from exc

    def _build_job(self):
        spec = self.spec
        if spec is None:
            raise ValidationError("Bir model seçin.")
        x_cols = self._selected_x()
        if not x_cols:
            raise ValidationError("En az bir X sütunu seçin.")
        scaler = self.scaler_labels[self.scaler_var.get()]
        params = self.manual_form.get_values() if self.manual_form else {}
        df = self.df

        if spec.task == Task.CLUSTERING:
            return df, lambda: ClusterService().run(df, spec.name, x_cols, scaler, params)

        config = TrainConfig(
            x_columns=x_cols, y_column=self.y_var.get(), scaler=scaler, validation=self.validation_var.get(),
            test_size=self._int(self.test_size, "Test oranı") / 100, cv_folds=self._int(self.folds, "Fold sayısı"),
            mode=self.mode_var.get(), params=params,
        )
        if not config.y_column:
            raise ValidationError("Hedef (Y) sütununu seçin.")
        if config.cv_folds < 2:
            raise ValidationError("Fold sayısı en az 2 olmalı.")
        if self.tuning_form:
            config.grid = self.tuning_form.get_values()
            config.search = "random" if self.search_var.get().startswith("Random") else "grid"
            config.n_iter = max(1, self._int(self.n_iter_var, "N"))
        if scaler == "none" and spec.name.startswith(("MLP", "SVR", "SVC", "KNN")):
            if not messagebox.askyesno("Ölçekleme kapalı", f"{spec.name} ölçeklenmemiş veride genelde kötü sonuç verir. "
                                                            "Yine de devam edilsin mi?", parent=self):
                return None
        return df, lambda: Trainer(spec).train(df, config)

    def _train(self):
        job = self.ctx.guard(self._build_job)
        if not job:
            return
        df, work = job
        self.train_btn.configure(state="disabled", text="Eğitiliyor…")

        def done(result):
            self.train_btn.configure(state="normal", text="Eğit")
            self._trained_df = df
            self._show_result(result)

        def failed(exc):
            self.train_btn.configure(state="normal", text="Eğit")
            self.ctx.show_error(exc, "Eğitim başarısız")

        self.ctx.run_async(work, done, failed, message=f"{self.spec.name} eğitiliyor…")

    def _show_result(self, result):
        self.last_result = result
        for view in self._figure_tabs:
            view.clear()
            self.results.forget(view)
            view.destroy()
        self._figure_tabs = []
        if str(self.result_table) in self.results.tabs():
            self.results.forget(self.result_table)

        self._set_summary(result.summary)
        if result.table is not None:
            self.result_table.show(result.table)
            self.results.add(self.result_table, text="Tablo")
        for title, figure in result.figures:
            view = FigureView(self.results)
            view.set_figure(figure)
            self.results.add(view, text=title)
            self._figure_tabs.append(view)
        self.results.select(0)
        has_output = result.bundle is not None or getattr(result, "labels", None) is not None
        self.save_btn.configure(state="normal" if result.bundle is not None else "disabled")
        self.predict_btn.configure(state="normal" if has_output else "disabled")
        self.ctx.set_status("Eğitim tamamlandı.")

    def _set_summary(self, text: str):
        self.summary.configure(state="normal")
        self.summary.delete("1.0", "end")
        self.summary.insert("1.0", text)
        self.summary.configure(state="disabled")

    # ---------------------------------------------------------------- çıktı
    def _save(self):
        if not self.last_result or self.last_result.bundle is None:
            return
        name = self.last_result.bundle.model_name.lower().replace(" ", "_")
        path = filedialog.asksaveasfilename(parent=self, defaultextension=".joblib", initialfile=f"{name}.joblib",
                                            filetypes=[("Joblib", "*.joblib")])
        if path:
            if self.ctx.guard(lambda: save_bundle(self.last_result.bundle, path) or True):
                self.ctx.set_status(f"Model kaydedildi: {path}")
                messagebox.showinfo("Kaydedildi", "Model; ölçekleyici, kodlayıcı ve sınıf etiketleriyle birlikte kaydedildi.\n"
                                    "joblib.load(...).predict(df) ile ham veride tahmin yapabilirsiniz.", parent=self)

    def _add_predictions(self):
        result = self.last_result
        if result is None:
            return
        df = self.df
        is_cluster = hasattr(result, "labels")
        base = "cluster" if is_cluster else f"pred_{result.bundle.model_name.lower().replace(' ', '_')}"
        name, i = base, 2
        while name in df.columns:
            name, i = f"{base}_{i}", i + 1

        def compute():
            if is_cluster and df is self._trained_df and result.labels is not None:
                return result.labels
            if result.bundle is None:
                raise ValidationError("Veri eğitimden sonra değişti ve bu yöntem yeni veriye uygulanamıyor. Yeniden eğitin.")
            return result.bundle.predict(df)

        values = self.ctx.guard(compute)
        if values is None:
            return
        out = df.copy()
        out[name] = values
        self.store.update(out, f"'{name}' sütunu eklendi")
        self.ctx.set_status(f"'{name}' sütunu veriye eklendi.")
