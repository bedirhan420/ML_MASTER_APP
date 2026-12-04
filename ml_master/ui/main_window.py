"""Ana pencere: menü, araç çubuğu, sekmeler ve durum çubuğu (composition root'un UI kısmı)."""
from __future__ import annotations

import importlib
import os
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .theme import colors, init as init_theme
from .. import __version__
from ..core import DataEvent, DataEventKind, DataStore
from ..preprocessing.io import OPEN_FILETYPES, SAVE_FILETYPES, load_dataframe, save_dataframe
from .context import AppContext

# (modül, sınıf, sekme başlığı). Sayfalar ilk açıldıklarında içe aktarılır; böylece
# scikit-learn, seaborn gibi ağır kütüphaneler açılışı yavaşlatmaz.
PAGES = [
    ("preprocessing_page", "PreprocessingPage", "Veri Hazırlama"),
    ("feature_page", "FeaturePage", "Özellik Mühendisliği"),
    ("hypothesis_page", "HypothesisPage", "Hipotez Testleri"),
    ("visualization_page", "VisualizationPage", "Görselleştirme"),
    ("training_page", "TrainingPage", "Model Eğitimi"),
]
MOD = "Command" if sys.platform == "darwin" else "Control"
MOD_LABEL = "Cmd" if sys.platform == "darwin" else "Ctrl"

SHORTCUTS = f"""{MOD_LABEL}+O   Veri aç
{MOD_LABEL}+S   Veriyi kaydet
{MOD_LABEL}+Z   Son işlemi geri al
{MOD_LABEL}+1…5 Sekmeler arası geçiş

Tablo
  Sütun başlığına sağ tık   Sütun işlemleri
  Delete                    Seçili satırları sil
  Çift tık (sütun listeleri) Tüm benzersiz değerler

Grafikler
  Alt araç çubuğu ile yakınlaştırma, kaydırma ve kaydetme yapılabilir."""


class MainWindow:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("ML Master")
        root.geometry("1440x880" if sys.platform == "darwin" else "1320x820")
        root.minsize(1000, 640)
        self._setup_style()
        init_theme(root)

        self.store = DataStore()
        self.ctx = AppContext(root, self.store, self.set_status, self.set_busy)
        self.store.subscribe(self._on_data_event)

        self._build_menu()
        self._build_toolbar()
        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill="both", expand=True, padx=6)
        self.pages = [None] * len(PAGES)
        self._holders = []
        for _module, _cls, title in PAGES:
            holder = ttk.Frame(self.notebook)
            self.notebook.add(holder, text=f"  {title}  ")
            self._holders.append(holder)
        self._build_statusbar()
        self.page(0)  # açılış sekmesi hafif (yalnızca pandas)
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)
        self._bind_shortcuts()
        self._update_data_label()

    # ------------------------------------------------------------ kurulum
    def _setup_style(self):
        style = ttk.Style(self.root)
        if sys.platform.startswith("linux") and "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("Accent.TButton", font=("TkDefaultFont", 10, "bold"))
        style.configure("Treeview", rowheight=22)

    def _build_menu(self):
        menubar = tk.Menu(self.root)
        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Veri aç…", accelerator=f"{MOD_LABEL}+O", command=self.open_file)
        file_menu.add_command(label="Veriyi kaydet…", accelerator=f"{MOD_LABEL}+S", command=self.save_file)
        file_menu.add_separator()
        file_menu.add_command(label="Çıkış", command=self.root.quit)
        menubar.add_cascade(label="Dosya", menu=file_menu)
        edit_menu = tk.Menu(menubar, tearoff=0)
        edit_menu.add_command(label="Geri al", accelerator=f"{MOD_LABEL}+Z", command=self.undo)
        menubar.add_cascade(label="Düzen", menu=edit_menu)
        help_menu = tk.Menu(menubar, tearoff=0)
        help_menu.add_command(label="Kısayollar", command=lambda: messagebox.showinfo("Kısayollar", SHORTCUTS,
                                                                                      parent=self.root))
        help_menu.add_command(label="Günlük dosyası", command=self._show_log_path)
        help_menu.add_command(label="Hakkında", command=lambda: messagebox.showinfo(
            "ML Master", f"ML Master {__version__}", parent=self.root))
        menubar.add_cascade(label="Yardım", menu=help_menu)
        self.root.config(menu=menubar)

    def _build_toolbar(self):
        bar = ttk.Frame(self.root, padding=(8, 6))
        bar.pack(fill="x")
        ttk.Label(bar, text="ML Master", font=("TkDefaultFont", 14, "bold")).pack(side="left", padx=(0, 16))
        ttk.Button(bar, text="Veri aç", command=self.open_file).pack(side="left")
        self.save_btn = ttk.Button(bar, text="Kaydet", command=self.save_file, state="disabled")
        self.save_btn.pack(side="left", padx=4)
        self.undo_btn = ttk.Button(bar, text="Geri al", command=self.undo, state="disabled")
        self.undo_btn.pack(side="left")
        self.data_label = ttk.Label(bar, foreground=colors.muted)
        self.data_label.pack(side="right")

    def _build_statusbar(self):
        bar = ttk.Frame(self.root, padding=(8, 3))
        bar.pack(fill="x", side="bottom")
        self.status = ttk.Label(bar, text="Hazır.", style="Status.TLabel")
        self.status.pack(side="left")
        self.progress = ttk.Progressbar(bar, mode="indeterminate", length=160)

    def _bind_shortcuts(self):
        self.root.bind_all(f"<{MOD}-o>", lambda e: self.open_file())
        self.root.bind_all(f"<{MOD}-s>", lambda e: self.save_file())
        self.root.bind_all(f"<{MOD}-z>", lambda e: self._undo_shortcut(e))
        for i in range(len(PAGES)):
            self.root.bind_all(f"<{MOD}-Key-{i + 1}>", lambda e, i=i: self.notebook.select(i))

    def _show_log_path(self):
        from ..utils.runtime import log_file
        messagebox.showinfo("Günlük dosyası", f"Hata ayrıntıları bu dosyaya yazılır:\n\n{log_file()}", parent=self.root)

    # ------------------------------------------------------------ durum
    def set_status(self, text: str):
        self.status.configure(text=text)

    def set_busy(self, busy: bool):
        if busy:
            self.progress.pack(side="right")
            self.progress.start(12)
            self.root.configure(cursor="watch")
        else:
            self.progress.stop()
            self.progress.pack_forget()
            self.root.configure(cursor="")
        self.root.update_idletasks()

    def _update_data_label(self):
        if not self.store.has_data:
            self.data_label.configure(text="Veri yüklenmedi")
            return
        df = self.store.df
        name = os.path.basename(self.store.source_path or "veri")
        self.data_label.configure(text=f"{name}   ·   {len(df):,} satır × {df.shape[1]} sütun")

    def _on_data_event(self, event: DataEvent):
        self._update_data_label()
        self.save_btn.configure(state="normal" if self.store.has_data else "disabled")
        self.undo_btn.configure(state="normal" if self.store.can_undo else "disabled")
        if event.kind == DataEventKind.UNDONE:
            self.set_status(f"Geri alındı: {event.description}")

    def page(self, index: int):
        """Sayfayı gerekirse ilk kez oluşturur ve döner."""
        if self.pages[index] is None:
            module_name, class_name, _title = PAGES[index]
            self.root.configure(cursor="watch")
            self.root.update_idletasks()
            try:
                module = importlib.import_module(f".pages.{module_name}", __package__)
                page = getattr(module, class_name)(self._holders[index], self.ctx)
                page.pack(fill="both", expand=True)
                self.pages[index] = page
            finally:
                self.root.configure(cursor="")
        return self.pages[index]

    def _on_tab_changed(self, _event=None):
        self.page(self.notebook.index(self.notebook.select())).on_show()

    # ------------------------------------------------------------ eylemler
    def open_file(self):
        path = filedialog.askopenfilename(parent=self.root, filetypes=OPEN_FILETYPES)
        if not path:
            return

        def loaded(df):
            self.store.load(df, path)
            self.set_status(f"{os.path.basename(path)} yüklendi.")
            self.notebook.select(0)
            self.page(0).on_show()

        self.ctx.run_async(lambda: load_dataframe(path), loaded, message="Dosya okunuyor…")

    def save_file(self):
        if not self.store.has_data:
            return
        initial = os.path.splitext(os.path.basename(self.store.source_path or "veri"))[0] + "_islenmis.csv"
        path = filedialog.asksaveasfilename(parent=self.root, defaultextension=".csv", initialfile=initial,
                                            filetypes=SAVE_FILETYPES)
        if path and self.ctx.guard(lambda: save_dataframe(self.store.df, path) or True):
            self.set_status(f"Kaydedildi: {path}")

    def _undo_shortcut(self, event):
        # Metin kutularında Ctrl+Z kendi geri alma işlevini kullansın
        if isinstance(event.widget, (tk.Entry, ttk.Entry, tk.Text)):
            return
        self.undo()

    def undo(self):
        if not self.store.can_undo:
            self.set_status("Geri alınacak işlem yok.")
            return
        self.store.undo()
