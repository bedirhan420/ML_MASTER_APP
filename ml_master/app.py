"""Uygulama giriş noktası.

Açılış hızı için:
* Pencere ağır kütüphaneler yüklenmeden önce, bir açılış ekranıyla hemen görünür.
* Sekmeler ilk açıldıklarında oluşturulur (bkz. MainWindow.page).
* scikit-learn, scipy ve seaborn, pencere açıldıktan sonra arka planda önceden yüklenir;
  ilgili sekmeye geçildiğinde bekleme olmaz.
"""
from __future__ import annotations

import multiprocessing
import os
import sys
import threading
import warnings

PRELOAD_MODULES = (
    "scipy.stats",
    "sklearn.ensemble",
    "sklearn.neural_network",
    "ml_master.models",
    "seaborn",
    "ml_master.visualization",
)


def main() -> None:
    multiprocessing.freeze_support()  # Windows'ta paketlenmiş exe için gerekli
    if "--selftest" in sys.argv:
        sys.exit(selftest())

    from .utils.runtime import setup_logging
    setup_logging()
    # Arka ucu matplotlib'i içe aktarmadan seç (matplotlib'i yüklemek açılışı yavaşlatır)
    os.environ.setdefault("MPLBACKEND", "TkAgg")

    import tkinter as tk

    root = tk.Tk()
    root.title("ML Master")
    _set_icon(root)
    splash = _show_splash(root)
    root.update()

    def build():
        # Kütüphane uyarıları arayüz kullanıcısı için gürültü; hatalar yine gösterilir.
        warnings.filterwarnings("ignore", category=FutureWarning)
        warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
        from .ui.main_window import MainWindow

        splash.destroy()
        root.resizable(True, True)
        MainWindow(root)
        _center(root)
        root.after(400, _preload_in_background)

    root.after(10, build)
    root.mainloop()


def _show_splash(root):
    """Ağır modüller yüklenirken gösterilen sade açılış ekranı."""
    import tkinter as tk
    from tkinter import ttk

    root.geometry("420x260")
    root.resizable(False, False)
    _center(root, 420, 260)
    frame = ttk.Frame(root, padding=24)
    frame.pack(fill="both", expand=True)
    icon = getattr(root, "_ml_icon", None)
    if icon is not None:
        tk.Label(frame, image=icon).pack(pady=(6, 10))
    ttk.Label(frame, text="ML Master", font=("TkDefaultFont", 16, "bold")).pack()
    ttk.Label(frame, text="Yükleniyor…").pack(pady=(6, 10))
    bar = ttk.Progressbar(frame, mode="indeterminate", length=220)
    bar.pack()
    bar.start(12)
    return frame


def _center(root, width=None, height=None):
    root.update_idletasks()
    width = width or root.winfo_width()
    height = height or root.winfo_height()
    x = max(0, (root.winfo_screenwidth() - width) // 2)
    y = max(0, (root.winfo_screenheight() - height) // 3)
    root.geometry(f"+{x}+{y}")


def _preload_in_background() -> None:
    """Ağır modülleri arka planda yükler. Hata olursa sessizce geçer (ilgili sekme yine yükler)."""
    def work():
        import importlib
        for name in PRELOAD_MODULES:
            try:
                importlib.import_module(name)
            except Exception:  # noqa: BLE001
                pass

    threading.Thread(target=work, daemon=True, name="preload").start()


def selftest() -> int:
    """Paketin bütünlüğünü arayüz açmadan doğrular (CI için). 0 = başarılı."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import numpy as np
        import pandas as pd

        from .models import ClusterService, TrainConfig, Trainer, build_registry
        from .visualization import PlotSpec, render

        rng = np.random.default_rng(0)
        df = pd.DataFrame({"a": rng.normal(size=120), "b": rng.normal(size=120), "c": rng.choice(["x", "y"], 120)})
        registry = build_registry()
        Trainer(registry.get("MLP Classifier")).train(df, TrainConfig(["a", "b"], "c"))
        Trainer(registry.get("Random Forest Regressor")).train(df, TrainConfig(["b", "c"], "a"))
        ClusterService().run(df, "K-Means", ["a", "b"], "standard", {"auto_k": True, "max_k": 4})
        render(df, PlotSpec("Histogram", {"x": "a", "bins": 20, "kde": True, "stat": "count"}))
        import importlib
        import tkinter  # noqa: F401
        from matplotlib.backends import backend_tkagg  # noqa: F401

        # Dinamik yüklenen sekmeler pakette var mı?
        from .ui.main_window import PAGES
        for module_name, class_name, _title in PAGES:
            getattr(importlib.import_module(f"ml_master.ui.pages.{module_name}"), class_name)
        importlib.import_module("ml_master.ui.widgets.figure_view")
    except Exception:  # noqa: BLE001
        import traceback
        from pathlib import Path
        # Pencereli exe'de stderr yoktur; hatayı çalışma dizinine yaz
        Path("selftest_error.log").write_text(traceback.format_exc(), encoding="utf-8")
        return 1
    return 0


def _set_icon(root) -> None:
    """Pencere/görev çubuğu simgesi (paketli ve geliştirme ortamında)."""
    import tkinter as tk
    from pathlib import Path

    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    icon = base / "assets" / "icon.png"
    if icon.exists():
        try:
            image = tk.PhotoImage(file=str(icon))
            root.iconphoto(True, image)
            # Açılış ekranında 96 px civarında göster (256 px'lik simgeyi küçült)
            factor = max(1, image.width() // 96)
            root._ml_icon = image.subsample(factor, factor)
        except tk.TclError:
            pass


if __name__ == "__main__":
    main()
