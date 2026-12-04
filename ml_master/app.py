"""Uygulama giriş noktası."""
from __future__ import annotations

import multiprocessing
import warnings


def main() -> None:
    multiprocessing.freeze_support()  # Windows'ta paketlenmiş exe için gerekli
    import sys
    if "--selftest" in sys.argv:
        sys.exit(selftest())

    from .utils.runtime import setup_logging
    setup_logging()

    import matplotlib
    matplotlib.use("TkAgg")
    import tkinter as tk

    from .ui.main_window import MainWindow

    # Kütüphane uyarıları arayüz kullanıcısı için gürültü; hatalar yine gösterilir.
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

    root = tk.Tk()
    _set_icon(root)
    MainWindow(root)
    root.mainloop()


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
        import tkinter  # noqa: F401
        from matplotlib.backends import backend_tkagg  # noqa: F401
    except Exception:  # noqa: BLE001
        import traceback
        from pathlib import Path
        # Pencereli exe'de stderr yoktur; hatayı çalışma dizinine yaz
        Path("selftest_error.log").write_text(traceback.format_exc(), encoding="utf-8")
        return 1
    return 0


def _set_icon(root) -> None:
    """Pencere/görev çubuğu simgesi (paketli ve geliştirme ortamında)."""
    import sys
    import tkinter as tk
    from pathlib import Path

    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    icon = base / "assets" / "icon.png"
    if icon.exists():
        try:
            root.iconphoto(True, tk.PhotoImage(file=str(icon)))
        except tk.TclError:
            pass


if __name__ == "__main__":
    main()
