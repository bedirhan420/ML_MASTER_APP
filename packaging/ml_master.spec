# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller derleme tanımı (Windows, macOS ve Linux).

Kullanım (proje kökünden):
    pyinstaller packaging/ml_master.spec --noconfirm

İsteğe bağlı modelleri (xgboost, catboost, tabpfn) pakete dahil etmek için:
    ML_MASTER_EXTRAS=1 pyinstaller packaging/ml_master.spec --noconfirm
"""
import os
import sys
from pathlib import Path

ROOT = Path(SPECPATH).parent
sys.path.insert(0, str(ROOT))
from ml_master import __version__ as VERSION  # noqa: E402
from PyInstaller.utils.hooks import collect_submodules  # noqa: E402

APP_NAME = "ML Master"
INCLUDE_EXTRAS = os.environ.get("ML_MASTER_EXTRAS") == "1"

excludes = [
    # Kullanılmayan ağır paketler
    "IPython", "jupyter", "notebook", "nbformat", "pytest", "sphinx", "docutils",
    "PyQt5", "PyQt6", "PySide2", "PySide6", "wx", "gi",
    "matplotlib.backends.backend_qt", "matplotlib.backends.backend_qtagg",
    "matplotlib.backends.backend_gtk3agg", "matplotlib.backends.backend_wxagg",
]
if not INCLUDE_EXTRAS:
    # Kurulu olsalar bile pakete alma; uygulama bu modelleri listede gizler.
    excludes += ["xgboost", "catboost", "tabpfn", "torch", "torchvision"]

a = Analysis(
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    datas=[(str(ROOT / "assets"), "assets")],
    # Sekmeler ve bazı bileşenler açılışı hızlandırmak için dinamik yükleniyor;
    # PyInstaller bunları kendisi göremediği için paketin tamamı açıkça ekleniyor.
    hiddenimports=collect_submodules("ml_master") + [
        "matplotlib.backends.backend_tkagg",
        "sklearn.neural_network",
        "openpyxl",
    ],
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)

icon = {"win32": "icon.ico", "darwin": "icon.icns"}.get(sys.platform)
icon_path = str(ROOT / "assets" / icon) if icon else None

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,           # onedir: hızlı açılış
    name=APP_NAME,
    console=False,                   # konsol penceresi açma
    icon=icon_path,
    upx=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
)

coll = COLLECT(exe, a.binaries, a.datas, name=APP_NAME, upx=False)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name=f"{APP_NAME}.app",
        icon=icon_path,
        bundle_identifier="com.mlmaster.app",
        version=VERSION,
        info_plist={
            "CFBundleName": APP_NAME,
            "CFBundleDisplayName": APP_NAME,
            "CFBundleShortVersionString": VERSION,
            "CFBundleVersion": VERSION,
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "11.0",
            "NSRequiresAquaSystemAppearance": False,
        },
    )
