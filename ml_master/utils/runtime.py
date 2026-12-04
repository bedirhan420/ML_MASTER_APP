"""Çalışma ortamı ayarları: paketlenmiş (PyInstaller) uygulama ve günlük dosyası."""
from __future__ import annotations

import contextlib
import logging
import os
import sys
from pathlib import Path

IS_FROZEN = getattr(sys, "frozen", False)
APP_NAME = "ML Master"


def user_data_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", Path.home()))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    path = base / APP_NAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def log_file() -> Path:
    return user_data_dir() / "ml_master.log"


def setup_logging() -> None:
    """Pencereli uygulamada konsol yoktur (stdout/stderr None olabilir).

    Çıktıları günlük dosyasına yönlendirir; aksi halde ilk print ya da
    traceback çağrısı uygulamayı çökertebilir.
    """
    if IS_FROZEN or sys.stderr is None or sys.stdout is None:
        stream = open(log_file(), "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stdout or stream
        sys.stderr = sys.stderr or stream
        if IS_FROZEN:
            sys.stdout = sys.stderr = stream
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def parallel_context():
    """Paketlenmiş uygulamada joblib'in süreç başlatması (loky) exe'yi yeniden çalıştırır.

    Bunun yerine iş parçacığı tabanlı paralellik kullanılır.
    """
    if IS_FROZEN:
        from joblib import parallel_backend
        return parallel_backend("threading")
    return contextlib.nullcontext()
