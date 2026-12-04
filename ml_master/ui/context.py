"""Sayfalar arası paylaşılan servisler (basit bağımlılık enjeksiyonu)."""
from __future__ import annotations

import threading
import tkinter as tk
import traceback
from dataclasses import dataclass, field
from queue import Empty, Queue
from tkinter import messagebox
from typing import Any, Callable, Optional

from ..core import DataStore, MLMasterError


@dataclass
class AppContext:
    root: tk.Tk
    store: DataStore
    set_status: Callable[[str], None]
    set_busy: Callable[[bool], None]
    _registry: Any = field(default=None, repr=False)

    @property
    def registry(self):
        """Model kataloğu scikit-learn'ü yükler; ilk ihtiyaç anında oluşturulur."""
        if self._registry is None:
            from ..models import build_registry
            self._registry = build_registry()
        return self._registry

    def run_async(self, work: Callable[[], Any], on_done: Callable[[Any], None],
                  on_error: Optional[Callable[[BaseException], None]] = None, message: str = "Çalışıyor…") -> None:
        """Uzun işi arka planda çalıştırır; sonuç ana iş parçacığında işlenir.

        Tk nesnelerine yalnızca ana iş parçacığından dokunulur; ``work`` saf hesaplama yapmalıdır.
        """
        results: Queue = Queue()

        def target():
            try:
                results.put((True, work()))
            except BaseException as exc:  # noqa: BLE001 - hatayı UI'ya taşı
                results.put((False, exc))

        self.set_busy(True)
        self.set_status(message)
        threading.Thread(target=target, daemon=True).start()

        def poll():
            try:
                ok, payload = results.get_nowait()
            except Empty:
                self.root.after(120, poll)
                return
            self.set_busy(False)
            if ok:
                on_done(payload)
            else:
                (on_error or self.show_error)(payload)

        self.root.after(120, poll)

    def show_error(self, exc: BaseException, title: str = "İşlem tamamlanamadı") -> None:
        if isinstance(exc, MLMasterError):
            message = str(exc)
        else:
            traceback.print_exception(type(exc), exc, exc.__traceback__)
            message = f"{type(exc).__name__}: {exc}"
        self.set_status(f"Hata: {message.splitlines()[0][:120]}")
        messagebox.showerror(title, message, parent=self.root)

    def guard(self, func: Callable[[], Any], title: str = "İşlem tamamlanamadı") -> Any:
        """Kullanıcı eylemlerini sarar: hataları tek yerden, anlaşılır biçimde gösterir."""
        try:
            return func()
        except Exception as exc:  # noqa: BLE001
            self.show_error(exc, title)
            return None
