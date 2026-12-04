from __future__ import annotations

import sys
from tkinter import ttk

from ..theme import colors
from ...core import DataEvent
from ..context import AppContext


class BasePage(ttk.Frame):
    """Tüm sayfaların ortak davranışı.

    Sayfa DataStore'a abone olur (Observer). Veri değiştiğinde, sayfa görünürse
    hemen; değilse sekmeye geçildiğinde yenilenir (gereksiz yeniden çizimi önler).
    """

    title = ""

    def __init__(self, parent, ctx: AppContext):
        super().__init__(parent, padding=8)
        self.ctx = ctx
        self._stale = True
        self._empty = ttk.Label(self, text="Başlamak için Dosya > Veri aç ("
                                f"{'Cmd' if sys.platform == 'darwin' else 'Ctrl'}+O) ile bir veri seti yükleyin.",
                                foreground=colors.muted, anchor="center", font=("TkDefaultFont", 11))
        self.content = ttk.Frame(self)
        ctx.store.subscribe(self._on_data_event)
        self.build()
        self._toggle_empty()

    @property
    def store(self):
        return self.ctx.store

    @property
    def df(self):
        return self.ctx.store.df

    # Alt sınıfların uyguladığı kancalar ---------------------------------
    def build(self) -> None:
        raise NotImplementedError

    def refresh(self) -> None:
        """Veri değiştiğinde kolon listeleri vb. güncellenir."""

    # -------------------------------------------------------------------
    def _on_data_event(self, event: DataEvent) -> None:
        self._stale = True
        if self.winfo_ismapped():
            self.on_show()

    def on_show(self) -> None:
        self._toggle_empty()
        if self._stale and self.store.has_data:
            self._stale = False
            self.refresh()

    def _toggle_empty(self) -> None:
        if self.store.has_data:
            self._empty.pack_forget()
            self.content.pack(fill="both", expand=True)
        else:
            self.content.pack_forget()
            self._empty.pack(fill="both", expand=True)
