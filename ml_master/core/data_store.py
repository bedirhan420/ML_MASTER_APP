"""Uygulamanın tek veri kaynağı (single source of truth).

* Observer: sayfalar ``subscribe`` ile veri değişikliklerinden haberdar olur.
* Memento: her değişiklikten önce verinin kopyası saklanır, ``undo`` ile geri alınır.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable, List, Optional

import pandas as pd

from .exceptions import DataNotLoadedError


class DataEventKind(str, Enum):
    LOADED = "loaded"
    CHANGED = "changed"
    UNDONE = "undone"


@dataclass(frozen=True)
class DataEvent:
    kind: DataEventKind
    description: str = ""


Listener = Callable[[DataEvent], None]


class DataStore:
    def __init__(self, max_history: int = 15):
        self._df: Optional[pd.DataFrame] = None
        self._history: List[tuple[pd.DataFrame, str]] = []
        self._listeners: List[Listener] = []
        self._max_history = max_history
        self.source_path: Optional[str] = None

    # --- Okuma -------------------------------------------------------------
    @property
    def has_data(self) -> bool:
        return self._df is not None

    @property
    def df(self) -> pd.DataFrame:
        if self._df is None:
            raise DataNotLoadedError()
        return self._df

    @property
    def can_undo(self) -> bool:
        return bool(self._history)

    @property
    def last_action(self) -> str:
        return self._history[-1][1] if self._history else ""

    # --- Yazma -------------------------------------------------------------
    def load(self, df: pd.DataFrame, source_path: Optional[str] = None) -> None:
        self._df = df
        self._history.clear()
        self.source_path = source_path
        self._notify(DataEvent(DataEventKind.LOADED, "Veri yüklendi"))

    def update(self, new_df: pd.DataFrame, description: str) -> None:
        """Veriyi değiştirir; önceki hali geri alma geçmişine eklenir."""
        if self._df is not None:
            self._history.append((self._df, description))
            if len(self._history) > self._max_history:
                self._history.pop(0)
        self._df = new_df
        self._notify(DataEvent(DataEventKind.CHANGED, description))

    def apply(self, transform: Callable[[pd.DataFrame], pd.DataFrame], description: str) -> pd.DataFrame:
        """Saf bir dönüşüm fonksiyonunu verinin kopyasına uygular."""
        result = transform(self.df.copy())
        self.update(result, description)
        return result

    def undo(self) -> str:
        if not self._history:
            return ""
        previous, description = self._history.pop()
        self._df = previous
        self._notify(DataEvent(DataEventKind.UNDONE, description))
        return description

    # --- Observer ----------------------------------------------------------
    def subscribe(self, listener: Listener) -> None:
        self._listeners.append(listener)

    def unsubscribe(self, listener: Listener) -> None:
        if listener in self._listeners:
            self._listeners.remove(listener)

    def _notify(self, event: DataEvent) -> None:
        for listener in list(self._listeners):
            listener(event)
