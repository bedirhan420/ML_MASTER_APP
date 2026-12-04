"""Açık / karanlık moda uyumlu renkler.

Arayüz kodu sabit renk yerine ``colors.muted`` gibi adlar kullanır. ``init(root)``
uygulama açılırken sistem görünümünü algılar ve uygun paleti seçer.
"""
from __future__ import annotations

import sys
import tkinter as tk
from tkinter import ttk

LIGHT = {
    "text": "#1f2328",
    "muted": "#5f6368",      # açıklama ve ipucu yazıları
    "stripe": "#f1f3f5",     # tablolarda çift satır arka planı
    "error": "#b00020",
    "success": "#1b7f3b",
    "tooltip_bg": "#ffffe8",
    "tooltip_fg": "#1f2328",
}

DARK = {
    "text": "#e8e8e8",
    "muted": "#b4b9bf",
    "stripe": "#2c2f34",
    "error": "#ff7b7b",
    "success": "#6fdc97",
    "tooltip_bg": "#3b3f45",
    "tooltip_fg": "#f0f0f0",
}


class _Palette:
    def __init__(self) -> None:
        self.dark = False
        self._apply(LIGHT)

    def _apply(self, values: dict) -> None:
        for name, value in values.items():
            setattr(self, name, value)


colors = _Palette()


def is_dark(root: tk.Misc) -> bool:
    if sys.platform == "darwin":
        try:
            if int(root.tk.call("tk::unsupported::MacWindowStyle", "isdark", root)):
                return True
        except (tk.TclError, ValueError):
            pass
    try:
        background = ttk.Style(root).lookup("TFrame", "background") or root.cget("background")
        r, g, b = root.winfo_rgb(background)
    except tk.TclError:
        return False
    return (0.299 * r + 0.587 * g + 0.114 * b) / 65535 < 0.5


def init(root: tk.Misc) -> None:
    colors.dark = is_dark(root)
    colors._apply(DARK if colors.dark else LIGHT)
