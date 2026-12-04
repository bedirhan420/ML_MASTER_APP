"""Küçük, tekrar kullanılabilir diyaloglar."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Any, Dict, List, Optional

import pandas as pd

from ..theme import colors
from ...core.exceptions import ValidationError
from ...utils.params import Param
from .param_form import ParamForm


class FormDialog(tk.Toplevel):
    """Param listesinden form gösterir; Tamam'a basılırsa ``result`` dolu olur."""

    def __init__(self, parent, title: str, params: List[Param], df: Optional[pd.DataFrame] = None,
                 intro: str = "", ok_text: str = "Uygula"):
        super().__init__(parent)
        self.title(title)
        self.transient(parent.winfo_toplevel())
        self.resizable(False, False)
        self.result: Optional[Dict[str, Any]] = None
        body = ttk.Frame(self, padding=14)
        body.pack(fill="both", expand=True)
        if intro:
            ttk.Label(body, text=intro, wraplength=340, foreground=colors.muted).pack(anchor="w", pady=(0, 10))
        self.form = ParamForm(body, params, df)
        self.form.pack(fill="x")
        self.error = ttk.Label(body, foreground=colors.error, wraplength=340)
        self.error.pack(anchor="w", pady=(6, 0))
        buttons = ttk.Frame(body)
        buttons.pack(fill="x", pady=(8, 0))
        ttk.Button(buttons, text="Vazgeç", command=self.destroy).pack(side="right")
        ttk.Button(buttons, text=ok_text, command=self._ok, style="Accent.TButton").pack(side="right", padx=6)
        self.bind("<Return>", lambda e: self._ok())
        self.bind("<Escape>", lambda e: self.destroy())
        self.update_idletasks()
        self.grab_set()
        self.wait_window()

    def _ok(self):
        try:
            self.result = self.form.get_values()
        except ValidationError as exc:
            self.error.configure(text=str(exc))
            return
        self.destroy()


def ask_form(parent, title: str, params: List[Param], df=None, intro: str = "", ok_text: str = "Uygula"):
    return FormDialog(parent, title, params, df, intro, ok_text).result


def show_text(parent, title: str, text: str, width: int = 70, height: int = 20) -> None:
    window = tk.Toplevel(parent)
    window.title(title)
    window.transient(parent.winfo_toplevel())
    frame = ttk.Frame(window, padding=8)
    frame.pack(fill="both", expand=True)
    widget = tk.Text(frame, wrap="word", width=width, height=height, font=("TkFixedFont", 10))
    sb = ttk.Scrollbar(frame, command=widget.yview)
    widget.configure(yscrollcommand=sb.set)
    widget.insert("1.0", text)
    widget.configure(state="disabled")
    widget.pack(side="left", fill="both", expand=True)
    sb.pack(side="right", fill="y")
    ttk.Button(window, text="Kapat", command=window.destroy).pack(pady=(0, 8))
