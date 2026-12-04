import sys
import tkinter as tk
from tkinter import ttk


class ScrollableFrame(ttk.Frame):
    """Dikey kaydırılabilir kapsayıcı. İçerik ``self.body`` içine eklenir."""

    def __init__(self, parent, width: int = 360, **kwargs):
        super().__init__(parent, **kwargs)
        self.canvas = tk.Canvas(self, borderwidth=0, highlightthickness=0, width=width)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.body = ttk.Frame(self.canvas)
        self._window = self.canvas.create_window((0, 0), window=self.body, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")
        self.body.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self._window, width=e.width))
        self.body.bind("<Enter>", lambda e: self._bind_wheel(True))
        self.body.bind("<Leave>", lambda e: self._bind_wheel(False))

    def _bind_wheel(self, active: bool):
        if active:
            self.canvas.bind_all("<MouseWheel>", self._on_wheel)
            self.canvas.bind_all("<Button-4>", lambda e: self.canvas.yview_scroll(-2, "units"))
            self.canvas.bind_all("<Button-5>", lambda e: self.canvas.yview_scroll(2, "units"))
        else:
            for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                self.canvas.unbind_all(seq)

    def _on_wheel(self, event):
        if self.body.winfo_height() <= self.canvas.winfo_height():
            return
        step = -event.delta if sys.platform == "darwin" else -event.delta // 120
        self.canvas.yview_scroll(step, "units")

    def scroll_top(self):
        self.canvas.yview_moveto(0)
