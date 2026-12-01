"""Auto run: pick the days, run auto_pipeline.py, watch the progress.

AutoRunPage is the main GUI's sidebar page "Auto run" (AUTOMATION section of main_v2.py), and
AutoRunApp shows the same page on its own:

    pyw -3 auto_run_gui.py          (or double-click auto_run_gui.bat)

The page only drives auto_pipeline.py (with --progress) in a child process and reads its
output, so the processing is exactly what auto_run.bat does; "Preview" runs it with
--dry-run. The Bao components below (Card, PageHeader, ConsoleLog, StatusBar) mirror
main_v2.py's, copied rather than imported so the stand-alone window opens without loading
the processing engines. The calendar marks the days whose raw/ folder already holds Licel
files. Stopping kills the whole process tree and clears the run lock it held.
"""
from __future__ import annotations

import calendar
import csv
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import tkinter as tk
from datetime import date, datetime, timedelta
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Callable, Dict, List, Optional, Set, Tuple

import customtkinter as ctk

import bao_theme as theme

HERE = Path(__file__).resolve().parent
LICEL_RE = re.compile(r"^a\d{2}[1-9A-Ca-c]\d{4}\.\d{6}$")
MONTH_RE = re.compile(r"^\s*([A-Za-z]+)[-_ ]+(\d{4})\s*$")
FETCHED_RE = re.compile(r"fetched (\d{4}-\d{2}-\d{2}): raw \+(\d+) · mpl \+(\d+)")
NO_WINDOW = 0x08000000 if os.name == "nt" else 0
STATUS_TEXT = {"pending": "Waiting", "new-files": "New files → will run", "running": "Running…",
               "ok": "Done ✓", "failed": "Failed ✗", "no-signal": "No laser return", "crashed": "Crashed ✗"}
STATUS_BG = {"new-files": theme.NAVY_SOFT, "running": theme.ORANGE_SOFT, "ok": theme.GREEN_SOFT,
             "failed": theme.RED_SOFT, "crashed": theme.RED_SOFT, "no-signal": theme.CREAM}


def load_cfg() -> Dict:
    try:
        return json.loads((HERE / "auto_config.local.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def state_dir(cfg: Dict) -> Path:
    return Path(cfg.get("state_dir") or Path(cfg.get("root", ".")) / "_auto")


def inbox_dir(cfg: Dict) -> Optional[Path]:
    """Where the TR40's raw files are put (auto_pipeline.inbox_dir): "raw_inbox" in the
    config, else <root>/Raw data when it exists."""
    if cfg.get("raw_inbox"):
        return Path(cfg["raw_inbox"])
    d = Path(cfg.get("root", "")) / "Raw data"
    return d if cfg.get("root") and d.is_dir() else None


def raw_days(root: Path, inbox: Optional[Path] = None) -> Set[date]:
    """Local days that already have Licel files: in a day's raw/, still lying in a month
    folder, or waiting in the raw-data inbox to be sorted."""
    out: Set[date] = set()
    if inbox is not None and inbox.is_dir():
        for _dp, _ds, names in os.walk(inbox):
            for n in names:
                if LICEL_RE.match(n):
                    try:
                        out.add(date(2000 + int(n[1:3]), int(n[3], 16), int(n[4:6])))
                    except ValueError:
                        pass
    if not root.is_dir():
        return out

    def from_name(n: str) -> Optional[date]:
        try:
            return date(2000 + int(n[1:3]), int(n[3], 16), int(n[4:6]))
        except (ValueError, IndexError):
            return None
    for month in root.iterdir():
        if not month.is_dir() or not MONTH_RE.match(month.name):
            continue
        for e in os.scandir(month):
            if e.is_file() and LICEL_RE.match(e.name):
                d = from_name(e.name)
                if d:
                    out.add(d)
            elif e.is_dir() and re.fullmatch(r"\d{4}-\d{2}-\d{2}", e.name):
                try:
                    if any(LICEL_RE.match(x.name) for x in os.scandir(Path(e.path) / "raw") if x.is_file()):
                        out.add(datetime.strptime(e.name, "%Y-%m-%d").date())
                except OSError:
                    pass
    return out


def python_exe() -> str:
    """python.exe, also when this window runs under pythonw.exe (the child needs a stdout)."""
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe" and (exe.parent / "python.exe").exists():
        return str(exe.parent / "python.exe")
    return str(exe)


def kill_tree(pid: int) -> None:
    try:
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, creationflags=NO_WINDOW)
    except OSError:
        pass


# ═════════════════════════════════════════════════════════════════════════════
# Bao components (as in main_v2.py)
# ═════════════════════════════════════════════════════════════════════════════
class Card(ctk.CTkFrame):
    """White rounded card with an icon + title row and a body frame."""

    def __init__(self, master, title: str = "", icon: str = ""):
        super().__init__(master, **theme.card_style())
        self.grid_columnconfigure(0, weight=1)
        row = 0
        if title:
            header = ctk.CTkFrame(self, fg_color="transparent")
            header.grid(row=0, column=0, sticky="ew", padx=theme.CARD_PAD_X, pady=(theme.CARD_PAD_Y, 10))
            header.grid_columnconfigure(1, weight=1)
            if icon:
                ctk.CTkLabel(header, text=icon, font=(theme.FONT_FAMILY, 16)).grid(row=0, column=0, padx=(0, 8))
            ctk.CTkLabel(header, text=title, font=theme.F_H2, text_color=theme.TEXT_PRIMARY,
                         anchor="w").grid(row=0, column=1, sticky="w")
            self.header = header
            row = 1
        self.body = ctk.CTkFrame(self, fg_color="transparent")
        self.body.grid(row=row, column=0, sticky="nsew", padx=theme.CARD_PAD_X,
                       pady=(0 if title else theme.CARD_PAD_Y, theme.CARD_PAD_Y))
        self.body.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(row, weight=1)


class PageHeader(ctk.CTkFrame):
    """Page title, subtitle and a status badge (tone: orange, green, red, navy, default)."""

    def __init__(self, master, title: str, subtitle: str = "", badge: Optional[Tuple[str, str]] = None):
        super().__init__(master, fg_color="transparent")
        self.grid_columnconfigure(0, weight=1)
        row0 = ctk.CTkFrame(self, fg_color="transparent")
        row0.grid(row=0, column=0, sticky="ew")
        row0.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(row0, text=title, font=(theme.FONT_FAMILY, 26, "bold"), text_color=theme.TEXT_PRIMARY,
                     anchor="w").grid(row=0, column=0, sticky="w")
        self.badge = ctk.CTkLabel(row0, text="", **theme.chip_style("default"))
        self.badge.grid(row=0, column=1, sticky="e", padx=(8, 0))
        if badge:
            self.set_badge(*badge)
        else:
            self.badge.grid_remove()
        if subtitle:
            ctk.CTkLabel(self, text=subtitle, font=theme.F_SMALL, text_color=theme.TEXT_SECONDARY,
                         anchor="w").grid(row=1, column=0, sticky="w", pady=(4, 0))

    def set_badge(self, text: str, tone: str = "default"):
        self.badge.configure(text=f"  {text}  ", **{k: v for k, v in theme.chip_style(tone).items() if k != "font"})
        self.badge.grid()


class ConsoleLog(ctk.CTkFrame):
    """Dark-tinted console log card with a clear button."""

    def __init__(self, master, title: str = "Console Log", extra: Optional[Tuple[str, Callable]] = None):
        super().__init__(master, **theme.card_style())
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=theme.CARD_PAD_X, pady=(theme.CARD_PAD_Y, 8))
        header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(header, text=title, font=theme.F_H2, text_color=theme.TEXT_PRIMARY,
                     anchor="w").grid(row=0, column=0, sticky="w")
        if extra:
            ctk.CTkButton(header, text=extra[0], command=extra[1], **theme.ghost_button_style(),
                          width=110).grid(row=0, column=1, padx=(8, 0))
        ctk.CTkButton(header, text="Clear", command=self.clear, **theme.ghost_button_style(),
                      width=70).grid(row=0, column=2, padx=(8, 0))
        wrap = ctk.CTkFrame(self, fg_color=theme.CHARCOAL, corner_radius=theme.RADIUS_INPUT)
        wrap.grid(row=1, column=0, sticky="nsew", padx=theme.CARD_PAD_X, pady=(0, theme.CARD_PAD_Y))
        wrap.grid_columnconfigure(0, weight=1)
        wrap.grid_rowconfigure(0, weight=1)
        self.text = tk.Text(wrap, bg=theme.CHARCOAL, fg="#E8E5E0", insertbackground="#E8E5E0", relief="flat",
                            borderwidth=0, highlightthickness=0, font=("Consolas", 10), wrap="word",
                            state="disabled", padx=12, pady=10)
        self.text.grid(row=0, column=0, sticky="nsew", padx=2, pady=2)

    def log(self, msg: str):
        self.text.configure(state="normal")
        self.text.insert("end", msg + "\n")
        self.text.see("end")
        self.text.configure(state="disabled")

    def clear(self):
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.configure(state="disabled")

    def get(self) -> str:
        return self.text.get("1.0", "end")


class StatusBar(ctk.CTkFrame):
    """Inline status indicator: coloured dot + message."""

    def __init__(self, master):
        super().__init__(master, fg_color="transparent")
        self.dot = ctk.CTkLabel(self, text="●", font=(theme.FONT_FAMILY, 12), text_color=theme.TEXT_MUTED)
        self.dot.pack(side="left", padx=(0, 6))
        self.label = ctk.CTkLabel(self, text="Ready", font=theme.F_SMALL, text_color=theme.TEXT_SECONDARY)
        self.label.pack(side="left")

    def set(self, msg: str, tone: str = "info"):
        colors = {"info": (theme.TEXT_MUTED, theme.TEXT_SECONDARY), "running": (theme.ORANGE, theme.ORANGE),
                  "ok": (theme.GREEN, theme.GREEN), "error": (theme.RED, theme.RED)}
        dot, lbl = colors.get(tone, colors["info"])
        self.dot.configure(text_color=dot)
        self.label.configure(text=msg, text_color=lbl)


def checkbox(parent, text: str, var) -> ctk.CTkCheckBox:
    return ctk.CTkCheckBox(parent, text=text, variable=var, font=theme.F_SMALL, text_color=theme.TEXT_PRIMARY,
                           fg_color=theme.ORANGE, hover_color=theme.ORANGE_HOVER, border_color=theme.BORDER,
                           checkmark_color="#fff", corner_radius=4, border_width=2)


def chip_button(parent, text: str, command) -> ctk.CTkButton:
    return ctk.CTkButton(parent, text=text, command=command, width=10, height=28, corner_radius=theme.RADIUS_PILL,
                         fg_color=theme.CREAM_SOFT, hover_color=theme.CREAM, text_color=theme.TEXT_PRIMARY,
                         border_width=1, border_color=theme.BORDER, font=theme.F_SMALL)


def style_tables(win, *, bao_colours: bool) -> float:
    """The Bao.Treeview style; returns the display scaling (pixel sizes follow it like the
    CTk widgets do). With *bao_colours* (the stand-alone window) the ttk theme becomes
    "clam" so headings take the cream colour; inside the main GUI the theme is left alone,
    so the tables look like the Raw QC page's."""
    try:
        s = ctk.ScalingTracker.get_widget_scaling(win)
    except Exception:
        s = 1.0
    st = ttk.Style(win)
    if bao_colours:
        st.theme_use("clam")
        st.configure("Bao.Treeview", font=(theme.FONT_FAMILY, 10), rowheight=int(26 * s), borderwidth=0,
                     background=theme.CARD_BG, fieldbackground=theme.CARD_BG, foreground=theme.TEXT_PRIMARY)
        st.layout("Bao.Treeview", [("Bao.Treeview.treearea", {"sticky": "nswe"})])
        st.configure("Bao.Treeview.Heading", font=(theme.FONT_FAMILY, 10, "bold"), background=theme.CREAM_SOFT,
                     foreground=theme.TEXT_PRIMARY, relief="flat", borderwidth=0, padding=(4, int(4 * s)))
        st.map("Bao.Treeview.Heading", background=[("active", theme.CREAM)])
        st.map("Bao.Treeview", background=[("selected", theme.ORANGE_SOFT)],
               foreground=[("selected", theme.TEXT_PRIMARY)])
        st.configure("Vertical.TScrollbar", background=theme.LIGHT_GRAY, troughcolor=theme.CARD_BG,
                     borderwidth=0, arrowcolor=theme.TEXT_MUTED, relief="flat")
    else:
        st.configure("Bao.Treeview", font=(theme.FONT_FAMILY, 11), rowheight=int(26 * s),
                     background=theme.CARD_BG, fieldbackground=theme.CARD_BG)
        st.configure("Bao.Treeview.Heading", font=(theme.FONT_FAMILY, 11, "bold"))
    return s


def table(parent, cols, scale: float = 1.0, style: str = "Bao.Treeview") -> ttk.Treeview:
    """A Bao-styled Treeview with a scrollbar, gridded into *parent*."""
    tv = ttk.Treeview(parent, columns=[c for c, *_ in cols], show="headings", style=style)
    for key, text, w, anchor, stretch in cols:
        tv.heading(key, text=text, anchor=anchor)
        tv.column(key, width=int(w * scale), minwidth=int(w * scale * 0.8), anchor=anchor, stretch=stretch)
    for st, bg in STATUS_BG.items():
        tv.tag_configure(st, background=bg)
    sb = ttk.Scrollbar(parent, orient="vertical", command=tv.yview)
    tv.configure(yscrollcommand=sb.set)
    tv.grid(row=0, column=0, sticky="nsew")
    sb.grid(row=0, column=1, sticky="ns")
    parent.grid_columnconfigure(0, weight=1)
    parent.grid_rowconfigure(0, weight=1)
    return tv


# ═════════════════════════════════════════════════════════════════════════════
# Calendar
# ═════════════════════════════════════════════════════════════════════════════
class CalendarPopup(ctk.CTkToplevel):
    """Pick one day; days that already have raw files are green, the picked one orange."""

    def __init__(self, master, current: date, marked: Set[date], on_pick):
        super().__init__(master)
        self.title("Pick a day")
        self.resizable(False, False)
        self.configure(fg_color=theme.CARD_BG)
        self.transient(master)
        self.on_pick, self.marked, self.current = on_pick, marked, current
        self.ym = (current.year, current.month)
        head = ctk.CTkFrame(self, fg_color="transparent")
        head.pack(fill="x", padx=14, pady=(14, 6))
        ctk.CTkButton(head, text="◀", width=34, command=lambda: self.shift(-1),
                      **theme.ghost_button_style(height=30)).pack(side="left")
        self.lbl = ctk.CTkLabel(head, text="", font=theme.F_H2, text_color=theme.TEXT_PRIMARY)
        self.lbl.pack(side="left", expand=True)
        ctk.CTkButton(head, text="▶", width=34, command=lambda: self.shift(1),
                      **theme.ghost_button_style(height=30)).pack(side="right")
        self.grid_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.grid_frame.pack(padx=14, pady=(0, 6))
        foot = ctk.CTkFrame(self, fg_color="transparent")
        foot.pack(fill="x", padx=14, pady=(0, 12))
        ctk.CTkLabel(foot, text="  raw files already here  ", **theme.chip_style("green")).pack(side="left")
        ctk.CTkButton(foot, text="Today", width=70, command=lambda: self.pick(date.today()),
                      **theme.ghost_button_style(height=28)).pack(side="right")
        self.draw()
        self.after(50, self.grab_set)

    def shift(self, k: int):
        y, m = self.ym
        m += k
        y, m = (y - 1, 12) if m < 1 else (y + 1, 1) if m > 12 else (y, m)
        self.ym = (y, m)
        self.draw()

    def draw(self):
        for w in self.grid_frame.winfo_children():
            w.destroy()
        y, m = self.ym
        self.lbl.configure(text=f"{calendar.month_name[m]} {y}")
        for j, d in enumerate(["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"]):
            ctk.CTkLabel(self.grid_frame, text=d, width=40, font=theme.F_TINY,
                         text_color=theme.TEXT_MUTED).grid(row=0, column=j)
        today = date.today()
        for i, week in enumerate(calendar.Calendar(firstweekday=0).monthdatescalendar(y, m), start=1):
            for j, d in enumerate(week):
                if d.month != m:
                    ctk.CTkLabel(self.grid_frame, text="", width=40).grid(row=i, column=j)
                    continue
                picked, has = d == self.current, d in self.marked
                ctk.CTkButton(self.grid_frame, text=str(d.day), width=40, height=32, corner_radius=8,
                              fg_color=theme.ORANGE if picked else theme.GREEN_SOFT if has else theme.CARD_BG,
                              hover_color=theme.ORANGE_SOFT, text_color="#FFFFFF" if picked else theme.TEXT_PRIMARY,
                              border_width=1 if d == today else 0, border_color=theme.NAVY,
                              font=(theme.FONT_FAMILY, 12, "bold" if has else "normal"),
                              command=lambda d=d: self.pick(d)).grid(row=i, column=j, padx=1, pady=1)

    def pick(self, d: date):
        self.on_pick(d)
        self.grab_release()
        self.destroy()


# ═════════════════════════════════════════════════════════════════════════════
# The page (main GUI sidebar "Auto run", and the stand-alone window)
# ═════════════════════════════════════════════════════════════════════════════
class AutoRunPage(ctk.CTkFrame):
    """Auto run as a page: Run view (date range, options, run + progress, days of this run,
    console) and History view (runs.csv). *app_state* is accepted for the main GUI's page
    signature and not used. Built light and silent: the main GUI is also created headless by
    auto_pipeline's workers, so nothing is scanned or asked until the page is first shown."""

    def __init__(self, master, app_state=None, *, standalone: bool = False):
        super().__init__(master, fg_color="transparent")
        self.standalone = standalone
        self.cfg = load_cfg()
        self.root_dir = Path(self.cfg.get("root", ""))
        self.inbox = inbox_dir(self.cfg)
        self.proc: Optional[subprocess.Popen] = None
        self.q: "queue.Queue[Optional[str]]" = queue.Queue()
        self.t0 = 0.0
        self.run_started = ""
        self.days_status: Dict[str, str] = {}
        self.new_files: Dict[str, int] = {}
        self.dry = self.stopped = False
        self.marked: Set[date] = set()
        self._shown = False

        yesterday = date.today() - timedelta(days=1)
        self.start_var = ctk.StringVar(value=f"{yesterday - timedelta(days=6):%Y-%m-%d}")
        self.end_var = ctk.StringVar(value=f"{yesterday:%Y-%m-%d}")
        self.fetch_var = ctk.BooleanVar(value=True)
        self.pics_var = ctk.BooleanVar(value=bool(self.cfg.get("pics", True)))
        self.force_var = ctk.BooleanVar(value=False)
        self.today_var = ctk.BooleanVar(value=False)
        self.view_var = ctk.StringVar(value="Run")
        for v in (self.start_var, self.end_var, self.today_var, self.fetch_var):
            v.trace_add("write", lambda *_: self.update_range_note())
        self.scale = style_tables(self, bao_colours=standalone)

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)
        self.header = PageHeader(self, "Auto run",
                                 "Sort new raw files from Raw data, fetch TR40 + Mini-MPL from the cloud, "
                                 "then run every changed day through all steps",
                                 badge=("Idle", "default"))
        self.header.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        ctk.CTkSegmentedButton(bar, values=["Run", "History"], variable=self.view_var, command=self.show_view,
                               font=theme.F_SMALL, selected_color=theme.ORANGE,
                               selected_hover_color=theme.ORANGE_HOVER, width=220).pack(side="left")
        links = [("🧾  Latest log", self.open_log), ("📄  README", self.open_readme),
                 ("📁  Results folder", lambda: self.open_path(self.root_dir))]
        if self.inbox is not None:
            links.append(("📥  Raw data", lambda: self.open_path(self.inbox)))
        for text, cmd in links:
            ctk.CTkButton(bar, text=text, command=cmd, width=10,
                          **theme.ghost_button_style(height=32, font=theme.F_SMALL)).pack(side="right", padx=(4, 0))
        self.views = {"Run": self.build_run_view(), "History": self.build_history_view()}
        self.show_view("Run")

    # ---- views ---------------------------------------------------------------------------------
    def show_view(self, name: str):
        self.view_var.set(name)
        for k, v in self.views.items():
            if k == name:
                v.grid(row=2, column=0, sticky="nsew")
            else:
                v.grid_remove()
        if name == "History" and self._shown:
            self.load_history()

    def on_show(self):
        """Called by the main GUI when the page is opened (and once by the stand-alone window)."""
        if self.proc is None:
            self.marked = raw_days(self.root_dir, self.inbox)
            self.update_range_note()
            self.load_history()
        if not self._shown and not self.cfg:
            messagebox.showerror("No configuration", "auto_config.local.json was not found next to the program.\n"
                                                     "See docs/auto_run_guide.md, section 3.", parent=self.winfo_toplevel())
        self._shown = True

    def build_run_view(self) -> ctk.CTkFrame:
        page = ctk.CTkFrame(self, fg_color="transparent")
        page.grid_columnconfigure(0, weight=3, uniform="run")      # 3:2 whatever the contents ask for
        page.grid_columnconfigure(1, weight=2, uniform="run")
        page.grid_rowconfigure(2, weight=1)

        c = Card(page, "Date range", "📅")
        c.grid(row=0, column=0, sticky="nsew", padx=(0, 8), pady=(0, 12))
        b = c.body
        fields = ctk.CTkFrame(b, fg_color="transparent")
        fields.grid(row=0, column=0, sticky="w")
        for k, (lab, var) in enumerate((("From", self.start_var), ("To", self.end_var))):
            ctk.CTkLabel(fields, text=lab, font=theme.F_SMALL, text_color=theme.TEXT_SECONDARY,
                         anchor="w").grid(row=0, column=k, sticky="w", padx=(0 if k == 0 else 18, 0))
            box = ctk.CTkFrame(fields, fg_color="transparent")
            box.grid(row=1, column=k, sticky="w", padx=(0 if k == 0 else 18, 0), pady=(2, 0))
            ctk.CTkEntry(box, textvariable=var, width=130, **theme.input_style()).pack(side="left")
            ctk.CTkButton(box, text="📅", width=40, command=lambda v=var: self.open_calendar(v),
                          **theme.secondary_button_style(height=36)).pack(side="left", padx=(6, 0))
        chips = ctk.CTkFrame(b, fg_color="transparent")
        chips.grid(row=1, column=0, sticky="w", pady=(12, 0))
        y = date.today() - timedelta(days=1)
        first_this = date.today().replace(day=1)
        last_prev = first_this - timedelta(days=1)
        for text, a, z in (("Yesterday", y, y), ("7 days", y - timedelta(days=6), y),
                           ("14 days", y - timedelta(days=13), y),
                           ("This month", first_this, max(y, first_this)),
                           ("Last month", last_prev.replace(day=1), last_prev)):
            chip_button(chips, text, lambda a=a, z=z: self.set_range(a, z)).pack(side="left", padx=(0, 6))
        self.range_note = ctk.CTkLabel(b, text="", font=theme.F_TINY, text_color=theme.TEXT_SECONDARY,
                                       anchor="w", justify="left", wraplength=520)
        self.range_note.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        b.bind("<Configure>", lambda e: self.range_note.configure(
            wraplength=max(200, int(e.width / self.scale) - 8)), add="+")

        o = Card(page, "Options", "⚙️")
        o.grid(row=0, column=1, sticky="nsew", pady=(0, 12))
        for i, (text, var) in enumerate((("Fetch new files from the cloud (TR40 + Mini-MPL)", self.fetch_var),
                                         ("Save the picture archive (~3.5 min per block)", self.pics_var),
                                         ("Run again even if the files did not change", self.force_var),
                                         ("Include today (the day is not over yet)", self.today_var))):
            checkbox(o.body, text, var).grid(row=i, column=0, sticky="w", pady=4)

        r = Card(page, "Run", "🚀")
        r.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 12))
        bar = ctk.CTkFrame(r.body, fg_color="transparent")
        bar.grid(row=0, column=0, sticky="ew")
        bar.grid_columnconfigure(3, weight=1)
        self.run_btn = ctk.CTkButton(bar, text="▶  Start", width=140, command=lambda: self.start(False),
                                     **theme.primary_button_style())
        self.run_btn.grid(row=0, column=0)
        self.dry_btn = ctk.CTkButton(bar, text="Preview (no changes)", width=180, command=lambda: self.start(True),
                                     **theme.secondary_button_style())
        self.dry_btn.grid(row=0, column=1, padx=8)
        self.stop_btn = ctk.CTkButton(bar, text="■  Stop", width=100, command=self.stop, state="disabled",
                                      fg_color=theme.RED_SOFT, hover_color=theme.RED_SOFT, text_color=theme.RED,
                                      corner_radius=theme.RADIUS_BUTTON, height=40, font=theme.F_BODY_B)
        self.stop_btn.grid(row=0, column=2)
        self.status = StatusBar(bar)
        self.status.grid(row=0, column=3, sticky="e")
        prog = ctk.CTkFrame(r.body, fg_color="transparent")
        prog.grid(row=1, column=0, sticky="ew", pady=(16, 0))
        prog.grid_columnconfigure(1, weight=1)
        self.pct_lbl = ctk.CTkLabel(prog, text="0 %", font=theme.F_H1, text_color=theme.ORANGE, width=80, anchor="w")
        self.pct_lbl.grid(row=0, column=0, rowspan=2, sticky="w")
        self.step_lbl = ctk.CTkLabel(prog, text="Not started", font=theme.F_BODY, text_color=theme.TEXT_PRIMARY,
                                     anchor="w")
        self.step_lbl.grid(row=0, column=1, sticky="ew", padx=(8, 0))
        self.time_lbl = ctk.CTkLabel(prog, text="", font=theme.F_SMALL, text_color=theme.TEXT_MUTED)
        self.time_lbl.grid(row=0, column=2, sticky="e")
        self.bar = ctk.CTkProgressBar(prog, progress_color=theme.ORANGE, fg_color=theme.LIGHT_GRAY, height=8,
                                      corner_radius=4)
        self.bar.set(0)
        self.bar.grid(row=1, column=1, columnspan=2, sticky="ew", padx=(8, 0), pady=(6, 0))
        self.busy_note = ctk.CTkLabel(r.body, text="⚠  While this runs, don't process the same days by hand in "
                                                   "the other steps — both write the same result files.",
                                      **theme.chip_style("orange"))
        self.busy_note.grid(row=2, column=0, sticky="w", pady=(12, 0))
        self.busy_note.grid_remove()

        d = Card(page, "Days in this run", "📋")
        d.grid(row=2, column=0, sticky="nsew", padx=(0, 8))
        d.body.grid_rowconfigure(0, weight=1)
        holder = tk.Frame(d.body, bg=theme.CARD_BG, highlightthickness=1, highlightbackground=theme.BORDER)
        holder.grid(row=0, column=0, sticky="nsew")
        self.days_tv = table(holder, (("day", "Day", 92, "center", False), ("status", "Status", 150, "center", False),
                                      ("raw", "Raw", 42, "center", False), ("mpl", "MPL", 42, "center", False),
                                      ("rawqc", "Raw QC", 62, "center", False), ("summary", "Summary", 200, "w", True)),
                             self.scale)
        self.console = ConsoleLog(page, "Console Log")
        self.console.grid(row=2, column=1, sticky="nsew")
        return page

    def build_history_view(self) -> ctk.CTkFrame:
        page = ctk.CTkFrame(self, fg_color="transparent")
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(0, weight=1)
        c = Card(page, "Run history — every day processed, newest first (runs.csv)", "🕘")
        c.grid(row=0, column=0, sticky="nsew")
        ctk.CTkButton(c.header, text="Refresh", width=90, command=self.load_history,
                      **theme.ghost_button_style()).grid(row=0, column=2, sticky="e")
        c.body.grid_rowconfigure(0, weight=1)
        holder = tk.Frame(c.body, bg=theme.CARD_BG, highlightthickness=1, highlightbackground=theme.BORDER)
        holder.grid(row=0, column=0, sticky="nsew")
        self.hist_tv = table(holder, (("time", "Run at", 140, "center", False), ("day", "Day", 96, "center", False),
                                      ("status", "Status", 130, "center", False), ("raw", "Raw", 46, "center", False),
                                      ("mpl", "MPL", 46, "center", False), ("blocks", "Blocks", 54, "center", False),
                                      ("rawqc", "Raw QC", 64, "center", False), ("summary", "Summary", 300, "w", True),
                                      ("failed", "Failed steps", 220, "w", True)), self.scale)
        return page

    # ---- days ----------------------------------------------------------------------------------
    @staticmethod
    def parse_day(s: str) -> Optional[date]:
        try:
            return datetime.strptime(s.strip(), "%Y-%m-%d").date()
        except ValueError:
            return None

    def set_range(self, a: date, b: date):
        self.start_var.set(f"{a:%Y-%m-%d}")
        self.end_var.set(f"{b:%Y-%m-%d}")

    def open_calendar(self, var):
        cur = self.parse_day(var.get()) or date.today()
        CalendarPopup(self.winfo_toplevel(), cur, self.marked, lambda d: var.set(f"{d:%Y-%m-%d}"))

    def update_range_note(self):
        if not hasattr(self, "range_note"):
            return
        a, b = self.parse_day(self.start_var.get()), self.parse_day(self.end_var.get())
        if not a or not b:
            self.range_note.configure(text="Type the days as YYYY-MM-DD, e.g. 2026-10-29", text_color=theme.RED)
            return
        if a > b:
            self.range_note.configure(text="The first day must not be after the last day", text_color=theme.RED)
            return
        n = (b - a).days + 1
        have = sorted(d for d in self.marked if a <= d <= b)
        txt = f"{n} day(s) · {len(have)} already have raw files"
        if have:
            txt += ": " + ", ".join(f"{d:%d %b}" for d in have[:10]) + (" …" if len(have) > 10 else "")
        if self.fetch_var.get():
            txt += " · the others are looked for in the cloud"
        if b >= date.today() and not self.today_var.get():
            txt += " · today is skipped unless 'Include today' is ticked"
        self.range_note.configure(text=txt, text_color=theme.TEXT_SECONDARY)

    # ---- running -------------------------------------------------------------------------------
    @property
    def busy(self) -> bool:
        return self.proc is not None

    def start(self, dry: bool):
        if self.proc is not None:
            return
        a, b = self.parse_day(self.start_var.get()), self.parse_day(self.end_var.get())
        if not a or not b or a > b:
            messagebox.showerror("Check the days", "The date range is not valid (YYYY-MM-DD, first ≤ last).",
                                 parent=self.winfo_toplevel())
            return
        args = [python_exe(), "-u", str(HERE / "auto_pipeline.py"), "--progress",
                "--since", f"{a:%Y-%m-%d}", "--until", f"{b:%Y-%m-%d}"]
        if dry:
            args.append("--dry-run")
        if not self.fetch_var.get():
            args.append("--no-fetch")
        args.append("--pics" if self.pics_var.get() else "--no-pics")
        if self.force_var.get():
            args.append("--force")
        if self.today_var.get():
            args.append("--include-today")
        try:
            self.proc = subprocess.Popen(args, cwd=str(HERE), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         text=True, encoding="utf-8", errors="replace",
                                         env=dict(os.environ, PYTHONIOENCODING="utf-8"), creationflags=NO_WINDOW)
        except OSError as e:
            messagebox.showerror("Could not start", str(e), parent=self.winfo_toplevel())
            self.proc = None
            return
        self.dry, self.stopped = dry, False
        self.t0 = time.time()
        self.run_started = f"{datetime.now():%Y-%m-%d %H:%M:%S}"
        self.days_status.clear()
        self.new_files.clear()
        self.days_tv.delete(*self.days_tv.get_children())
        self.console.clear()
        self.console.log("$ auto_pipeline.py " + " ".join(args[4:]))
        self.set_progress(0, "Preview: nothing is downloaded or processed" if dry else "Starting")
        self.header.set_badge("Previewing" if dry else "Running", "navy" if dry else "orange")
        self.status.set("Preview running…" if dry else "Running…", "running")
        if not dry:
            self.busy_note.grid()
        self.run_btn.configure(state="disabled")
        self.dry_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal", fg_color=theme.RED, hover_color="#E02A4C", text_color="#FFFFFF")
        self.show_view("Run")
        threading.Thread(target=self.reader, args=(self.proc,), daemon=True).start()
        self.after(100, self.poll)
        self.after(1000, self.clock)

    def reader(self, proc: subprocess.Popen):
        for line in proc.stdout:
            self.q.put(line.rstrip("\n"))
        proc.wait()
        self.q.put(None)

    def poll(self):
        done = False
        try:
            while True:
                line = self.q.get_nowait()
                if line is None:
                    done = True
                    break
                self.handle(line)
        except queue.Empty:
            pass
        if done:
            self.finished()
        else:
            self.after(150, self.poll)

    def handle(self, line: str):
        if line.startswith("@@P "):
            parts = line.split(" ", 2)
            try:
                self.set_progress(float(parts[1]), parts[2] if len(parts) > 2 else "")
            except ValueError:
                pass
        elif line.startswith("@@T "):
            for d in (d for d in line[4:].strip().split(",") if d and d != "-"):
                self.set_day(d, "pending")
        elif line.startswith("@@D "):
            parts = line.split()
            if len(parts) >= 3:
                self.set_day(parts[1], parts[2])
        else:
            self.console.log(line)
            m = FETCHED_RE.search(line)
            if m:
                self.new_files[m.group(1)] = int(m.group(2)) + int(m.group(3))
            if "another run holds" in line:
                messagebox.showwarning("Another run is going",
                                       line + "\n\nIf no run is going, delete that run.lock file.",
                                       parent=self.winfo_toplevel())

    def set_progress(self, pct: float, text: str):
        pct = max(0.0, min(100.0, pct))
        self.bar.set(pct / 100)
        self.pct_lbl.configure(text=f"{pct:.0f} %")
        if text:
            self.step_lbl.configure(text=text)

    def set_day(self, day: str, status: str):
        self.days_status[day] = status
        if self.days_tv.exists(day):
            old = self.days_tv.item(day, "values")
            self.days_tv.item(day, values=(day, STATUS_TEXT.get(status, status)) + tuple(old[2:]), tags=(status,))
        else:
            self.days_tv.insert("", "end", iid=day, values=(day, STATUS_TEXT.get(status, status), "", "", "", ""),
                                tags=(status,))
        if status not in ("pending", "running", "new-files"):
            self.fill_day_from_runs(day)

    def fill_day_from_runs(self, day: str):
        """The day's numbers from the newest runs.csv row of this run."""
        for r in reversed(self.read_runs()):
            if r.get("day") == day and r.get("time", "") >= self.run_started[:16]:
                st = r.get("status", "")
                self.days_tv.item(day, values=(day, STATUS_TEXT.get(st, st), r.get("raw_files", ""),
                                               r.get("mpl_files", ""), r.get("rawqc", ""),
                                               r.get("summary", "") or r.get("failed", "")), tags=(st,))
                return

    def clock(self):
        if self.proc is None:
            return
        s = int(time.time() - self.t0)
        self.time_lbl.configure(text=f"Elapsed {s // 3600:d}:{s % 3600 // 60:02d}:{s % 60:02d}")
        self.after(1000, self.clock)

    def finished(self):
        rc = self.proc.returncode if self.proc else None
        self.proc = None
        self.busy_note.grid_remove()
        self.run_btn.configure(state="normal")
        self.dry_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled", fg_color=theme.RED_SOFT, hover_color=theme.RED_SOFT,
                                text_color=theme.RED)
        n = {k: sum(1 for v in self.days_status.values() if v == k) for k in ("ok", "failed", "no-signal", "crashed")}
        s = int(time.time() - self.t0)
        took = f"{s // 60} min {s % 60} s"
        if self.stopped:
            self.step_lbl.configure(text=f"Stopped after {took}")
            self.header.set_badge("Stopped", "red")
            self.status.set("Stopped", "error")
        elif rc not in (0, None):
            self.step_lbl.configure(text=f"Ended with a problem (exit code {rc}) — see the console · {took}")
            self.header.set_badge("Problem", "red")
            self.status.set("Ended with a problem", "error")
        elif self.dry:
            # a real run downloads these first; a day with TR40 raw whose files change runs again
            today = f"{date.today():%Y-%m-%d}"
            for day, k in sorted(self.new_files.items()):
                if day not in self.days_status and self.parse_day(day) in self.marked and (
                        day < today or self.today_var.get()):
                    self.set_day(day, "new-files")
                    self.days_tv.set(day, "summary", f"{k} new file(s) to download first")
            self.set_progress(100, f"Preview done — {sum(self.new_files.values())} file(s) to download · "
                                   f"{len(self.days_status)} day(s) to process · {took}")
            self.header.set_badge("Preview done", "navy")
            self.status.set("Preview done", "ok")
        else:
            bad = n["failed"] + n["crashed"]
            self.set_progress(100, f"Done · {n['ok']} ok · {bad} failed · {n['no-signal']} no laser return · {took}")
            self.header.set_badge("Done" if not bad else "Done with failures", "green" if not bad else "red")
            self.status.set("Done" if not bad else f"{bad} day(s) failed — see the console", "ok" if not bad else "error")
        self.marked = raw_days(self.root_dir, self.inbox)
        self.update_range_note()
        self.load_history()

    def kill(self):
        """Kill the run's whole process tree and clear the lock it held (a killed run cannot)."""
        if self.proc is None:
            return
        self.stopped = True
        pid = self.proc.pid
        kill_tree(pid)
        lock = state_dir(self.cfg) / "run.lock"
        try:
            if lock.exists() and lock.read_text(encoding="utf-8").split()[0] == str(pid):
                lock.unlink()
                self.console.log("(cleared the stopped run's run.lock)")
        except (OSError, IndexError):
            pass

    def stop(self):
        if self.proc is not None and messagebox.askyesno(
                "Stop the run", "Stop this run now?\nThe day being processed runs again next time.",
                parent=self.winfo_toplevel()):
            self.kill()

    def confirm_close(self) -> bool:
        """For the window's close button: True when it may close (asks first while a run is going)."""
        if self.proc is None:
            return True
        if not messagebox.askyesno("Auto run is going", "An auto run is still going.\nStop it and close?",
                                   parent=self.winfo_toplevel()):
            return False
        self.kill()
        return True

    # ---- history / files -----------------------------------------------------------------------
    def read_runs(self) -> List[Dict[str, str]]:
        try:
            with open(state_dir(self.cfg) / "runs.csv", newline="", encoding="utf-8-sig") as fh:
                return list(csv.DictReader(fh))
        except OSError:
            return []

    def load_history(self):
        self.hist_tv.delete(*self.hist_tv.get_children())
        for r in reversed(self.read_runs()[-300:]):
            st = r.get("status", "")
            self.hist_tv.insert("", "end", values=(r.get("time", ""), r.get("day", ""), STATUS_TEXT.get(st, st),
                                                   r.get("raw_files", ""), r.get("mpl_files", ""), r.get("blocks", ""),
                                                   r.get("rawqc", ""), r.get("summary", ""), r.get("failed", "")),
                                tags=(st,))

    def open_path(self, p: Path):
        try:
            os.startfile(str(p))  # type: ignore[attr-defined]
        except OSError as e:
            messagebox.showerror("Could not open", str(e), parent=self.winfo_toplevel())

    def open_readme(self):
        self.open_path(self.root_dir / "README.md")

    def open_log(self):
        logs = sorted((state_dir(self.cfg) / "logs").glob("*/run.log"))
        if logs:
            self.open_path(logs[-1])
        else:
            messagebox.showinfo("No log yet", "Nothing has been run yet.", parent=self.winfo_toplevel())


# ═════════════════════════════════════════════════════════════════════════════
# The stand-alone window (auto_run_gui.bat)
# ═════════════════════════════════════════════════════════════════════════════
class AutoRunApp(ctk.CTk):
    """The Auto run page on its own, for when the main GUI is not needed."""

    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("light")
        self.title("LiDAR Analysis Suite — Auto run")
        self.geometry("1240x820")
        self.minsize(1000, 680)
        self.configure(fg_color=theme.APP_BG)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        sb = ctk.CTkFrame(self, width=200, corner_radius=0, fg_color=theme.SIDEBAR_BG,
                          border_width=1, border_color=theme.BORDER)
        sb.grid(row=0, column=0, sticky="nsw")
        sb.grid_propagate(False)
        sb.grid_columnconfigure(0, weight=1)
        sb.grid_rowconfigure(99, weight=1)
        logo = ctk.CTkFrame(sb, fg_color="transparent")
        logo.grid(row=0, column=0, sticky="ew", padx=20, pady=(20, 8))
        ctk.CTkLabel(logo, text="LiDAR", font=(theme.FONT_FAMILY, 22, "bold"), text_color=theme.ORANGE,
                     anchor="w").grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(logo, text="Analysis Suite", font=(theme.FONT_FAMILY, 11), text_color=theme.TEXT_SECONDARY,
                     anchor="w").grid(row=1, column=0, sticky="w")
        ctk.CTkLabel(sb, text="AUTOMATION", font=(theme.FONT_FAMILY, 10, "bold"), text_color=theme.TEXT_MUTED,
                     anchor="w").grid(row=1, column=0, sticky="ew", padx=24, pady=(20, 8))
        ctk.CTkButton(sb, text="  🤖   Auto run", **theme.nav_item_style(active=True)).grid(
            row=2, column=0, sticky="ew", padx=12, pady=2)
        self.page = AutoRunPage(self, standalone=True)
        self.page.grid(row=0, column=1, sticky="nsew", padx=24, pady=20)
        foot = ctk.CTkFrame(sb, fg_color=theme.CREAM_SOFT, corner_radius=theme.RADIUS_BUTTON)
        foot.grid(row=100, column=0, sticky="ew", padx=12, pady=(8, 16))
        ctk.CTkLabel(foot, text="Results go to", font=theme.F_TINY, text_color=theme.TEXT_MUTED,
                     anchor="w").pack(fill="x", padx=12, pady=(8, 0))
        ctk.CTkLabel(foot, text=self.page.root_dir.name or "(not set)", font=(theme.FONT_FAMILY, 12, "bold"),
                     text_color=theme.TEXT_PRIMARY, anchor="w", wraplength=160, justify="left").pack(
            fill="x", padx=12, pady=(0, 8))
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(50, self.page.on_show)

    def on_close(self):
        if self.page.confirm_close():
            self.destroy()


if __name__ == "__main__":
    AutoRunApp().mainloop()
