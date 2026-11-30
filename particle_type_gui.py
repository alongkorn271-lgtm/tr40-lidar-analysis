"""Particle type: the Mini-MPL particle classes (SigmaMPL) as an RTI — its own sidebar page.

ParticleTypePage is the main GUI's sidebar page "Particle type" (main_v2.py). It reads Mini-MPL .nc
files (netCDF4, never xarray) from a folder — a day folder's mpl/ or any folder holding them, searched
recursively — and draws `particle_type` against time and height, like SigmaMPL's "Particle Types"
tab, with the MPL `pbls` on top.

What the classes mean (from the Mar 2025 – May 2026 MPL year, nights; tools/alt_lab/mpl_layers.py):
SigmaMPL classifies by the volume depolarization ratio alone (thresholds in PC.txt on the MPL PC):
Molecular < 0.01 < Clean < 0.03 < Polluted < 0.10 < Dust/ash/rain, and Cloud where the backscatter is
very strong (R_att > ~100). "Clean" therefore means low-depolarizing (spherical) particles — biomass
smoke included — not clean air. Where co or cross is below SigmaMPL's noise threshold it writes the
depol fill 1e-7 (manual p. 25); those bins are shown as "below noise" (most of the daytime column above
~1 km). MPL file names are UTC; the page works in local time (UTC+7).

Nothing is loaded when the page is built (Auto run builds the whole GUI headless); files are read
only when you press Load, in a worker thread.
"""
from __future__ import annotations

import queue
import re
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog
from typing import Dict, List, Optional

import customtkinter as ctk
import numpy as np
import pandas as pd

import bao_theme as theme
from auto_run_gui import Card, PageHeader, StatusBar, checkbox

MPL_NAME = re.compile(r"MPL_\d+_(\d{12})\.nc$")
UTC_OFFSET_H = 7
DEPOL_FILL_MAX = 1e-6
DEFAULT_NAMES = ["WaterCloud", "MixedCloud", "Ice/dust/ash", "Rain/Dust", "Molecular", "CleanAerosol",
                 "PollutedAerosol", "Undetected"]
# SigmaMPL's eight classes (code = index), colours from the project's categorical palette
CLASS_COLORS = ["#1baf7a", "#e87ba4", "#4a3aa7", "#eda100", "#e9e7e1", "#2a78d6", "#eb6834", "#6f6e69"]
# grouped view
GROUPS = [("Clean aerosol (δv 0.01–0.03)", "#2a78d6"), ("Polluted aerosol (δv 0.03–0.10)", "#eb6834"),
          ("Cloud", "#1baf7a"), ("Dust / ash / rain (δv > 0.10)", "#eda100"), ("Molecular", "#e9e7e1"),
          ("Below noise / undetected", "#6f6e69")]
CODE_TO_GROUP = np.array([2, 2, 3, 3, 4, 0, 1, 5])
VIEWS = ("Grouped (6 classes)", "SigmaMPL (8 classes)")


def scan_folder(folder: Path) -> pd.DataFrame:
    rows = []
    for p in Path(folder).rglob("MPL_*.nc"):
        m = MPL_NAME.search(p.name)
        if m:
            t_utc = pd.Timestamp(m.group(1))
            rows.append((p, t_utc + pd.Timedelta(hours=UTC_OFFSET_H)))
    df = pd.DataFrame(rows, columns=["path", "t_lt"])
    if df.empty:
        return df
    df = df.sort_values("t_lt").reset_index(drop=True)
    df["day"] = df.t_lt.dt.strftime("%Y-%m-%d")
    return df


def read_files(paths: List[Path]) -> Dict[str, object]:
    import netCDF4
    t, pt, dv, pb, names, r = [], [], [], [], None, None
    for p in paths:
        m = MPL_NAME.search(p.name)
        try:
            with netCDF4.Dataset(p) as ds:
                ds.set_auto_mask(False)
                rr = np.asarray(ds["range_nrb"][:], float)
                if r is None:
                    r = rr
                    try:
                        names = [str(x) for x in np.ravel(ds["particle_type_mapping"][:])][:8]
                    except Exception:
                        names = None
                if rr.shape != r.shape:
                    continue
                pt.append(np.asarray(ds["particle_type"][0], np.int16))
                dv.append(np.asarray(ds["depolarization_ratio"][0], np.float32))
                pb.append(float(np.ravel(ds["pbls"][:])[0]))
        except Exception:
            continue
        t.append(pd.Timestamp(m.group(1)) + pd.Timedelta(hours=UTC_OFFSET_H))
    if not t:
        raise ValueError("no readable Mini-MPL .nc files")
    return {"t": pd.DatetimeIndex(t), "r_km": r, "ptype": np.vstack(pt), "depol": np.vstack(dv),
            "pbls": np.array(pb, float), "names": names if names and len(names) == 8 else DEFAULT_NAMES}


def class_image(data: Dict[str, object], grouped: bool, fill_as_noise: bool) -> np.ndarray:
    code = np.clip(np.asarray(data["ptype"], int), 0, 7)
    if fill_as_noise:
        code = np.where(np.asarray(data["depol"]) <= DEPOL_FILL_MAX, 7, code)
    return (CODE_TO_GROUP[code] if grouped else code).astype(float)


def draw(fig, data: Dict[str, object], grouped: bool, hmax_km: float, show_pbls: bool, fill_as_noise: bool,
         title: str) -> Dict[str, float]:
    """Draw the RTI on `fig`; returns the share (%) of each class over the plotted bins."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    import matplotlib.dates as mdates
    fig.clear()
    ax = fig.add_subplot(111)
    img = class_image(data, grouped, fill_as_noise)
    r = np.asarray(data["r_km"])
    keep = (r > 0) & (r <= hmax_km)
    labels = [g[0] for g in GROUPS] if grouped else list(data["names"])
    colors = [g[1] for g in GROUPS] if grouped else CLASS_COLORS
    n = len(colors)
    ax.pcolormesh(data["t"], r[keep], img[:, keep].T, cmap=ListedColormap(colors), vmin=-0.5, vmax=n - 0.5,
                  shading="nearest", rasterized=True)
    if show_pbls:
        pb = np.asarray(data["pbls"])
        ok = np.isfinite(pb) & (pb > 0)
        ax.plot(data["t"][ok], pb[ok], color="#0b0b0b", lw=1.0, alpha=0.85, label="MPL pbls")
    ax.set_ylim(float(r[keep][0]), hmax_km)
    ax.set_ylabel("height (km AGL)")
    ax.set_xlabel("local time (UTC+7)" + (" · black line = MPL pbls" if show_pbls else ""))
    span = data["t"][-1] - data["t"][0]
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M" if span <= pd.Timedelta("1D") else "%d %b %H:%M"))
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(colors, labels)], loc="upper left",
              bbox_to_anchor=(0.0, -0.16), ncol=3 if grouped else 4, frameon=False, fontsize=9)
    fig.tight_layout()
    vals = img[:, keep].ravel()
    return {l: float(np.mean(vals == k) * 100) for k, l in enumerate(labels)}


class ParticleTypePage(ctk.CTkFrame):
    def __init__(self, master, app_state=None):
        super().__init__(master, fg_color="transparent")
        self.app_state = app_state
        self.files = pd.DataFrame()
        self.data: Optional[Dict[str, object]] = None
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        PageHeader(self, "Particle type",
                   "Mini-MPL particle classes (SigmaMPL) against time and height. SigmaMPL types by depolarization "
                   "alone: \"clean\" = low-depolarizing (smoke included), not clean air.").grid(
            row=0, column=0, sticky="ew", pady=(0, theme.SECTION_GAP))

        card = Card(self, "Mini-MPL data", "🗂")
        card.grid(row=1, column=0, sticky="ew", pady=(0, theme.SECTION_GAP))
        b = card.body
        b.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(b, text="Folder", font=theme.F_SMALL, text_color=theme.TEXT_SECONDARY).grid(
            row=0, column=0, sticky="w", padx=(0, 8))
        self.folder_var = tk.StringVar()
        ctk.CTkEntry(b, textvariable=self.folder_var, **theme.input_style()).grid(row=0, column=1, sticky="ew")
        ctk.CTkButton(b, text="Browse…", command=self.browse, width=100, **theme.secondary_button_style(height=34)).grid(
            row=0, column=2, padx=(8, 0))
        ctk.CTkButton(b, text="Find days", command=self.scan, width=100, **theme.secondary_button_style(height=34)).grid(
            row=0, column=3, padx=(8, 0))

        row = ctk.CTkFrame(b, fg_color="transparent")
        row.grid(row=1, column=0, columnspan=4, sticky="ew", pady=(10, 0))
        ctk.CTkLabel(row, text="Day (local)", font=theme.F_SMALL, text_color=theme.TEXT_SECONDARY).pack(side="left")
        self.day_var = tk.StringVar(value="—")
        self.day_menu = ctk.CTkOptionMenu(row, variable=self.day_var, values=["—"], width=150, font=theme.F_SMALL,
                                          fg_color=theme.NAVY_SOFT, button_color=theme.NAVY_SOFT,
                                          text_color=theme.TEXT_PRIMARY)
        self.day_menu.pack(side="left", padx=(6, 16))
        ctk.CTkLabel(row, text="Classes", font=theme.F_SMALL, text_color=theme.TEXT_SECONDARY).pack(side="left")
        self.view_var = tk.StringVar(value=VIEWS[0])
        ctk.CTkOptionMenu(row, variable=self.view_var, values=list(VIEWS), width=190, font=theme.F_SMALL,
                          fg_color=theme.NAVY_SOFT, button_color=theme.NAVY_SOFT, text_color=theme.TEXT_PRIMARY,
                          command=lambda _v: self.redraw()).pack(side="left", padx=(6, 16))
        ctk.CTkLabel(row, text="Top (km)", font=theme.F_SMALL, text_color=theme.TEXT_SECONDARY).pack(side="left")
        self.hmax_var = tk.StringVar(value="6")
        ctk.CTkEntry(row, textvariable=self.hmax_var, width=60, **theme.input_style()).pack(side="left", padx=(6, 16))
        self.pbls_var = tk.BooleanVar(value=True)
        checkbox(row, "MPL pbls line", self.pbls_var).pack(side="left", padx=(0, 12))
        self.fill_var = tk.BooleanVar(value=True)
        checkbox(row, "Depol fill → below noise", self.fill_var).pack(side="left", padx=(0, 12))

        act = ctk.CTkFrame(b, fg_color="transparent")
        act.grid(row=2, column=0, columnspan=4, sticky="ew", pady=(10, 0))
        self.load_btn = ctk.CTkButton(act, text="Load and plot", command=self.load, width=150,
                                      **theme.primary_button_style(height=36))
        self.load_btn.pack(side="left")
        ctk.CTkButton(act, text="Save figure…", command=self.save, width=130,
                      **theme.secondary_button_style(height=36)).pack(side="left", padx=(8, 0))
        self.status = StatusBar(act)
        self.status.pack(side="left", padx=(16, 0))

        plot = Card(self, "Particle types", "🧩")
        plot.grid(row=2, column=0, sticky="nsew")
        plot.body.grid_rowconfigure(0, weight=1)
        self.plot_body = plot.body
        self.fig = None
        self.canvas = None

    # -- helpers -------------------------------------------------------------
    def _ensure_canvas(self):
        if self.canvas is not None:
            return
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        self.fig = Figure(figsize=(11, 4.6), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_body)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        bar = tk.Frame(self.plot_body)
        bar.grid(row=1, column=0, sticky="ew")
        NavigationToolbar2Tk(self.canvas, bar).update()

    def on_show(self):
        if not self.folder_var.get() and self.app_state is not None and getattr(self.app_state, "day_folder", None):
            mpl = Path(self.app_state.day_folder) / "mpl"
            if mpl.is_dir():
                self.folder_var.set(str(mpl))

    def browse(self):
        d = filedialog.askdirectory(title="Folder with Mini-MPL .nc files")
        if d:
            self.folder_var.set(d)
            self.scan()

    def scan(self):
        folder = Path(self.folder_var.get().strip())
        if not folder.is_dir():
            self.status.set("Pick a folder with Mini-MPL .nc files", "error")
            return
        self.files = scan_folder(folder)
        if self.files.empty:
            self.status.set("No MPL_*.nc files found", "error")
            return
        days = list(dict.fromkeys(self.files.day))
        self.day_menu.configure(values=days)
        self.day_var.set(days[-1])
        self.status.set(f"{len(self.files)} files · {len(days)} local day(s)", "ok")

    def load(self):
        if self.files.empty:
            self.scan()
            if self.files.empty:
                return
        day = self.day_var.get()
        paths = list(self.files[self.files.day == day].path)
        if not paths:
            self.status.set("Pick a day", "error")
            return
        self.load_btn.configure(state="disabled")
        self.status.set(f"Reading {len(paths)} files…", "running")
        q: "queue.Queue" = queue.Queue()

        def work():                       # worker thread: no Tk calls here, only the queue
            try:
                q.put(("ok", read_files(paths)))
            except Exception as e:
                q.put(("error", str(e)))

        def poll():                       # main thread
            try:
                kind, val = q.get_nowait()
            except queue.Empty:
                self.after(100, poll)
                return
            self._loaded(val, day) if kind == "ok" else self._failed(val)
        threading.Thread(target=work, daemon=True).start()
        self.after(100, poll)

    def _failed(self, msg: str):
        self.load_btn.configure(state="normal")
        self.status.set(msg, "error")

    def _loaded(self, data: Dict[str, object], day: str):
        self.load_btn.configure(state="normal")
        self.data, self.day = data, day
        self.redraw()

    def redraw(self):
        if self.data is None:
            return
        try:
            hmax = float(self.hmax_var.get())
        except ValueError:
            hmax = 6.0
        self._ensure_canvas()
        grouped = self.view_var.get() == VIEWS[0]
        shares = draw(self.fig, self.data, grouped, hmax, self.pbls_var.get(), self.fill_var.get(),
                      f"Mini-MPL particle type · {self.day} · {len(self.data['t'])} profiles")
        self.canvas.draw_idle()
        top = sorted(shares.items(), key=lambda kv: -kv[1])[:3]
        self.status.set(" · ".join(f"{k.split(' (')[0]} {v:.0f} %" for k, v in top) + f"  (bins to {hmax:g} km)", "ok")

    def save(self):
        if self.fig is None or self.data is None:
            self.status.set("Nothing plotted yet", "error")
            return
        f = filedialog.asksaveasfilename(defaultextension=".png", initialfile=f"particle_type_{self.day}.png",
                                         filetypes=[("PNG", "*.png"), ("PDF", "*.pdf")])
        if f:
            self.fig.savefig(f, dpi=150, bbox_inches="tight", facecolor="white")
            self.status.set(f"Saved {Path(f).name}", "ok")
