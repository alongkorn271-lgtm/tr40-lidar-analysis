"""LiDAR Analysis Suite — Bao Solutions inspired UI (CustomTkinter).

Phase 1: foundation (app shell + sidebar)
Phase 2: Step 1 migrated
Phase 3: Step 2 migrated
Phase 4: Step 3 migrated
Phase 5: Step 4 migrated + configurable save figsize (this commit)
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import threading
import warnings
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import customtkinter as ctk
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import pandas as pd

_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _DIR)

import bao_theme as theme

# Reuse the well-tested data-processing helpers from the legacy main.py.
from main import (
    _s1_collect_actual_files,
    _s1_read_copol,
    _s1_read_pbl_km,
    _infer_interval_minutes,
    _parse_hhmm_text,
    _s3_guess_date,
    _s3_parse_times,
    _s3_map_slots,
    PREF_NRB_SHEET,
    PREF_RMIN_SHEET,
    ENGINE_CANDIDATES,
    # Step 4 helpers
    _r4_first_ts,
    _r4_parse_tcols,
    _r4_nearest,
    _r4_int,
    _r4_float,
    _r4_interp,
    _r4_build_x_labels,
    _r4_detect_interval_min,
    # Step 4 constants
    PROTO_SHEET, MPL_SHEET, ALT_SHEET, LEGACY_ALT_SHEET, DENOISED_SHEET,
    ALT_COL_MPL_CHOICES, ALT_COL_PROTO_CHOICES,
    CMAP_CHOICES, INTERP_CHOICES,
)

# Full MPL product extraction (Step 1 — validation references for TR40).
# mpl_reader has no tkinter dependency, safe to import alongside main.
try:
    from mpl_reader import (read_mpl_products, read_mpl_raw, read_mpl_layers,
                            MPL_PARTICLE_TYPE_MAP, _MPL_PROFILE_COLS,
                            _MPL_WEATHER_COLS, _MPL_HOUSEKEEPING_COLS)
    _HAS_MPL_PRODUCTS = True
except ImportError:
    _HAS_MPL_PRODUCTS = False

# NRB engine (Step 2 backend)
try:
    from nrb_engine import (
        _read_tr40_dat_ascii_array,
        build_single_profile,
        build_daily_profile_from_folder as nrb_build_daily_profile_from_folder,
        collect_actual_timestamps as nrb_collect_actual_timestamps,
        detect_acquisition_layout as nrb_detect_acquisition_layout,
        set_poisson_stderr_mode as _nrb_set_poisson_stderr_mode,
        DEFAULT_MIN_RANGE_M as NRB_MIN_RANGE_M,
    )
    _HAS_NRB = True
except ImportError:
    _HAS_NRB = False
    NRB_MIN_RANGE_M = 150.0

    def _nrb_set_poisson_stderr_mode(mode: str) -> None:  # no-op fallback
        pass

# Validation engine (Step 6 — prototype vs Mini-MPL intercomparison)
try:
    from validation_engine import (
        run_validation as _val_run,
        write_validation_workbook as _val_write,
    )
    _HAS_VALIDATION = True
except ImportError:
    _HAS_VALIDATION = False

# Overlap module (Step 2 — overlap correction)
try:
    from overlap import get_overlap as _get_overlap_array, OverlapHardware
    _HAS_OVERLAP = True
except ImportError:
    _HAS_OVERLAP = False

# Afterpulse module (Step 2 — afterpulse correction)
try:
    from afterpulse import get_afterpulse as _get_afterpulse_array
    _HAS_AFTERPULSE = True
except ImportError:
    _HAS_AFTERPULSE = False

# Fernald/Klett inversion engine (Step 5 — post-NRB aerosol retrieval)
try:
    from fernald_engine import (
        compute_fernald_from_nrb_df as _fernald_run,
        SIGMA_EXT_PRESETS as _SIGMA_PRESETS,
        AOD_META_COLUMNS as _AOD_META,
        SA_DEFAULT_SR as _SA_DEFAULT,
        lidar_ratio_for_month as _sa_for_month,
    )
    _HAS_FERNALD = True
except ImportError:
    _HAS_FERNALD = False
    _SIGMA_PRESETS = {}
    _AOD_META = frozenset({"R_ref_m", "lidar_ratio_aer_sr", "S_a_source", "method"})
    _SA_DEFAULT = 66.0

    def _sa_for_month(month):
        return _SA_DEFAULT

# AERONET AOD comparison (Step 5 — Track 1 validation)
try:
    from aeronet_loader import (
        load_aeronet_lev as _aeronet_load,
        match_aeronet_to_fernald as _aeronet_match,
        summary_stats as _aeronet_stats,
    )
    _HAS_AERONET = True
except ImportError:
    _HAS_AERONET = False

# Depolarization engine (Step 6 — Track 2 cross-pol)
try:
    from depol_engine import (
        build_daily_depol_from_folders as _depol_run,
        pair_co_cross_files as _depol_pair,
        resolve_co_cross_pairs as _depol_resolve,
        classify_aerosol as _depol_classify,
        _glob_lidar_files as _depol_glob,
        DELTA_MOL_532_NARROW, DELTA_MOL_532_BROAD,
        AEROSOL_TYPE_BANDS,
    )
    _HAS_DEPOL = True
except ImportError:
    _HAS_DEPOL = False
    AEROSOL_TYPE_BANDS = []

# ALT denoiser (Step 5 Display — compute "Denoised" on-the-fly from any loaded NRB,
# using the SAME FFT low-pass ALT uses, so Denoised works without an ALT file).
try:
    from pbl_engine import (
        denoise_profile_preserve_shape as _pbl_denoise,
        FC_CYCLES_PER_M as _PBL_FC, FFT_ORDER as _PBL_ORDER, FFT_PAD_FRAC as _PBL_PAD,
    )
    _HAS_PBL_DENOISE = True
except Exception:
    _HAS_PBL_DENOISE = False

# Raw-data quality check (Raw QC step — before any processing)
try:
    import raw_quality_check as _rq
    import raw_quality_sheet as _rqs
    _HAS_RAWQC = True
except Exception:
    _HAS_RAWQC = False

# One folder per local day, <root>/<YYYY-MM-DD>/{raw, mpl, out} (Step 1 builds it),
# and the DCT-04 experiment report that Raw QC writes beside its check sheet
try:
    import day_folder as _dayf
    _HAS_DAYF = True
except Exception:
    _HAS_DAYF = False
try:
    import experiment_log_sheet as _els
    _HAS_ELS = True
except Exception:
    _HAS_ELS = False
# Auto run (fetch + every step, unattended) as its own sidebar page — auto_run_gui.py
try:
    from auto_run_gui import AutoRunPage as _AutoRunPage
    _HAS_AUTORUN = True
except Exception:
    _HAS_AUTORUN = False
# Mini-MPL particle type RTI as its own sidebar page — particle_type_gui.py
try:
    from particle_type_gui import ParticleTypePage as _ParticleTypePage
    _HAS_PTYPE = True
except Exception:
    _HAS_PTYPE = False

# Matplotlib (Step 2 + Step 4 plots)
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib import colors as mcolors, patheffects as mpe
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

# Match the Tk root to the Bao light theme up-front.
ctk.set_appearance_mode("light")
ctk.set_default_color_theme("blue")  # we override colors per-widget anyway


# ═════════════════════════════════════════════════════════════════════════════
# Shared app state (carry over from main.py)
# ═════════════════════════════════════════════════════════════════════════════
class AppState:
    def __init__(self):
        self.step1_output: Optional[str] = None
        self.step2_output: Optional[str] = None
        self.step3_output: Optional[str] = None
        self.depol_output: Optional[str] = None   # Step 6 (Depolarization) workbook
        # Raw QC step: check sheet path, per-file verdict table, and the folder it describes
        self.rawqc_output: Optional[str] = None
        self.rawqc_df: Optional[pd.DataFrame] = None
        self.rawqc_folder: Optional[str] = None
        # The day folder Step 1 set up (<root>/<YYYY-MM-DD> holding raw/ mpl/ out/)
        self.day_folder: Optional[str] = None
        self._cbs: List[Callable] = []

    def register_cb(self, fn: Callable):
        self._cbs.append(fn)

    def _notify(self):
        for fn in self._cbs:
            try:
                fn()
            except Exception:
                pass

    def set_step1(self, p: str):
        self.step1_output = p
        self._notify()

    def set_step2(self, p: str):
        self.step2_output = p
        self._notify()

    def set_step3(self, p: str):
        self.step3_output = p
        self._notify()

    def set_depol(self, p: str):
        self.depol_output = p
        self._notify()

    def set_rawqc(self, p: str, df: pd.DataFrame, folder: str):
        self.rawqc_output, self.rawqc_df, self.rawqc_folder = p, df, folder
        self._notify()

    def set_day_folder(self, p: str):
        self.day_folder = p
        self._notify()


# ═════════════════════════════════════════════════════════════════════════════
# Reusable Bao-style components
# ═════════════════════════════════════════════════════════════════════════════
class Card(ctk.CTkFrame):
    """White rounded card with optional title row-+-++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++----------."""

    def __init__(self, master, title: str = "", icon: str = ""):
        super().__init__(master, **theme.card_style())
        self.grid_columnconfigure(0, weight=1)
        self._row = 0
        if title:
            header = ctk.CTkFrame(self, fg_color="transparent")
            header.grid(row=0, column=0, sticky="ew", padx=theme.CARD_PAD_X, pady=(theme.CARD_PAD_Y, 10))
            header.grid_columnconfigure(1, weight=1)
            if icon:
                ctk.CTkLabel(header, text=icon, font=(theme.FONT_FAMILY, 16)).grid(row=0, column=0, padx=(0, 8))
            ctk.CTkLabel(
                header, text=title, font=theme.F_H2, text_color=theme.TEXT_PRIMARY, anchor="w"
            ).grid(row=0, column=1, sticky="w")
            self._row = 1

        # Body container the caller adds widgets to.
        self.body = ctk.CTkFrame(self, fg_color="transparent")
        self.body.grid(
            row=self._row, column=0, sticky="nsew",
            padx=theme.CARD_PAD_X,
            pady=(0 if title else theme.CARD_PAD_Y, theme.CARD_PAD_Y),
        )
        self.body.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(self._row, weight=1)


class PageHeader(ctk.CTkFrame):
    def __init__(self, master, title: str, subtitle: str = "", badge: Optional[Tuple[str, str]] = None):
        """badge: (text, tone) where tone in {orange, green, red, navy, default}."""
        super().__init__(master, fg_color="transparent")
        self.grid_columnconfigure(0, weight=1)

        row0 = ctk.CTkFrame(self, fg_color="transparent")
        row0.grid(row=0, column=0, sticky="ew")
        row0.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            row0,
            text=title,
            font=(theme.FONT_FAMILY, 26, "bold"),
            text_color=theme.TEXT_PRIMARY,
            anchor="w",
        ).grid(row=0, column=0, sticky="w")

        if badge:
            txt, tone = badge
            ctk.CTkLabel(
                row0,
                text=f"  {txt}  ",
                **theme.chip_style(tone),
            ).grid(row=0, column=1, sticky="e", padx=(8, 0))

        if subtitle:
            ctk.CTkLabel(
                self,
                text=subtitle,
                font=theme.F_SMALL,
                text_color=theme.TEXT_SECONDARY,
                anchor="w",
            ).grid(row=1, column=0, sticky="w", pady=(4, 0))


def _norm_lower_troposphere(r, Z):
    """Each profile (column) of Z ÷ its own max between the profile start and
    depol_engine.NRB_NORM_MAX_RANGE_M (6 km) — how the prototype's NRB_cross_norm is
    normalised — or ÷ the column's own max when r is unknown or the window is empty."""
    try:
        from depol_engine import NRB_NORM_MAX_RANGE_M as top
    except Exception:
        top = 6000.0
    Z = np.asarray(Z, float)
    if r is not None:
        rr = np.asarray(r, float)
        win = (rr >= NRB_MIN_RANGE_M) & (rr <= top)
    else:
        win = np.ones(Z.shape[0], bool)
    out = np.full_like(Z, np.nan)
    for j in range(Z.shape[1]):
        y = Z[:, j]
        w = win & np.isfinite(y)
        mx = np.nanmax(y[w]) if w.any() else (np.nanmax(y) if np.isfinite(y).any() else np.nan)
        if np.isfinite(mx) and mx > 0:
            out[:, j] = y / mx
    return out


def _autowrap(label, margin: int = 6, minimum: int = 120):
    """Wrap a label's text at the width the layout gives it (grid it sticky="ew").
    The <Configure> width is in screen pixels and wraplength in unscaled ones.

    Bound on the label's outer frame: CTkLabel.bind() would also bind its inner canvas
    and tk.Label, whose widths differ, and the two would reset wraplength forever."""
    def on(e):
        try:
            s = ctk.ScalingTracker.get_widget_scaling(label)
        except Exception:
            s = 1.0
        w = max(minimum, int(e.width / s) - margin)
        try:
            if label.cget("wraplength") != w:
                label.configure(wraplength=w)
        except Exception:
            pass
    tk.Misc.bind(label, "<Configure>", on, "+")
    return label


class FieldRow(ctk.CTkFrame):
    """Reusable label+entry row that lays children inline.

    Label auto-wraps to follow the actual row width so long names never get clipped.
    """

    def __init__(self, master, label: str, var: tk.Variable, width: int = 140, hint: str = ""):
        super().__init__(master, fg_color="transparent")
        self.grid_columnconfigure(0, weight=1)
        self._label_text = label
        self.label_widget = ctk.CTkLabel(
            self, text=label, font=theme.F_SMALL, text_color=theme.TEXT_SECONDARY,
            anchor="w", justify="left", wraplength=120,
        )
        self.label_widget.grid(row=0, column=0, sticky="ew")
        self.entry = ctk.CTkEntry(self, textvariable=var, width=width, **theme.input_style())
        self.entry.grid(row=1, column=0, sticky="ew", pady=(2, 0))
        if hint:
            ctk.CTkLabel(
                self, text=hint, font=(theme.FONT_FAMILY, 10), text_color=theme.TEXT_MUTED,
                anchor="w", wraplength=200,
            ).grid(row=2, column=0, sticky="w", pady=(2, 0))

        # Track actual row width and update wraplength reactively
        self.bind("<Configure>", self._on_resize)

    def _on_resize(self, event):
        # Use almost full row width; never less than 80 px so very short labels stay 1 line.
        w = max(80, int(event.width) - 4)
        try:
            if self.label_widget.cget("wraplength") != w:
                self.label_widget.configure(wraplength=w)
        except Exception:
            pass


class ConsoleLog(ctk.CTkFrame):
    """Dark-tinted console log card with a clear button."""

    def __init__(self, master, title: str = "Console Log"):
        super().__init__(master, **theme.card_style())
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=theme.CARD_PAD_X, pady=(theme.CARD_PAD_Y, 8))
        header.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            header, text=title, font=theme.F_H2, text_color=theme.TEXT_PRIMARY, anchor="w"
        ).grid(row=0, column=0, sticky="w")

        ctk.CTkButton(
            header,
            text="Clear",
            command=self.clear,
            **theme.ghost_button_style(),
            width=70,
        ).grid(row=0, column=1, padx=(8, 0))

        # The text widget itself: tk.Text inside a CTk container for control
        text_wrap = ctk.CTkFrame(self, fg_color=theme.CHARCOAL, corner_radius=theme.RADIUS_INPUT)
        text_wrap.grid(row=1, column=0, sticky="nsew", padx=theme.CARD_PAD_X, pady=(0, theme.CARD_PAD_Y))
        text_wrap.grid_columnconfigure(0, weight=1)
        text_wrap.grid_rowconfigure(0, weight=1)

        self.text = tk.Text(
            text_wrap,
            bg=theme.CHARCOAL,
            fg="#E8E5E0",
            insertbackground="#E8E5E0",
            relief="flat",
            borderwidth=0,
            highlightthickness=0,
            font=("Consolas", 10),
            wrap="word",
            state="disabled",
            padx=12,
            pady=10,
        )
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


class StatusBar(ctk.CTkFrame):
    """Inline status indicator: 🟢/🟡/🔴 + message."""

    def __init__(self, master):
        super().__init__(master, fg_color="transparent")
        self.dot = ctk.CTkLabel(self, text="●", font=(theme.FONT_FAMILY, 12), text_color=theme.TEXT_MUTED)
        self.dot.pack(side="left", padx=(0, 6))
        self.label = ctk.CTkLabel(self, text="Ready", font=theme.F_SMALL, text_color=theme.TEXT_SECONDARY)
        self.label.pack(side="left")

    def set(self, msg: str, tone: str = "info"):
        colors = {
            "info": (theme.TEXT_MUTED, theme.TEXT_SECONDARY),
            "running": (theme.ORANGE, theme.ORANGE),
            "ok": (theme.GREEN, theme.GREEN),
            "error": (theme.RED, theme.RED),
        }
        dot, lbl = colors.get(tone, colors["info"])
        self.dot.configure(text_color=dot)
        self.label.configure(text=msg, text_color=lbl)


# ═════════════════════════════════════════════════════════════════════════════
# Sidebar
# ═════════════════════════════════════════════════════════════════════════════
# Display order follows the data-dependency flow:
#   MPL → NRB → Depolarization → ALT → Fernald → Display/Visualize
# (sidebar "Step N" numbers come from list position; page IDs keep their
#  original names internally — only the displayed order/number changes.)
NAV_ITEMS = [
    # Step 2 (NRB Profile) was removed from the workflow — Depolarization now does
    # the same single-channel NRB processing (and publishes step2_output for ALT/
    # Fernald), so it is redundant. The Step2Page class + page id "step2" are kept
    # (unreachable) to avoid touching internal references; only the sidebar order
    # and the displayed "Step N" numbers changed.
    # Raw QC checks the acquisition itself before anything is processed.
    ("step1", "MPL rmin-rmax",       "🌅"),  # 1
    ("rawqc", "Raw QC",              "🩺"),  # 2
    ("step6", "Depolarization",      "🧭"),  # 3
    ("step3", "ALT",                 "📊"),  # 4
    ("step5", "Fernald",             "🔬"),  # 5
    ("step4", "Display / Visualize", "🌈"),  # 6
    ("step7", "Validation",          "✅"),  # 7
]
# Own display page (user, 2026-11-30): the Mini-MPL particle classes as an RTI. Added last so no
# existing step number changes.
if _HAS_PTYPE:
    NAV_ITEMS.append(("ptype", "Particle type", "🧩"))  # 8
# Not a step: it runs all of them for the chosen days (auto_pipeline.py), so it gets its
# own sidebar section instead of a step number.
AUTO_NAV_ITEMS = [
    ("autorun", "Auto run", "🤖"),
]


class Sidebar(ctk.CTkFrame):
    EXPANDED_WIDTH = 240
    COLLAPSED_WIDTH = 72

    def __init__(self, master, on_navigate: Callable[[str], None]):
        super().__init__(
            master,
            width=self.EXPANDED_WIDTH,
            corner_radius=0,
            fg_color=theme.SIDEBAR_BG,
            border_width=1,
            border_color=theme.BORDER,
        )
        self.on_navigate = on_navigate
        self._nav_buttons: Dict[str, ctk.CTkButton] = {}
        self._active: Optional[str] = None
        self.collapsed = False

        # Build full and collapsed text for each nav item
        self._full_text = {
            sid: f"  {icon}   Step {i+1} · {label}"
            for i, (sid, label, icon) in enumerate(NAV_ITEMS)
        }
        self._icon_text = {sid: f" {icon}" for sid, _, icon in NAV_ITEMS}

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(99, weight=1)
        self.grid_propagate(False)  # respect explicit width

        # ── Top bar: logo + collapse toggle ─────────────────────────────────
        top = ctk.CTkFrame(self, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=12, pady=(20, 8))
        top.grid_columnconfigure(0, weight=1)

        self.logo_frame = ctk.CTkFrame(top, fg_color="transparent")
        self.logo_frame.grid(row=0, column=0, sticky="w", padx=(8, 0))
        self.logo_main = ctk.CTkLabel(
            self.logo_frame, text="LiDAR", font=(theme.FONT_FAMILY, 22, "bold"),
            text_color=theme.ORANGE, anchor="w",
        )
        self.logo_main.grid(row=0, column=0, sticky="w")
        self.logo_sub = ctk.CTkLabel(
            self.logo_frame, text="Analysis Suite", font=(theme.FONT_FAMILY, 11),
            text_color=theme.TEXT_SECONDARY, anchor="w",
        )
        self.logo_sub.grid(row=1, column=0, sticky="w")

        # Collapse toggle button (top-right of sidebar)
        self.toggle_btn = ctk.CTkButton(
            top, text="◀", command=self.toggle_collapse,
            width=28, height=28, corner_radius=8,
            fg_color=theme.CREAM_SOFT, hover_color=theme.CREAM,
            text_color=theme.TEXT_SECONDARY, font=(theme.FONT_FAMILY, 12),
        )
        self.toggle_btn.grid(row=0, column=1, sticky="e")

        # ── Section label ─────────────────────────────────────────────────
        self.section_label = ctk.CTkLabel(
            self, text="WORKFLOW", font=(theme.FONT_FAMILY, 10, "bold"),
            text_color=theme.TEXT_MUTED, anchor="w",
        )
        self.section_label.grid(row=1, column=0, sticky="ew", padx=24, pady=(20, 8))

        # ── Nav items ─────────────────────────────────────────────────────
        for i, (step_id, label, icon) in enumerate(NAV_ITEMS):
            btn = ctk.CTkButton(
                self,
                text=self._full_text[step_id],
                command=lambda sid=step_id: self.on_navigate(sid),
                **theme.nav_item_style(active=False),
            )
            btn.grid(row=2 + i, column=0, sticky="ew", padx=12, pady=2)
            self._nav_buttons[step_id] = btn

        # ── Automation section ────────────────────────────────────────────
        n = len(NAV_ITEMS)
        self.section_label2 = ctk.CTkLabel(
            self, text="AUTOMATION", font=(theme.FONT_FAMILY, 10, "bold"),
            text_color=theme.TEXT_MUTED, anchor="w",
        )
        if _HAS_AUTORUN:
            self.section_label2.grid(row=2 + n, column=0, sticky="ew", padx=24, pady=(20, 8))
            for i, (sid, label, icon) in enumerate(AUTO_NAV_ITEMS):
                self._full_text[sid] = f"  {icon}   {label}"
                self._icon_text[sid] = f" {icon}"
                btn = ctk.CTkButton(
                    self, text=self._full_text[sid], command=lambda s=sid: self.on_navigate(s),
                    **theme.nav_item_style(active=False),
                )
                btn.grid(row=3 + n + i, column=0, sticky="ew", padx=12, pady=2)
                self._nav_buttons[sid] = btn

        # ── User profile (bottom) ─────────────────────────────────────────
        self.profile = ctk.CTkFrame(self, fg_color=theme.CREAM_SOFT,
                                    corner_radius=theme.RADIUS_BUTTON, height=56)
        self.profile.grid(row=100, column=0, sticky="ew", padx=12, pady=(8, 16))
        self.profile.grid_columnconfigure(1, weight=1)
        self.profile.grid_propagate(False)

        self.profile_avatar = ctk.CTkLabel(
            self.profile, text="👤", font=(theme.FONT_FAMILY, 18), text_color=theme.ORANGE
        )
        self.profile_avatar.grid(row=0, column=0, padx=(12, 8), pady=12, rowspan=2)
        self.profile_name = ctk.CTkLabel(
            self.profile, text="Researcher", font=theme.F_BODY_B,
            text_color=theme.TEXT_PRIMARY, anchor="w",
        )
        self.profile_name.grid(row=0, column=1, sticky="sw", pady=(8, 0))
        self.profile_sub = ctk.CTkLabel(
            self.profile, text="TR40 LiDAR", font=(theme.FONT_FAMILY, 10),
            text_color=theme.TEXT_SECONDARY, anchor="w",
        )
        self.profile_sub.grid(row=1, column=1, sticky="nw", pady=(0, 8))

    def set_active(self, step_id: str):
        if self._active == step_id:
            return
        if self._active and self._active in self._nav_buttons:
            self._nav_buttons[self._active].configure(**theme.nav_item_style(active=False))
            self._refresh_nav_text(self._active)
        if step_id in self._nav_buttons:
            self._nav_buttons[step_id].configure(**theme.nav_item_style(active=True))
            self._refresh_nav_text(step_id)
        self._active = step_id

    def _refresh_nav_text(self, sid: str):
        text = self._icon_text[sid] if self.collapsed else self._full_text[sid]
        self._nav_buttons[sid].configure(text=text)

    def toggle_collapse(self):
        self.collapsed = not self.collapsed
        new_width = self.COLLAPSED_WIDTH if self.collapsed else self.EXPANDED_WIDTH
        self.configure(width=new_width)
        self.toggle_btn.configure(text="▶" if self.collapsed else "◀")

        # Update nav labels
        for sid in self._nav_buttons:
            self._refresh_nav_text(sid)

        # Hide/show logo subtitle, section label, profile labels
        if self.collapsed:
            self.logo_sub.grid_remove()
            self.section_label.grid_remove()
            self.section_label2.grid_remove()
            self.profile_name.grid_remove()
            self.profile_sub.grid_remove()
            self.logo_main.configure(text="L")
        else:
            self.logo_sub.grid()
            self.section_label.grid()
            if _HAS_AUTORUN:
                self.section_label2.grid()
            self.profile_name.grid()
            self.profile_sub.grid()
            self.logo_main.configure(text="LiDAR")


# ═════════════════════════════════════════════════════════════════════════════
# Step 1 Page  –  MPL → rmin-rmax Builder
# ═════════════════════════════════════════════════════════════════════════════
class Step1Page(ctk.CTkFrame):
    def __init__(self, master, app_state: AppState):
        super().__init__(master, fg_color="transparent")
        self.app_state = app_state

        # State variables
        self.folder = tk.StringVar()
        self.date = tk.StringVar()
        self.start_time = tk.StringVar(value="")
        self.delta_m = tk.IntVar(value=300)
        self.out_path = tk.StringVar()
        self.progress = tk.DoubleVar(value=0.0)
        self.rti_channel = tk.StringVar(value="NRB co (parallel)")
        self._copol_df: Optional[pd.DataFrame] = None
        self._crosspol_norm_df: Optional[pd.DataFrame] = None
        self._rti_cbar = None
        # Day folder: <root>/<YYYY-MM-DD>/{raw, mpl, out}, built before the run
        self.organize = tk.BooleanVar(value=_HAS_DAYF)
        self.day_root = tk.StringVar()
        self.raw_src = tk.StringVar()
        self.org_mode = tk.StringVar(value="Copy")
        self._auto_root = ""   # last root / output filled in by the page, so a hand-set one is kept
        self._auto_out = ""
        for v in (self.date, self.day_root, self.organize):
            v.trace_add("write", lambda *_: self._refresh_auto_out())

        # Layout
        self.grid_columnconfigure(0, weight=2)
        self.grid_columnconfigure(1, weight=3)
        self.grid_rowconfigure(1, weight=1)

        # Header
        header = PageHeader(
            self,
            title="Step 1 · MPL → rmin-rmax Builder",
            subtitle="Actual-files mode · uses real timestamps from filenames",
            badge=("Workflow start", "orange"),
        )
        header.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 16))

        # ── Left column (form) ─────────────────────────────────────────────
        # scrollable: with the day-folder card the form is taller than a small window
        left = ctk.CTkScrollableFrame(self, fg_color="transparent")
        left.grid(row=1, column=0, sticky="nsew", padx=(0, 10))
        left.grid_columnconfigure(0, weight=1)

        self._build_input_card(left).grid(row=0, column=0, sticky="ew", pady=(0, 12), padx=(0, 6))
        self._build_day_card(left).grid(row=1, column=0, sticky="ew", pady=(0, 12), padx=(0, 6))
        self._build_param_card(left).grid(row=2, column=0, sticky="ew", pady=(0, 12), padx=(0, 6))
        self._build_output_card(left).grid(row=3, column=0, sticky="ew", pady=(0, 12), padx=(0, 6))
        self._build_run_card(left).grid(row=4, column=0, sticky="ew", padx=(0, 6))

        # ── Right column (console) ─────────────────────────────────────────
        right = ctk.CTkFrame(self, fg_color="transparent")
        right.grid(row=1, column=1, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(0, weight=3)   # RTI plot
        right.grid_rowconfigure(1, weight=1)   # console

        self._build_rti_card(right).grid(row=0, column=0, sticky="nsew", pady=(0, 8))

        self.console = ConsoleLog(right, title="Console Log")
        self.console.grid(row=1, column=0, sticky="nsew", pady=(0, 8))

        self.status = StatusBar(right)
        self.status.grid(row=2, column=0, sticky="ew", pady=(4, 0))

    # ── Card builders ──────────────────────────────────────────────────────
    def _build_input_card(self, parent) -> Card:
        card = Card(parent, title="Input Folder", icon="📁")
        body = card.body

        ctk.CTkLabel(
            body, text="Folder with the Mini-MPL files (.nc or CSV)",
            font=theme.F_SMALL, text_color=theme.TEXT_SECONDARY, anchor="w",
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 4))

        ctk.CTkEntry(body, textvariable=self.folder, **theme.input_style()).grid(
            row=1, column=0, sticky="ew", padx=(0, 8)
        )
        ctk.CTkButton(
            body, text="Browse…", command=self.pick_folder, width=100,
            **theme.secondary_button_style(),
        ).grid(row=1, column=1)
        body.grid_columnconfigure(0, weight=1)

        _autowrap(ctk.CTkLabel(
            body, text="Filenames must contain YYYYMMDDHHMM (12 digits) · .nc names are UTC, local = UTC+7",
            font=(theme.FONT_FAMILY, 10), text_color=theme.TEXT_MUTED, anchor="w", justify="left",
        )).grid(row=2, column=0, columnspan=2, sticky="ew", pady=(6, 0))

        return card

    def _build_day_card(self, parent) -> Card:
        """Where the day's data and products go: <root>/<YYYY-MM-DD>/raw · mpl · out."""
        card = Card(parent, title="Day folder", icon="🗂️")
        body = card.body
        body.grid_columnconfigure(0, weight=1)

        ctk.CTkCheckBox(
            body, text="Organize into a day folder (raw · mpl · out)",
            variable=self.organize, command=self._on_organize_toggle,
            font=theme.F_SMALL, text_color=theme.TEXT_PRIMARY,
            fg_color=theme.ORANGE, hover_color=theme.ORANGE_HOVER,
            border_color=theme.BORDER, checkmark_color="#fff",
            corner_radius=4, border_width=2,
            state="normal" if _HAS_DAYF else "disabled",
        ).grid(row=0, column=0, columnspan=2, sticky="w")

        rows = [("Root — the folder that holds the day folders", self.day_root, self.pick_root),
                ("Licel raw folder to sort into raw/ (optional)", self.raw_src, self.pick_raw_src)]
        for k, (label, var, cmd) in enumerate(rows):
            _autowrap(ctk.CTkLabel(body, text=label, font=theme.F_SMALL, text_color=theme.TEXT_SECONDARY,
                                   anchor="w", justify="left")).grid(
                row=1 + 2 * k, column=0, columnspan=2, sticky="ew", pady=(8, 2))
            ctk.CTkEntry(body, textvariable=var, **theme.input_style()).grid(
                row=2 + 2 * k, column=0, sticky="ew", padx=(0, 8))
            ctk.CTkButton(body, text="Browse…", command=cmd, width=100,
                          **theme.secondary_button_style()).grid(row=2 + 2 * k, column=1)

        mode = ctk.CTkFrame(body, fg_color="transparent")
        mode.grid(row=5, column=0, columnspan=2, sticky="w", pady=(8, 0))
        ctk.CTkLabel(mode, text="Files:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).pack(side="left", padx=(0, 6))
        ctk.CTkSegmentedButton(
            mode, values=["Copy", "Move"], variable=self.org_mode, font=theme.F_SMALL,
            selected_color=theme.ORANGE, selected_hover_color=theme.ORANGE_HOVER,
        ).pack(side="left")
        _autowrap(ctk.CTkLabel(
            body,
            text=("<root>/<YYYY-MM-DD>/raw · mpl · out. Every file goes to the folder of its own local "
                  "date — one UTC folder of MPL files fills two days (00:00–06:55 lands in the next "
                  "day's mpl/). Files already in place are skipped and nothing is overwritten; each copy "
                  "or move is logged in <root>/_manifest-organize.csv. Move applies to the Mini-MPL files "
                  "only: Licel raw files are always copied, so the originals stay. "
                  "The output below goes to <day>/out/."),
            font=(theme.FONT_FAMILY, 10), text_color=theme.TEXT_MUTED, anchor="w", justify="left",
        )).grid(row=6, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        return card

    def _build_param_card(self, parent) -> Card:
        card = Card(parent, title="Filter & Parameters", icon="⚙️")
        body = card.body
        body.grid_columnconfigure(0, weight=1)
        body.grid_columnconfigure(1, weight=1)
        body.grid_columnconfigure(2, weight=1)

        FieldRow(body, "Date (YYYY-MM-DD)", self.date).grid(row=0, column=0, sticky="ew", padx=(0, 8))
        FieldRow(body, "Start time (HH:MM)", self.start_time).grid(row=0, column=1, sticky="ew", padx=4)
        FieldRow(body, "± Delta (m)", self.delta_m).grid(row=0, column=2, sticky="ew", padx=(8, 0))

        ctk.CTkLabel(
            body,
            text="Mode A: actual files only · no fixed 48 slots · files before Start time are excluded.",
            font=(theme.FONT_FAMILY, 10), text_color=theme.TEXT_MUTED, anchor="w", justify="left",
            wraplength=420,
        ).grid(row=1, column=0, columnspan=3, sticky="w", pady=(10, 0))

        return card

    def _build_output_card(self, parent) -> Card:
        card = Card(parent, title="Output Excel", icon="💾")
        body = card.body
        body.grid_columnconfigure(0, weight=1)

        ctk.CTkEntry(body, textvariable=self.out_path, **theme.input_style()).grid(
            row=0, column=0, sticky="ew", padx=(0, 8)
        )
        ctk.CTkButton(
            body, text="Save As…", command=self.pick_output, width=100,
            **theme.secondary_button_style(),
        ).grid(row=0, column=1)
        return card

    def _build_run_card(self, parent) -> Card:
        card = Card(parent)
        body = card.body
        body.grid_columnconfigure(1, weight=1)

        self.run_btn = ctk.CTkButton(
            body,
            text="▶  Run Build rmin-rmax",
            command=self.run,
            **theme.primary_button_style(),
            width=220,
        )
        self.run_btn.grid(row=0, column=0, sticky="w")

        self.pb = ctk.CTkProgressBar(
            body, variable=self.progress, progress_color=theme.ORANGE,
            fg_color=theme.LIGHT_GRAY, height=8, corner_radius=4,
        )
        self.pb.set(0)
        self.pb.grid(row=0, column=1, sticky="ew", padx=(16, 0))

        return card

    def _build_rti_card(self, parent) -> Card:
        card = Card(parent, title="MPL NRB · RTI Plot", icon="🗺️")
        body = card.body
        body.grid_columnconfigure(0, weight=1)
        body.grid_rowconfigure(1, weight=1)

        ctrl = ctk.CTkFrame(body, fg_color="transparent")
        ctrl.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        ctk.CTkLabel(ctrl, text="Channel:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).pack(side="left")
        self._rti_menu = ctk.CTkOptionMenu(
            ctrl, variable=self.rti_channel,
            values=["NRB co (parallel)", "NRB cross (perpendicular)"],
            command=lambda _v: self.refresh_rti(),
            fg_color=theme.CARD_BG, button_color=theme.CARD_BG, button_hover_color=theme.CREAM_SOFT,
            text_color=theme.TEXT_PRIMARY, dropdown_fg_color=theme.CARD_BG,
            dropdown_text_color=theme.TEXT_PRIMARY, dropdown_hover_color=theme.CREAM,
            corner_radius=theme.RADIUS_INPUT, height=32, font=theme.F_BODY, width=220,
        )
        self._rti_menu.pack(side="left", padx=(6, 12))
        ctk.CTkButton(ctrl, text="Refresh", command=self.refresh_rti,
                      **theme.primary_button_style(width=90, height=32)).pack(side="left", padx=(0, 6))
        ctk.CTkButton(ctrl, text="PNG", command=self.save_rti_png,
                      **theme.ghost_button_style(width=60, height=32)).pack(side="left")

        canvas_wrap = ctk.CTkFrame(body, fg_color=theme.CARD_BG, corner_radius=theme.RADIUS_INPUT,
                                   border_width=1, border_color=theme.BORDER)
        canvas_wrap.grid(row=1, column=0, sticky="nsew")
        canvas_wrap.grid_columnconfigure(0, weight=1)
        canvas_wrap.grid_rowconfigure(0, weight=1)
        self.fig1 = plt.Figure(figsize=(6.5, 4.2), dpi=100, facecolor=theme.CARD_BG)
        self.ax1 = self.fig1.add_subplot(111)
        self.ax1.set_title("Run Step 1 to see the MPL NRB RTI")
        self.ax1.grid(True, alpha=0.3)
        self.canvas1 = FigureCanvasTkAgg(self.fig1, master=canvas_wrap)
        self.canvas1.get_tk_widget().grid(row=0, column=0, sticky="nsew", padx=4, pady=4)
        return card

    def refresh_rti(self):
        ch = self.rti_channel.get()
        df = self._copol_df if ch.startswith("NRB co") else self._crosspol_norm_df
        # Rebuild the whole figure each refresh. Re-using self.ax1 + adding a fresh
        # colorbar every time made the axes shrink on each refresh: colorbar(ax=ax1)
        # steals width from ax1, and .remove() does NOT restore that width, so the
        # plot got progressively smaller. Clearing the figure resets the layout.
        self.fig1.clear()
        self.ax1 = self.fig1.add_subplot(111)
        self._rti_cbar = None
        if df is None or df.shape[1] < 2:
            self.ax1.set_title("No data — run Step 1 first")
            self.ax1.grid(True, alpha=0.3)
            self.fig1.tight_layout(); self.canvas1.draw_idle(); return
        r = df["Range(m)"].to_numpy(float)
        cols = [c for c in df.columns if c != "Range(m)"]
        Z = df[cols].to_numpy(float)          # (nR, nT)
        m = np.isfinite(r)
        x = np.arange(len(cols))
        try:
            mesh = self.ax1.pcolormesh(x, r[m], Z[m, :], cmap="jet",
                                       vmin=0, vmax=1, shading="nearest")
        except Exception as e:
            self.ax1.set_title(f"Plot error: {e}"); self.canvas1.draw_idle(); return
        self._rti_cbar = self.fig1.colorbar(mesh, ax=self.ax1, pad=0.02)
        self._rti_cbar.set_label("Normalized NRB (a.u.)")
        step = max(1, len(cols) // 8)
        self.ax1.set_xticks(x[::step])
        self.ax1.set_xticklabels([cols[i] for i in range(0, len(cols), step)])
        self.ax1.set_xlabel("Time (Local)")
        self.ax1.set_ylabel("Height (m)")
        top = float(np.nanmax(r[m])) if m.any() else 8000.0
        self.ax1.set_ylim(0, min(top, 8000.0))
        self.ax1.set_title(f"MPL {ch} · RTI")
        self.fig1.tight_layout()
        self.canvas1.draw_idle()

    def save_rti_png(self):
        out = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")])
        if out:
            self.fig1.savefig(out, dpi=150, bbox_inches="tight")
            self._log(f"Saved PNG: {out}")

    # ── Actions ────────────────────────────────────────────────────────────
    def _safe(self, fn, *a, **kw):
        self.after(0, lambda: fn(*a, **kw))

    def _log(self, msg: str):
        self.console.log(msg)

    def pick_folder(self):
        p = filedialog.askdirectory(title="Select the Mini-MPL folder")
        if p:
            self._on_folder_picked(p)

    def _on_folder_picked(self, p: str):
        self.folder.set(p)
        self._log(f"Folder: {p}")
        if _HAS_DAYF:
            # one UTC folder of MPL files spans two local days: say so, and preset the
            # Date to the day most of the files belong to (the user can still change it)
            days = _dayf.local_dates(p, "mpl")
            if days:
                self._log("Local dates in this folder: "
                          + ", ".join(f"{d} ({n} files)" for d, n in days.items()))
                if not self.date.get().strip():
                    best = max(days, key=lambda d: (days[d], d))
                    self.date.set(best)
                    self._log(f"Date set to {best} — change it to process another day")
            if not self.day_root.get().strip() or self.day_root.get().strip() == self._auto_root:
                self._auto_root = str(_dayf.infer_root(p))
                self.day_root.set(self._auto_root)
        self._refresh_auto_out()
        if self.out_path.get():
            self._log(f"Output: {self.out_path.get()}")

    def pick_root(self):
        p = filedialog.askdirectory(title="Folder that holds the day folders (YYYY-MM-DD)")
        if p:
            self.day_root.set(p)

    def pick_raw_src(self):
        p = filedialog.askdirectory(title="Licel raw folder to sort into the day folders")
        if p:
            self.raw_src.set(p)

    def _on_organize_toggle(self):
        self._refresh_auto_out()

    def _set_auto_out(self, p: str):
        self.out_path.set(p)
        self._auto_out = p

    def _refresh_auto_out(self):
        """Keep the output path on its default (<day>/out/MPL-<date>.xlsx, or
        <folder>/rmin-rmax.xlsx without a day folder) until the user picks one."""
        cur = self.out_path.get().strip()
        if cur and cur != self._auto_out:
            return
        new = ""
        day, root = self.date.get().strip(), self.day_root.get().strip()
        if self.organize.get() and _HAS_DAYF:
            if root and _dayf.DAY_RE.match(day):
                new = str(Path(root) / day / "out" / f"MPL-{day}.xlsx")
        elif self.folder.get().strip():
            new = str(Path(self.folder.get().strip()) / "rmin-rmax.xlsx")
        self._set_auto_out(new)

    def pick_output(self):
        out = filedialog.asksaveasfilename(
            title="Save rmin-rmax as", defaultextension=".xlsx",
            filetypes=[("Excel files", "*.xlsx")],
        )
        if out:
            self.out_path.set(out)
            self._log(f"Output: {out}")

    def _organize_day(self, src: Path, root: Path, date_text: str, raw_src: str, mode: str) -> Path:
        """Sort the MPL files of *src* (and the Licel files of *raw_src*) into
        <root>/<local date>/mpl|raw and return the day folder of the date to process."""
        target_date, _ = _s1_collect_actual_files(src, date_text, "")   # the Date, or the only date
        day = target_date.strftime("%Y-%m-%d")
        dayd = _dayf.ensure_day(root, day)
        self._safe(self._log, f"Day folder: {dayd}  ({mode} · files already in place are skipped)")
        jobs = [("MPL", "mpl", src)] + ([("raw", "raw", Path(raw_src))] if raw_src else [])
        for what, kind, folder in jobs:
            kmode = "copy" if kind == "raw" else mode      # the instrument's raw files are never moved
            counts = _dayf.apply(_dayf.plan(folder, root, kind), root, mode=kmode,
                                 log=lambda m: self._safe(self._log, m))
            if not counts:
                self._safe(self._log, f"   {what}: no {what} files in {folder}")
            elif kind == "raw" and mode == "move":
                self._safe(self._log, "   raw: copied, not moved — the original raw files stay in the source")
            for d, c in counts.items():
                self._safe(self._log, f"   {what} → {d}/{kind}: {c['new']} new, {c['same']} already there"
                           + (f" ({c['dup']} identical copies left in the source)"
                              if kmode == "move" and c.get("dup") else "")
                           + (f", {c['conflict']} left alone (a different file has that name)"
                              if c["conflict"] else "") + ("" if d == day else "  (another day)"))
        return dayd

    def run(self):
        folder = self.folder.get().strip()
        out_path = self.out_path.get().strip()
        organize = bool(self.organize.get()) and _HAS_DAYF
        root = self.day_root.get().strip()
        raw_src = self.raw_src.get().strip()
        mode = "move" if self.org_mode.get() == "Move" else "copy"
        if not folder or not os.path.isdir(folder):
            messagebox.showerror("Error", "Please choose a valid folder.")
            return
        if organize and not root:
            messagebox.showerror("Error", "Choose the root folder that holds the day folders.")
            return
        if organize and raw_src and not os.path.isdir(raw_src):
            messagebox.showerror("Error", "The Licel raw folder does not exist.")
            return
        if not organize and not out_path:
            messagebox.showerror("Error", "Please choose an output path.")
            return
        # an output the page filled in follows the day; one the user chose stays
        auto_out = organize and (not out_path or out_path == self._auto_out)
        try:
            float(self.delta_m.get())
            _parse_hhmm_text(self.start_time.get(), field_name="Start time")
        except Exception as e:
            messagebox.showerror("Error", str(e))
            return

        self.run_btn.configure(state="disabled")
        self.progress.set(0.0)
        self.pb.set(0.0)
        self.status.set("Running…", "running")
        self._log("=== START ===")

        delta = float(self.delta_m.get())

        def worker():
            nonlocal out_path
            try:
                work = Path(folder)
                if organize:
                    dayd = self._organize_day(work, Path(root), self.date.get().strip(), raw_src, mode)
                    work = dayd / "mpl"
                    if auto_out:
                        out_path = str(dayd / "out" / f"MPL-{dayd.name}.xlsx")
                        self._safe(self._set_auto_out, out_path)
                    self._safe(self.app_state.set_day_folder, str(dayd))
                elif _HAS_DAYF and _dayf.day_of(work) is not None:
                    self._safe(self.app_state.set_day_folder, str(_dayf.day_of(work)))
                target_date, ordered = _s1_collect_actual_files(
                    work, self.date.get().strip(), self.start_time.get().strip(),
                )
                stamps = [ts for ts, _ in ordered]
                interval_min = _infer_interval_minutes(stamps)
                self._safe(self._log, f"Using date: {target_date.strftime('%Y-%m-%d')}")
                if self.start_time.get().strip():
                    self._safe(self._log, f"Start time filter: {self.start_time.get().strip()}")
                self._safe(self._log, f"Profiles used: {len(ordered)}")
                if interval_min is not None:
                    self._safe(self._log, f"Inferred interval: {interval_min:g} min")

                rows = []
                copol_cols: Dict[pd.Timestamp, np.ndarray] = {}
                # MPL reference products (raw) collected per time for validation
                mpl_cols: Dict[str, Dict[pd.Timestamp, np.ndarray]] = (
                    {c: {} for c in _MPL_PROFILE_COLS} if _HAS_MPL_PRODUCTS else {})
                mpl_range_master = None
                # RAW co/cross counts live on the range_raw grid (separate)
                mpl_raw_par: Dict[pd.Timestamp, np.ndarray] = {}
                mpl_raw_perp: Dict[pd.Timestamp, np.ndarray] = {}
                mpl_raw_range = None
                range_m_master = None
                # Per-cloud rows (one row per detected cloud, long format)
                cloud_rows: List[dict] = []
                copol_n = 498
                total = len(ordered)

                for i, (ts, f) in enumerate(ordered, 1):
                    src = f.name
                    try:
                        rng_m, cop = _s1_read_copol(f, 0, copol_n)
                        if range_m_master is None and np.isfinite(rng_m).any():
                            range_m_master = rng_m
                        copol_cols[ts] = cop
                    except Exception as e:
                        self._safe(self._log, f"   [WARN] copol: {e}")
                        copol_cols[ts] = np.full((copol_n,), np.nan)

                    # Pull all MPL reference products (cross NRB, depol, ext, mass,
                    # type, SNR) plus the per-profile weather / housekeeping scalars.
                    mpl_aod = mpl_lr = np.nan
                    mpl_scalars: Dict[str, float] = {}
                    layers: Dict[str, object] = {}
                    if _HAS_MPL_PRODUCTS:
                        try:
                            prod = read_mpl_products(f, 0, copol_n)
                            if mpl_range_master is None and np.isfinite(prod["range_m"]).any():
                                mpl_range_master = prod["range_m"]
                            for c in _MPL_PROFILE_COLS:
                                mpl_cols[c][ts] = np.asarray(prod[c], float)
                            mpl_aod = float(prod.get("aod", np.nan))
                            mpl_lr = float(prod.get("lidar_ratio", np.nan))
                            for c in (*_MPL_WEATHER_COLS, *_MPL_HOUSEKEEPING_COLS):
                                mpl_scalars[c] = float(prod.get(c, np.nan))
                            # .nc products already carry the layer geometry from
                            # the same open handle; only re-open when they don't.
                            layers = ({k: prod[k] for k in
                                       ("pbl_km", "cloud_base_km", "cloud_top_km", "n_clouds")}
                                      if "cloud_base_km" in prod else {})
                        except Exception as e:
                            self._safe(self._log, f"   [WARN] MPL products: {e}")
                        try:
                            if not layers:
                                layers = read_mpl_layers(f)
                            for k, (cb, ctop) in enumerate(zip(
                                    np.asarray(layers.get("cloud_base_km", [])),
                                    np.asarray(layers.get("cloud_top_km", []))), 1):
                                cloud_rows.append({
                                    "Time": ts, "cloud_index": k,
                                    "base_m": float(cb) * 1000.0,
                                    "top_m": float(ctop) * 1000.0,
                                    "thickness_m": (float(ctop) - float(cb)) * 1000.0,
                                })
                        except Exception as e:
                            self._safe(self._log, f"   [WARN] MPL layers: {e}")
                        try:
                            raw = read_mpl_raw(f, 0, copol_n)
                            if mpl_raw_range is None and np.isfinite(raw["range_m"]).any():
                                mpl_raw_range = np.asarray(raw["range_m"], float)
                            mpl_raw_par[ts] = np.asarray(raw["copol_raw"], float)
                            mpl_raw_perp[ts] = np.asarray(raw["crosspol_raw"], float)
                        except Exception as e:
                            self._safe(self._log, f"   [WARN] MPL raw: {e}")

                    pbl_km = _s1_read_pbl_km(f)
                    if np.isfinite(pbl_km):
                        pbl_m = float(pbl_km) * 1000.0
                        rmin = max(0.0, pbl_m - delta)
                        rmax = pbl_m + delta
                        status = "ok"
                        self._safe(
                            self._log,
                            f"[{i:02d}/{total}] {ts.strftime('%H:%M')} <- {src}  PBL={pbl_m:.1f} m",
                        )
                    else:
                        pbl_m = rmin = rmax = np.nan
                        status = "read_fail"
                        self._safe(
                            self._log,
                            f"[{i:02d}/{total}] {ts.strftime('%H:%M')} <- {src}  PBL=NaN",
                        )

                    row = {
                        "Time": ts,
                        "PBL from MPL (m)": pbl_m,
                        "rmin": rmin,
                        "rmax": rmax,
                        "Status": status,
                        "Source file": src,
                    }
                    if _HAS_MPL_PRODUCTS:
                        row["MPL_aod"] = mpl_aod
                        row["MPL_lidar_ratio"] = mpl_lr
                        # Extra PBL candidates beyond the primary one.
                        pbl_all = np.asarray(layers.get("pbl_km", []), float)
                        pbl_all = pbl_all[np.isfinite(pbl_all)]
                        row["PBL candidates"] = int(pbl_all.size)
                        for k, v in enumerate(pbl_all[1:4], 2):
                            row[f"PBL{k} (m)"] = float(v) * 1000.0
                        # Cloud geometry (lowest cloud + how many were found).
                        cb = np.asarray(layers.get("cloud_base_km", []), float)
                        ct = np.asarray(layers.get("cloud_top_km", []), float)
                        row["N clouds"] = int(layers.get("n_clouds", 0) or 0)
                        row["Cloud1 base (m)"] = float(cb[0]) * 1000.0 if cb.size else np.nan
                        row["Cloud1 top (m)"] = float(ct[0]) * 1000.0 if ct.size else np.nan
                        # Weather + housekeeping (sentinel fills already NaN).
                        for c in (*_MPL_WEATHER_COLS, *_MPL_HOUSEKEEPING_COLS):
                            row[c] = mpl_scalars.get(c, np.nan)
                    rows.append(row)
                    self._safe(self.progress.set, 100.0 * i / total)
                    self._safe(self.pb.set, i / total)

                df = pd.DataFrame(rows)
                if range_m_master is None:
                    range_m_master = np.full((copol_n,), np.nan)
                copol_df = pd.DataFrame({"Range(m)": range_m_master})
                for ts in stamps:
                    copol_df[ts.strftime("%H:%M")] = copol_cols.get(ts, np.full((copol_n,), np.nan))

                # MPL reference product sheets (raw values, range × time)
                ref_r = (mpl_range_master if mpl_range_master is not None
                         else range_m_master)
                sheet_name_map = {
                    "copol_nrb":              "MPL_copol_nrb",
                    "crosspol_nrb":           "MPL_crosspol_nrb",
                    "depolarization_ratio":   "MPL_depol",
                    "extinction_coefficient": "MPL_extinction",
                    "mass_concentration":     "MPL_mass",
                    "particle_type":          "MPL_particle_type",
                    "copol_snr":              "MPL_copol_snr",
                    "crosspol_snr":           "MPL_crosspol_snr",
                }
                mpl_dfs: Dict[str, pd.DataFrame] = {}
                if _HAS_MPL_PRODUCTS and mpl_range_master is not None:
                    for col, sheet in sheet_name_map.items():
                        d = pd.DataFrame({"Range(m)": ref_r})
                        for ts in stamps:
                            d[ts.strftime("%H:%M")] = mpl_cols.get(col, {}).get(
                                ts, np.full(len(ref_r), np.nan))
                        mpl_dfs[sheet] = d

                # Normalised cross-pol NRB (each column ÷ its own max, 0-1) — the
                # symmetric partner of copol_nrb_norm so the workbook has both.
                crosspol_norm_df = None
                if _HAS_MPL_PRODUCTS and mpl_range_master is not None and "crosspol_nrb" in mpl_cols:
                    crosspol_norm_df = pd.DataFrame({"Range(m)": ref_r})
                    for ts in stamps:
                        col = np.asarray(mpl_cols.get("crosspol_nrb", {}).get(
                            ts, np.full(len(ref_r), np.nan)), float)
                        mx = np.nanmax(col) if np.isfinite(col).any() else np.nan
                        crosspol_norm_df[ts.strftime("%H:%M")] = (
                            col / mx if (np.isfinite(mx) and mx != 0)
                            else np.full(len(ref_r), np.nan))

                # RAW co/cross counts, resampled from the range_raw grid onto ref_r
                # so all MPL sheets share one grid (for Step 6 profile figures).
                raw_par_df = raw_perp_df = None
                if _HAS_MPL_PRODUCTS and mpl_raw_range is not None:
                    def _raw_df(store):
                        d = pd.DataFrame({"Range(m)": ref_r})
                        for ts in stamps:
                            col = store.get(ts)
                            d[ts.strftime("%H:%M")] = (
                                np.interp(ref_r, mpl_raw_range, np.asarray(col, float),
                                          left=np.nan, right=np.nan)
                                if col is not None else np.full(len(ref_r), np.nan))
                        return d
                    raw_par_df = _raw_df(mpl_raw_par)
                    raw_perp_df = _raw_df(mpl_raw_perp)

                outp = Path(out_path)
                outp.parent.mkdir(parents=True, exist_ok=True)
                with pd.ExcelWriter(outp, engine="openpyxl") as xw:
                    df.to_excel(xw, index=False, sheet_name="rmin-rmax")
                    copol_df.to_excel(xw, index=False, sheet_name="copol_nrb_norm")
                    if crosspol_norm_df is not None:
                        crosspol_norm_df.to_excel(xw, index=False, sheet_name="crosspol_nrb_norm")
                    if raw_par_df is not None:
                        raw_par_df.to_excel(xw, index=False, sheet_name="MPL_copol_raw")
                        raw_perp_df.to_excel(xw, index=False, sheet_name="MPL_crosspol_raw")
                    for sheet, d in mpl_dfs.items():
                        d.to_excel(xw, index=False, sheet_name=sheet)
                    if cloud_rows:
                        pd.DataFrame(cloud_rows).to_excel(
                            xw, index=False, sheet_name="MPL_clouds")

                if mpl_dfs:
                    self._safe(self._log,
                               f"MPL reference sheets written: {', '.join(mpl_dfs.keys())}")
                if cloud_rows:
                    self._safe(self._log,
                               f"MPL_clouds: {len(cloud_rows)} cloud(s) across "
                               f"{len({r['Time'] for r in cloud_rows})} profile(s)")
                # Say plainly which weather fields actually carry a reading — the
                # Mini-MPL writes a sentinel when no weather station is attached.
                if _HAS_MPL_PRODUCTS and rows:
                    have = [c for c in _MPL_WEATHER_COLS
                            if np.isfinite(pd.to_numeric(
                                pd.Series([r.get(c, np.nan) for r in rows]),
                                errors="coerce")).any()]
                    missing = [c for c in _MPL_WEATHER_COLS if c not in have]
                    self._safe(self._log,
                               "Weather with readings: "
                               + (", ".join(c.replace("weather_", "") for c in have) or "none"))
                    if missing:
                        self._safe(self._log,
                                   "Weather not recorded (no sensor): "
                                   + ", ".join(c.replace("weather_", "") for c in missing))
                self._safe(self._log, f"[OK] Saved: {outp.resolve()}")
                self._copol_df = copol_df
                self._crosspol_norm_df = crosspol_norm_df
                self._safe(self.refresh_rti)
                self._safe(self.status.set, "Done", "ok")
                self._safe(self.progress.set, 100.0)
                self._safe(self.pb.set, 1.0)
                self._safe(self.app_state.set_step1, str(outp.resolve()))
                self._safe(messagebox.showinfo, "Step 1 Complete", f"Saved:\n{outp}")
            except Exception as e:
                self._safe(self._log, f"[FAILED] {e}")
                self._safe(self.status.set, "Failed", "error")
                self._safe(messagebox.showerror, "Failed", str(e))
            finally:
                self._safe(self.run_btn.configure, state="normal")
                self._safe(self._log, "=== END ===")

        threading.Thread(target=worker, daemon=True).start()


# ═════════════════════════════════════════════════════════════════════════════
# Step 2 Page  –  NRB Daily Profile Builder
# ═════════════════════════════════════════════════════════════════════════════
PROCESSED_PLOT_MODES = ["Photon DT", "Analog Scaled", "Glue", "Glue Overlay", "NRB"]
RAW_PLOT_MODES = ["Analog Raw", "Photon Raw"]


class Step2Page(ctk.CTkFrame):
    def __init__(self, master, app_state: AppState):
        super().__init__(master, fg_color="transparent")
        self.app_state = app_state

        # ── State variables (mirror main.py Step2Frame) ─────────────────────
        self.folder = tk.StringVar()
        self.date = tk.StringVar(value="2026-02-13")
        self.start_time = tk.StringVar(value="")
        self.pattern = tk.StringVar(value="*.dat")
        self.out_path = tk.StringVar()

        self.bin_spacing_m = tk.DoubleVar(value=3.75)
        self.dead_time_ns = tk.DoubleVar(value=4.9)
        self.bg_mode = tk.StringVar(value="pretrigger")
        self.bg_start_m = tk.DoubleVar(value=0.0)
        self.bg_end_m = tk.DoubleVar(value=3750.0)
        self.pretrigger_bins = tk.IntVar(value=1024)
        self.first_signal_bin = tk.IntVar(value=1025)
        self.first_signal_range_m = tk.DoubleVar(value=3.75)
        self.sig_start_m = tk.DoubleVar(value=0.0)
        self.sig_end_m = tk.DoubleVar(value=15000.0)
        # min 2.0: must sit ABOVE the photon far-range floor (~1.1 MHz) or the
        # auto-blend descending crossing is never found and it silently falls back
        # to the manual blend_r1/r2. max 10.0 keeps dead-time correction at ~3%.
        # Kept identical to Step 3 so both steps give the same result by default.
        self.min_toggle_rate = tk.DoubleVar(value=10.0)   # nrb_engine.NIGHT_MIN_TOGGLE_MHZ
        self.max_toggle_rate = tk.DoubleVar(value=40.0)   # nrb_engine.NIGHT_MAX_TOGGLE_MHZ
        self.auto_toggle_selector = tk.BooleanVar(value=True)
        self.day_min_toggle_rate = tk.DoubleVar(value=75.0)
        self.day_max_toggle_rate = tk.DoubleVar(value=130.0)
        self.toggle_bg_switch_threshold_mhz = tk.DoubleVar(value=10.0)
        self.pretrigger_trim_bins = tk.IntVar(value=24)
        self.blend_r1_m = tk.DoubleVar(value=1200.0)
        self.blend_r2_m = tk.DoubleVar(value=1800.0)
        self.auto_blend = tk.BooleanVar(value=True)
        self.photon_only = tk.BooleanVar(value=False)
        # Per-profile glue choice from the pretrigger BG: daylight → photon only
        # (no valid analog/photon overlap window), night → glue. Overrides the
        # Skip-glue checkbox when ticked. Default ON: safe in every case (day →
        # photon only where no valid glue window exists, night → glue) and the
        # user's folders mix day+night.
        self.glue_auto_daynight = tk.BooleanVar(value=True)
        self.bin_shift_bins = tk.IntVar(value=0)
        self.energy_mj = tk.DoubleVar(value=25.0)
        # Signal-quality (SNR) gating — mask low-SNR bins + normalise within the
        # SNR-trusted range so daytime noise x R^2 isn't shown/normalised as signal.
        # Default ON: essential by day, ~no-op at night (trusted range extends high).
        self.snr_gate = tk.BooleanVar(value=True)
        self.snr_min = tk.DoubleVar(value=3.0)
        # Exclude ADC-saturated (overflow>0) analog bins from the glue fit.
        # Raw binary files carry the per-bin overflow flag; default OFF.
        self.exclude_saturated = tk.BooleanVar(value=False)
        # Overlap correction — ON by default (analytical NARIT geometry). O_min=0.99
        # keeps only the near field where overlap is essentially complete (R≳150 m);
        # below that O(R)<0.99 → NaN rather than dividing up amplified noise.
        self.overlap_mode = tk.StringVar(value="Analytical (from hardware)")
        self.overlap_file = tk.StringVar(value="")
        self.overlap_o_min = tk.DoubleVar(value=0.99)
        # Where the profile starts. Below full overlap the telescope sees only
        # part of the beam, so those bins are not a measurement of the sky.
        # 150 m is where the geometric O(R) reaches 0.99 for this telescope/laser
        # (overlap.py hardware + Kumar & Rocadenbosch 2013), confirmed against the
        # Mini-MPL. See overlap_function.py.
        self.min_range_m = tk.DoubleVar(value=NRB_MIN_RANGE_M)
        # Afterpulse correction
        self.afterpulse_mode = tk.StringVar(value="Disabled")
        self.afterpulse_file = tk.StringVar(value="")
        # Afterpulse .dat recorded WITHOUT a pretrigger block (laser firing,
        # telescope covered). Then the pretrigger BG does not exist → read with
        # pretrigger_bins=0 and take the BG from the far range instead.
        self.ap_no_pretrigger = tk.BooleanVar(value=False)
        self.strict = tk.BooleanVar(value=True)
        self.preset_name = tk.StringVar(value="Custom")
        self.bg_mode_help_var = tk.StringVar(value="")
        self.pretrigger_role_var = tk.StringVar(value="")

        # Plot controls
        self.data_source = tk.StringVar(value="Processed")
        self.plot_mode = tk.StringVar(value="NRB")
        self.xmin_var = tk.StringVar(); self.xmax_var = tk.StringVar()
        self.ymin_var = tk.StringVar(); self.ymax_var = tk.StringVar()
        self.chart_title_var = tk.StringVar()
        self.x_title_var = tk.StringVar()
        self.y_title_var = tk.StringVar()

        self.progress = tk.DoubleVar(value=0.0)
        self._times_map: Dict[str, Path] = {}
        self._latest_profile_df = None

        # Bail early if NRB backend missing
        if not _HAS_NRB:
            self._build_missing_backend_view()
            return

        self._build_ui()
        self._update_bg_mode_ui()
        self._update_plot_mode_options()
        self._update_overlap_ui()
        self._update_afterpulse_ui()

        # Refresh time list when folder/date/pattern changes
        self.date.trace_add("write", lambda *_: self._refresh_time_list())
        self.start_time.trace_add("write", lambda *_: self._refresh_time_list())
        self.pattern.trace_add("write", lambda *_: self._refresh_time_list())
        self.bg_mode.trace_add("write", lambda *_: self._update_bg_mode_ui())

    # ── Backend missing fallback ───────────────────────────────────────────
    def _build_missing_backend_view(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)
        card = Card(self, title="Backend missing", icon="⚠️")
        card.grid(row=0, column=0, sticky="nsew")
        ctk.CTkLabel(
            card.body,
            text="nrb_engine.py was not found alongside this script.\n"
                 "Step 2 needs that module to run.",
            font=theme.F_BODY, text_color=theme.TEXT_SECONDARY, justify="left",
        ).pack(pady=20)

    # ── Layout ─────────────────────────────────────────────────────────────
    def _build_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        header = PageHeader(
            self,
            title="Step 2 · NRB Daily Profile Builder",
            subtitle="Actual-files mode · latest NRB engine · auto day/night toggle selector · drag the divider to resize panels",
            badge=("v11.3", "navy"),
        )
        header.grid(row=0, column=0, sticky="ew", pady=(0, 16))

        # Resizable split: drag the sash to widen either side.
        self.paned = tk.PanedWindow(
            self,
            orient="horizontal",
            bg=theme.APP_BG,
            sashrelief="flat",
            sashwidth=8,
            sashpad=0,
            bd=0,
            showhandle=False,
        )
        self.paned.grid(row=1, column=0, sticky="nsew")

        # Left pane wrapper (plain tk.Frame so PanedWindow can manage it directly)
        left_pane = tk.Frame(self.paned, bg=theme.APP_BG, bd=0, highlightthickness=0)
        left_pane.grid_columnconfigure(0, weight=1)
        left_pane.grid_rowconfigure(0, weight=1)
        self.paned.add(left_pane, minsize=380, width=640, stretch="always")

        # Scrollable content inside the left pane
        left = ctk.CTkScrollableFrame(left_pane, fg_color="transparent")
        left.grid(row=0, column=0, sticky="nsew")
        left.grid_columnconfigure(0, weight=1)
        self._build_io_card(left).grid(row=0, column=0, sticky="ew", pady=(0, 12), padx=(0, 10))
        self._build_params_card(left).grid(row=1, column=0, sticky="ew", pady=(0, 12), padx=(0, 10))
        self._build_run_card(left).grid(row=2, column=0, sticky="ew", pady=(0, 12), padx=(0, 10))
        self._build_console_card(left).grid(row=3, column=0, sticky="nsew", pady=(0, 0), padx=(0, 10))

        # Right pane wrapper
        right_pane = tk.Frame(self.paned, bg=theme.APP_BG, bd=0, highlightthickness=0)
        right_pane.grid_columnconfigure(0, weight=1)
        right_pane.grid_rowconfigure(0, weight=1)
        self.paned.add(right_pane, minsize=380, stretch="always")

        # Plot inside the right pane
        right = ctk.CTkFrame(right_pane, fg_color="transparent")
        right.grid(row=0, column=0, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(0, weight=1)
        self._build_plot_card(right).grid(row=0, column=0, sticky="nsew")

    # ── Card: I/O ──────────────────────────────────────────────────────────
    def _build_io_card(self, parent) -> "Card":
        card = Card(parent, title="Input / Output", icon="📁")
        body = card.body
        body.grid_columnconfigure(0, weight=1)

        # Folder
        row1 = ctk.CTkFrame(body, fg_color="transparent")
        row1.grid(row=0, column=0, sticky="ew")
        row1.grid_columnconfigure(0, weight=1)
        ctk.CTkEntry(row1, textvariable=self.folder, **theme.input_style()).grid(
            row=0, column=0, sticky="ew", padx=(0, 8))
        ctk.CTkButton(row1, text="Browse…", command=self.pick_folder, width=100,
                      **theme.secondary_button_style()).grid(row=0, column=1)

        # Date / Start / Pattern (3 equal columns)
        row2 = ctk.CTkFrame(body, fg_color="transparent")
        row2.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        for i in range(3):
            row2.grid_columnconfigure(i, weight=1)
        FieldRow(row2, "Date", self.date).grid(row=0, column=0, sticky="ew", padx=(0, 6))
        FieldRow(row2, "Start time (HH:MM)", self.start_time).grid(row=0, column=1, sticky="ew", padx=3)
        FieldRow(row2, "Pattern", self.pattern).grid(row=0, column=2, sticky="ew", padx=(6, 0))

        # Strict mode on its own row (doesn't compete with field labels)
        row2b = ctk.CTkFrame(body, fg_color="transparent")
        row2b.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        ctk.CTkCheckBox(
            row2b, text="Strict mode (stop on first error)", variable=self.strict,
            font=theme.F_SMALL, text_color=theme.TEXT_PRIMARY,
            fg_color=theme.ORANGE, hover_color=theme.ORANGE_HOVER,
            border_color=theme.BORDER, checkmark_color="#fff",
            corner_radius=4, border_width=2,
        ).pack(side="left")

        # Output
        row3 = ctk.CTkFrame(body, fg_color="transparent")
        row3.grid(row=3, column=0, sticky="ew", pady=(10, 0))
        row3.grid_columnconfigure(0, weight=1)
        ctk.CTkEntry(row3, textvariable=self.out_path, **theme.input_style()).grid(
            row=0, column=0, sticky="ew", padx=(0, 8))
        ctk.CTkButton(row3, text="Save As…", command=self.pick_output, width=100,
                      **theme.secondary_button_style()).grid(row=0, column=1)

        # Hint
        ctk.CTkLabel(
            body,
            text="Actual-files mode · no fixed 48 slots · latest engine: shift fixed = 0",
            font=(theme.FONT_FAMILY, 10), text_color=theme.TEXT_MUTED, anchor="w",
            wraplength=520, justify="left",
        ).grid(row=4, column=0, sticky="w", pady=(8, 0))

        return card

    # ── Card: Parameters (with subsections) ────────────────────────────────
    def _build_params_card(self, parent) -> "Card":
        card = Card(parent, title="Parameters", icon="⚙️")
        body = card.body
        body.grid_columnconfigure(0, weight=1)

        # Presets row (responsive grid — buttons share width equally)
        presets = ctk.CTkFrame(body, fg_color="transparent")
        presets.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        for i in range(3):
            presets.grid_columnconfigure(i, weight=1)
        preset_labels = [
            ("Pre-trigger",   "Licel pretrigger 1024"),
            ("No-pretrigger", "Legacy no pretrigger"),
            ("Auto-detect",   "Auto detect"),
        ]
        for i, (short, full) in enumerate(preset_labels):
            cmd = (self.auto_detect_bins if full == "Auto detect"
                   else (lambda n=full: self.apply_preset(n)))
            ctk.CTkButton(
                presets, text=short, command=cmd,
                fg_color=theme.CREAM, hover_color=theme.ORANGE_SOFT,
                text_color=theme.TEXT_PRIMARY,
                corner_radius=theme.RADIUS_BUTTON,
                height=32, font=theme.F_SMALL,
            ).grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 4, 0))

        # Active preset name on its OWN row (below presets, not overlapping)
        preset_status = ctk.CTkFrame(body, fg_color="transparent")
        preset_status.grid(row=1, column=0, sticky="ew", pady=(0, 6))
        preset_status.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            preset_status, text="Active preset:",
            font=(theme.FONT_FAMILY, 10), text_color=theme.TEXT_MUTED, anchor="e",
        ).grid(row=0, column=0, sticky="e", padx=(0, 6))
        ctk.CTkLabel(
            preset_status, textvariable=self.preset_name,
            font=theme.F_SMALL, text_color=theme.ORANGE, anchor="e",
        ).grid(row=0, column=1, sticky="e")

        # Subsection: Raw layout
        self._subsection_label(body, "Raw layout · Dead time").grid(row=2, column=0, sticky="ew")
        row1 = ctk.CTkFrame(body, fg_color="transparent")
        row1.grid(row=3, column=0, sticky="ew", pady=(0, 8))
        for i in range(4):
            row1.grid_columnconfigure(i, weight=1)
        FieldRow(row1, "bin_spacing_m", self.bin_spacing_m).grid(row=0, column=0, sticky="ew", padx=(0, 6))
        FieldRow(row1, "dead_time_ns", self.dead_time_ns).grid(row=0, column=1, sticky="ew", padx=3)
        # BG mode dropdown
        bg_wrap = ctk.CTkFrame(row1, fg_color="transparent")
        bg_wrap.grid(row=0, column=2, columnspan=2, sticky="ew", padx=(6, 0))
        bg_wrap.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(bg_wrap, text="BG mode", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY, anchor="w").grid(row=0, column=0, sticky="w")
        self.bg_mode_box = ctk.CTkOptionMenu(
            bg_wrap, variable=self.bg_mode, values=["pretrigger", "fixed", "far_range", "rayleigh_fit"],
            fg_color=theme.CARD_BG, button_color=theme.CARD_BG, button_hover_color=theme.CREAM_SOFT,
            text_color=theme.TEXT_PRIMARY, dropdown_fg_color=theme.CARD_BG,
            dropdown_text_color=theme.TEXT_PRIMARY, dropdown_hover_color=theme.CREAM,
            corner_radius=theme.RADIUS_INPUT, height=36, font=theme.F_BODY,
        )
        self.bg_mode_box.grid(row=1, column=0, sticky="ew", pady=(2, 0))
        # Hack: add border via outer frame because CTkOptionMenu doesn't expose border
        bg_wrap.configure(border_width=0)

        row2 = ctk.CTkFrame(body, fg_color="transparent")
        row2.grid(row=4, column=0, sticky="ew", pady=(0, 8))
        for i in range(4):
            row2.grid_columnconfigure(i, weight=1)
        FieldRow(row2, "layout pretrigger bins", self.pretrigger_bins).grid(row=0, column=0, sticky="ew", padx=(0, 6))
        # First signal entry with sync button
        fs_wrap = ctk.CTkFrame(row2, fg_color="transparent")
        fs_wrap.grid(row=0, column=1, columnspan=2, sticky="ew", padx=3)
        fs_wrap.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(fs_wrap, text="first_signal_bin", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY, anchor="w").grid(row=0, column=0, columnspan=2, sticky="w")
        self.first_signal_entry = ctk.CTkEntry(fs_wrap, textvariable=self.first_signal_bin, **theme.input_style())
        self.first_signal_entry.grid(row=1, column=0, sticky="ew", padx=(0, 6))
        self.sync_first_signal_btn = ctk.CTkButton(
            fs_wrap, text="Sync = pre+1", command=self.sync_first_signal_bin,
            fg_color=theme.NAVY_SOFT, hover_color=theme.CREAM,
            text_color=theme.TEXT_PRIMARY,
            corner_radius=theme.RADIUS_BUTTON, width=110, height=36, font=theme.F_SMALL,
        )
        self.sync_first_signal_btn.grid(row=1, column=1)
        FieldRow(row2, "first_signal_range_m", self.first_signal_range_m).grid(row=0, column=3, sticky="ew", padx=(6, 0))

        # Hint for pretrigger role
        self.pretrigger_role_label = ctk.CTkLabel(
            body, textvariable=self.pretrigger_role_var, font=theme.F_TINY,
            text_color=theme.TEXT_MUTED, anchor="w",
        )
        self.pretrigger_role_label.grid(row=5, column=0, sticky="w", pady=(0, 6))

        # Subsection: Background
        self._subsection_label(body, "Background window (fixed mode only)").grid(row=6, column=0, sticky="ew")
        row3 = ctk.CTkFrame(body, fg_color="transparent")
        row3.grid(row=7, column=0, sticky="ew", pady=(0, 4))
        for i in range(2):
            row3.grid_columnconfigure(i, weight=1)
        bg_start_row = FieldRow(row3, "bg_start_m", self.bg_start_m)
        bg_start_row.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.bg_start_entry = bg_start_row.entry
        bg_end_row = FieldRow(row3, "bg_end_m", self.bg_end_m)
        bg_end_row.grid(row=0, column=1, sticky="ew", padx=(6, 0))
        self.bg_end_entry = bg_end_row.entry

        # Help text under BG params
        self.bg_help_label = ctk.CTkLabel(
            body, textvariable=self.bg_mode_help_var, font=theme.F_TINY,
            text_color=theme.ORANGE, anchor="w", wraplength=520, justify="left",
        )
        self.bg_help_label.grid(row=8, column=0, sticky="w", pady=(0, 8))

        # Subsection: Toggle rates
        self._subsection_label(body, "Toggle window & day/night").grid(row=9, column=0, sticky="ew")
        row4 = ctk.CTkFrame(body, fg_color="transparent")
        row4.grid(row=10, column=0, sticky="ew", pady=(0, 4))
        for i in range(4):
            row4.grid_columnconfigure(i, weight=1)
        FieldRow(row4, "min_toggle_rate", self.min_toggle_rate).grid(row=0, column=0, sticky="ew", padx=(0, 6))
        FieldRow(row4, "max_toggle_rate", self.max_toggle_rate).grid(row=0, column=1, sticky="ew", padx=3)
        FieldRow(row4, "day_min_toggle", self.day_min_toggle_rate).grid(row=0, column=2, sticky="ew", padx=3)
        FieldRow(row4, "day_max_toggle", self.day_max_toggle_rate).grid(row=0, column=3, sticky="ew", padx=(6, 0))

        row5 = ctk.CTkFrame(body, fg_color="transparent")
        row5.grid(row=11, column=0, sticky="ew", pady=(4, 8))
        for i in range(3):
            row5.grid_columnconfigure(i, weight=1)
        FieldRow(row5, "BG switch threshold (MHz)", self.toggle_bg_switch_threshold_mhz).grid(row=0, column=0, sticky="ew", padx=(0, 6))
        FieldRow(row5, "pretrigger trim bins", self.pretrigger_trim_bins).grid(row=0, column=1, sticky="ew", padx=3)
        ctk.CTkCheckBox(
            row5, text="Auto day/night toggle", variable=self.auto_toggle_selector,
            font=theme.F_SMALL, text_color=theme.TEXT_PRIMARY,
            fg_color=theme.ORANGE, hover_color=theme.ORANGE_HOVER,
            border_color=theme.BORDER, checkmark_color="#fff",
            corner_radius=4, border_width=2,
        ).grid(row=0, column=2, sticky="sw", padx=(6, 0), pady=(18, 0))

        # Subsection: Glue
        self._subsection_label(body, "Blend zone & glue").grid(row=12, column=0, sticky="ew")
        row6 = ctk.CTkFrame(body, fg_color="transparent")
        row6.grid(row=13, column=0, sticky="ew", pady=(0, 4))
        for i in range(4):
            row6.grid_columnconfigure(i, weight=1)
        FieldRow(row6, "blend_r1_m", self.blend_r1_m).grid(row=0, column=0, sticky="ew", padx=(0, 6))
        FieldRow(row6, "blend_r2_m", self.blend_r2_m).grid(row=0, column=1, sticky="ew", padx=3)
        ctk.CTkCheckBox(
            row6, text="Auto blend r1/r2", variable=self.auto_blend,
            font=theme.F_SMALL, text_color=theme.TEXT_PRIMARY,
            fg_color=theme.ORANGE, hover_color=theme.ORANGE_HOVER,
            border_color=theme.BORDER, checkmark_color="#fff",
            corner_radius=4, border_width=2,
        ).grid(row=0, column=2, sticky="sw", padx=3, pady=(18, 0))
        ctk.CTkCheckBox(
            row6, text="Skip glue (photon only)", variable=self.photon_only,
            font=theme.F_SMALL, text_color=theme.TEXT_PRIMARY,
            fg_color=theme.ORANGE, hover_color=theme.ORANGE_HOVER,
            border_color=theme.BORDER, checkmark_color="#fff",
            corner_radius=4, border_width=2,
        ).grid(row=0, column=3, sticky="sw", padx=(6, 0), pady=(18, 0))
        ctk.CTkCheckBox(
            row6, text="Auto day/night glue: day → photon only, night → glue (overrides Skip glue)",
            variable=self.glue_auto_daynight,
            font=theme.F_SMALL, text_color=theme.TEXT_PRIMARY,
            fg_color=theme.ORANGE, hover_color=theme.ORANGE_HOVER,
            border_color=theme.BORDER, checkmark_color="#fff",
            corner_radius=4, border_width=2,
        ).grid(row=1, column=0, columnspan=4, sticky="w", pady=(8, 0))

        # Subsection: Afterpulse correction
        self._subsection_label(body, "Afterpulse correction").grid(row=14, column=0, sticky="ew")
        ap_row = ctk.CTkFrame(body, fg_color="transparent")
        ap_row.grid(row=15, column=0, sticky="ew", pady=(0, 4))
        ap_row.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(ap_row, text="Mode:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=0, padx=(0, 8))
        self.afterpulse_mode_box = ctk.CTkOptionMenu(
            ap_row, variable=self.afterpulse_mode,
            values=["Disabled", "Load from file"],
            command=lambda _v: self._update_afterpulse_ui(),
            fg_color=theme.CARD_BG, button_color=theme.CARD_BG, button_hover_color=theme.CREAM_SOFT,
            text_color=theme.TEXT_PRIMARY, dropdown_fg_color=theme.CARD_BG,
            dropdown_text_color=theme.TEXT_PRIMARY, dropdown_hover_color=theme.CREAM,
            corner_radius=theme.RADIUS_INPUT, height=32, font=theme.F_BODY, width=240,
        )
        self.afterpulse_mode_box.grid(row=0, column=1, sticky="w")

        ap_row2 = ctk.CTkFrame(body, fg_color="transparent")
        ap_row2.grid(row=16, column=0, sticky="ew", pady=(0, 4))
        ap_row2.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(ap_row2, text="File:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=0, padx=(0, 8))
        self.afterpulse_file_entry = ctk.CTkEntry(
            ap_row2, textvariable=self.afterpulse_file, **theme.input_style())
        self.afterpulse_file_entry.grid(row=0, column=1, sticky="ew", padx=(0, 8))
        self.afterpulse_file_btn = ctk.CTkButton(
            ap_row2, text="Browse…", command=self._pick_afterpulse_file, width=90,
            **theme.secondary_button_style(height=34, font=theme.F_SMALL),
        )
        self.afterpulse_file_btn.grid(row=0, column=2)
        ctk.CTkCheckBox(
            ap_row2, text="Calibration .dat has NO pretrigger (BG from far range)",
            variable=self.ap_no_pretrigger,
            font=theme.F_SMALL, text_color=theme.TEXT_PRIMARY,
            fg_color=theme.ORANGE, hover_color=theme.ORANGE_HOVER,
            border_color=theme.BORDER, checkmark_color="#fff",
            corner_radius=4, border_width=2,
        ).grid(row=1, column=0, columnspan=3, sticky="w", pady=(6, 0))

        self.afterpulse_help_label = ctk.CTkLabel(
            body,
            text="Detector ghost-signal correction. Accept .dat (auto-processed) "
                 "or CSV/Excel with (range_m, afterpulse_MHz). "
                 "Applied right after BG subtraction.",
            font=theme.F_TINY, text_color=theme.TEXT_MUTED, anchor="w",
            wraplength=520, justify="left",
        )
        self.afterpulse_help_label.grid(row=17, column=0, sticky="w", pady=(0, 8))

        # Subsection: Overlap correction
        self._subsection_label(body, "Overlap correction").grid(row=18, column=0, sticky="ew")
        ov_row = ctk.CTkFrame(body, fg_color="transparent")
        ov_row.grid(row=19, column=0, sticky="ew", pady=(0, 4))
        ov_row.grid_columnconfigure(1, weight=1)

        # Mode dropdown
        ctk.CTkLabel(ov_row, text="Mode:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=0, padx=(0, 8))
        self.overlap_mode_box = ctk.CTkOptionMenu(
            ov_row, variable=self.overlap_mode,
            values=["Disabled", "Analytical (from hardware)", "Load from file"],
            command=lambda _v: self._update_overlap_ui(),
            fg_color=theme.CARD_BG, button_color=theme.CARD_BG, button_hover_color=theme.CREAM_SOFT,
            text_color=theme.TEXT_PRIMARY, dropdown_fg_color=theme.CARD_BG,
            dropdown_text_color=theme.TEXT_PRIMARY, dropdown_hover_color=theme.CREAM,
            corner_radius=theme.RADIUS_INPUT, height=32, font=theme.F_BODY, width=240,
        )
        self.overlap_mode_box.grid(row=0, column=1, sticky="w")

        # O_min row
        ov_row2 = ctk.CTkFrame(body, fg_color="transparent")
        ov_row2.grid(row=20, column=0, sticky="ew", pady=(0, 4))
        ov_row2.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(ov_row2, text="O_min:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=0, padx=(0, 8))
        self.overlap_omin_entry = ctk.CTkEntry(
            ov_row2, textvariable=self.overlap_o_min, width=80, **theme.input_style())
        self.overlap_omin_entry.grid(row=0, column=1, sticky="w")
        ctk.CTkLabel(ov_row2,
                     text="(bins where O(R) < O_min become NaN — typical 0.1 to 0.5)",
                     font=theme.F_TINY, text_color=theme.TEXT_MUTED, anchor="w",
                     wraplength=380).grid(row=0, column=2, sticky="w", padx=(8, 0))

        # File picker row (only relevant for "Load from file")
        ov_row3 = ctk.CTkFrame(body, fg_color="transparent")
        ov_row3.grid(row=21, column=0, sticky="ew", pady=(0, 4))
        ov_row3.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(ov_row3, text="File:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=0, padx=(0, 8))
        self.overlap_file_entry = ctk.CTkEntry(
            ov_row3, textvariable=self.overlap_file, **theme.input_style())
        self.overlap_file_entry.grid(row=0, column=1, sticky="ew", padx=(0, 8))
        self.overlap_file_btn = ctk.CTkButton(
            ov_row3, text="Browse…", command=self._pick_overlap_file, width=90,
            **theme.secondary_button_style(height=34, font=theme.F_SMALL),
        )
        self.overlap_file_btn.grid(row=0, column=2)

        # Help text under overlap section
        self.overlap_help_label = ctk.CTkLabel(
            body,
            text="Inserted between BG subtraction and R² range correction "
                 "(per Weitkamp 2005 / Kumar 2013).",
            font=theme.F_TINY, text_color=theme.TEXT_MUTED, anchor="w",
            wraplength=520, justify="left",
        )
        self.overlap_help_label.grid(row=22, column=0, sticky="w", pady=(0, 8))

        # Subsection: Signal & energy
        self._subsection_label(body, "Signal window & energy").grid(row=23, column=0, sticky="ew")
        row7 = ctk.CTkFrame(body, fg_color="transparent")
        row7.grid(row=24, column=0, sticky="ew", pady=(0, 0))
        for i in range(4):
            row7.grid_columnconfigure(i, weight=1)
        FieldRow(row7, "sig_start_m", self.sig_start_m).grid(row=0, column=0, sticky="ew", padx=(0, 6))
        FieldRow(row7, "sig_end_m", self.sig_end_m).grid(row=0, column=1, sticky="ew", padx=3)
        FieldRow(row7, "energy_mj", self.energy_mj).grid(row=0, column=2, sticky="ew", padx=3)
        FieldRow(row7, "start at (m)", self.min_range_m).grid(row=0, column=3, sticky="ew", padx=(6, 0))
        ctk.CTkLabel(
            body,
            text=f"start at = where the overlap reaches 0.99 for this geometry "
                 f"({NRB_MIN_RANGE_M:.0f} m: f 2032 mm, 8 mm field stop, 1.5 mrad beam, axes "
                 f"156 mm apart — see overlap_function.py). Bins below it "
                 f"are dropped before normalising, so the ÷max cannot come from a height the "
                 f"telescope never fully saw. Set 0 to keep the whole profile.",
            font=theme.F_TINY, text_color=theme.TEXT_MUTED, anchor="w",
            wraplength=520, justify="left",
        ).grid(row=24, column=1, sticky="w", padx=(8, 0))

        # Subsection: Signal quality (SNR gating)
        self._subsection_label(body, "Signal quality (SNR)").grid(row=25, column=0, sticky="ew")
        sq_row = ctk.CTkFrame(body, fg_color="transparent")
        sq_row.grid(row=26, column=0, sticky="ew", pady=(0, 4))
        for i in range(2):
            sq_row.grid_columnconfigure(i, weight=1)
        ctk.CTkCheckBox(
            sq_row, text="Normalise NRB in the lower troposphere (boundary layer → 1.0, full curve)",
            variable=self.snr_gate,
            font=theme.F_SMALL, text_color=theme.TEXT_PRIMARY,
            fg_color=theme.ORANGE, hover_color=theme.ORANGE_HOVER,
            border_color=theme.BORDER, checkmark_color="#fff",
            corner_radius=4, border_width=2,
        ).grid(row=0, column=0, sticky="w", pady=(6, 0))
        ctk.CTkCheckBox(
            sq_row, text="Exclude ADC-saturated bins from glue fit (raw binary overflow flag)",
            variable=self.exclude_saturated,
            font=theme.F_SMALL, text_color=theme.TEXT_PRIMARY,
            fg_color=theme.ORANGE, hover_color=theme.ORANGE_HOVER,
            border_color=theme.BORDER, checkmark_color="#fff",
            corner_radius=4, border_width=2,
        ).grid(row=1, column=0, sticky="w", pady=(2, 0))
        FieldRow(sq_row, "min SNR", self.snr_min).grid(row=0, column=1, sticky="ew", padx=(6, 0))
        ctk.CTkLabel(
            body,
            text="÷max is taken within the lower troposphere (≤6 km / SNR-trusted "
                 "range) so the boundary layer peaks near 1.0 instead of a far-range "
                 "noise×R² spike. The FULL curve is kept (not cut) for a full-range "
                 "Mini-MPL overlay. Default OFF = global-max normalise.",
            font=theme.F_TINY, text_color=theme.TEXT_MUTED, anchor="w",
            wraplength=520, justify="left",
        ).grid(row=27, column=0, sticky="w", pady=(0, 8))

        return card

    @staticmethod
    def _subsection_label(parent, text: str) -> ctk.CTkLabel:
        return ctk.CTkLabel(
            parent, text=text.upper(),
            font=(theme.FONT_FAMILY, 10, "bold"),
            text_color=theme.TEXT_MUTED, anchor="w",
        )

    # ── Card: Run + Console (combined for compactness) ─────────────────────
    def _build_run_card(self, parent) -> "Card":
        card = Card(parent)
        body = card.body
        body.grid_columnconfigure(1, weight=1)

        self.run_btn = ctk.CTkButton(
            body, text="▶  Run Build NRB Profile", command=self.run,
            **theme.primary_button_style(width=240),
        )
        self.run_btn.grid(row=0, column=0, sticky="w")

        self.pb = ctk.CTkProgressBar(
            body, variable=self.progress, progress_color=theme.ORANGE,
            fg_color=theme.LIGHT_GRAY, height=8, corner_radius=4,
        )
        self.pb.set(0)
        self.pb.grid(row=0, column=1, sticky="ew", padx=(16, 0))

        self.status = StatusBar(body)
        self.status.grid(row=1, column=0, columnspan=2, sticky="w", pady=(10, 0))

        return card

    def _build_console_card(self, parent) -> "ConsoleLog":
        self.console = ConsoleLog(parent, title="Console Log")
        return self.console

    # ── Card: Plot ─────────────────────────────────────────────────────────
    def _build_plot_card(self, parent) -> "Card":
        card = Card(parent, title="Profile Plot", icon="📈")
        body = card.body
        body.grid_columnconfigure(0, weight=1)
        body.grid_rowconfigure(4, weight=1)

        # Controls row 1: source + mode + actions
        ctrl1 = ctk.CTkFrame(body, fg_color="transparent")
        ctrl1.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        ctk.CTkLabel(ctrl1, text="Source:", font=theme.F_SMALL, text_color=theme.TEXT_SECONDARY).pack(side="left")
        self.source_box = ctk.CTkOptionMenu(
            ctrl1, variable=self.data_source, values=["Processed", "Raw .dat"],
            command=lambda _v: self._update_plot_mode_options(),
            fg_color=theme.CARD_BG, button_color=theme.CARD_BG, button_hover_color=theme.CREAM_SOFT,
            text_color=theme.TEXT_PRIMARY, dropdown_fg_color=theme.CARD_BG,
            dropdown_text_color=theme.TEXT_PRIMARY, dropdown_hover_color=theme.CREAM,
            corner_radius=theme.RADIUS_INPUT, height=32, font=theme.F_BODY, width=130,
        )
        self.source_box.pack(side="left", padx=(6, 12))
        ctk.CTkLabel(ctrl1, text="Plot:", font=theme.F_SMALL, text_color=theme.TEXT_SECONDARY).pack(side="left")
        self.plot_mode_box = ctk.CTkOptionMenu(
            ctrl1, variable=self.plot_mode, values=PROCESSED_PLOT_MODES,
            fg_color=theme.CARD_BG, button_color=theme.CARD_BG, button_hover_color=theme.CREAM_SOFT,
            text_color=theme.TEXT_PRIMARY, dropdown_fg_color=theme.CARD_BG,
            dropdown_text_color=theme.TEXT_PRIMARY, dropdown_hover_color=theme.CREAM,
            corner_radius=theme.RADIUS_INPUT, height=32, font=theme.F_BODY, width=140,
        )
        self.plot_mode_box.pack(side="left", padx=(6, 12))

        ctk.CTkButton(ctrl1, text="Refresh", command=self.refresh_plot,
                      **theme.primary_button_style(width=90, height=32)).pack(side="left", padx=(0, 6))
        ctk.CTkButton(ctrl1, text="Auto Scale", command=self.auto_scale,
                      **theme.secondary_button_style(width=90, height=32)).pack(side="left", padx=(0, 6))
        ctk.CTkButton(ctrl1, text="PNG", command=self.save_png,
                      **theme.ghost_button_style(width=60, height=32)).pack(side="left", padx=(8, 0))
        ctk.CTkButton(ctrl1, text="CSV", command=self.save_csv,
                      **theme.ghost_button_style(width=60, height=32)).pack(side="left")

        # Controls row 2: axis limits
        ctrl2 = ctk.CTkFrame(body, fg_color="transparent")
        ctrl2.grid(row=1, column=0, sticky="ew", pady=(0, 6))
        for lbl, var in [("x min", self.xmin_var), ("x max", self.xmax_var),
                         ("y min", self.ymin_var), ("y max", self.ymax_var)]:
            ctk.CTkLabel(ctrl2, text=lbl, font=theme.F_SMALL, text_color=theme.TEXT_SECONDARY).pack(side="left")
            ctk.CTkEntry(ctrl2, textvariable=var, width=80,
                         **theme.input_style()).pack(side="left", padx=(4, 8))
        ctk.CTkButton(ctrl2, text="Apply Axis", command=self.apply_axes,
                      **theme.secondary_button_style(width=100, height=32)).pack(side="left")

        # Controls row 3: titles
        ctrl3 = ctk.CTkFrame(body, fg_color="transparent")
        ctrl3.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        for lbl, var, w in [("Chart title", self.chart_title_var, 200),
                            ("X title", self.x_title_var, 140),
                            ("Y title", self.y_title_var, 140)]:
            ctk.CTkLabel(ctrl3, text=lbl, font=theme.F_SMALL, text_color=theme.TEXT_SECONDARY).pack(side="left")
            ctk.CTkEntry(ctrl3, textvariable=var, width=w,
                         **theme.input_style()).pack(side="left", padx=(4, 10))

        # Times list
        sel_row = ctk.CTkFrame(body, fg_color="transparent")
        sel_row.grid(row=3, column=0, sticky="ew", pady=(0, 6))
        sel_row.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(sel_row, text="Times (multi-select)", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY, anchor="w").grid(row=0, column=0, sticky="w")
        list_wrap = ctk.CTkFrame(sel_row, fg_color=theme.CREAM_SOFT,
                                 corner_radius=theme.RADIUS_INPUT, border_width=1,
                                 border_color=theme.BORDER, height=120)
        list_wrap.grid(row=1, column=0, sticky="ew", pady=(2, 0))
        list_wrap.grid_columnconfigure(0, weight=1)
        list_wrap.grid_rowconfigure(0, weight=1)
        list_wrap.grid_propagate(False)

        self.time_list = tk.Listbox(
            list_wrap, selectmode="extended", exportselection=False, height=6,
            bg=theme.CREAM_SOFT, fg=theme.TEXT_PRIMARY,
            selectbackground=theme.ORANGE_SOFT, selectforeground=theme.ORANGE,
            relief="flat", borderwidth=0, highlightthickness=0, font=(theme.FONT_FAMILY, 11),
        )
        self.time_list.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)

        btns = ctk.CTkFrame(list_wrap, fg_color="transparent")
        btns.grid(row=0, column=1, sticky="ns", padx=(0, 8), pady=8)
        ctk.CTkButton(btns, text="Select All",
                      command=lambda: self.time_list.selection_set(0, "end"),
                      **theme.ghost_button_style(width=90, height=28)).pack(pady=(0, 4))
        ctk.CTkButton(btns, text="Clear",
                      command=lambda: self.time_list.selection_clear(0, "end"),
                      **theme.ghost_button_style(width=90, height=28)).pack()

        # Matplotlib canvas
        canvas_wrap = ctk.CTkFrame(body, fg_color=theme.CARD_BG, corner_radius=theme.RADIUS_INPUT,
                                   border_width=1, border_color=theme.BORDER)
        canvas_wrap.grid(row=4, column=0, sticky="nsew", pady=(6, 0))
        canvas_wrap.grid_columnconfigure(0, weight=1)
        canvas_wrap.grid_rowconfigure(0, weight=1)

        self.fig2 = plt.Figure(figsize=(7, 5.0), dpi=100, facecolor=theme.CARD_BG)
        self.ax2 = self.fig2.add_subplot(111)
        self.ax2.set_title("No data")
        self.ax2.grid(True, alpha=0.3)
        self.canvas2 = FigureCanvasTkAgg(self.fig2, master=canvas_wrap)
        self.canvas2.get_tk_widget().grid(row=0, column=0, sticky="nsew", padx=4, pady=4)

        return card

    # ── Logic methods (mirror Step2Frame) ──────────────────────────────────
    def _log(self, msg): self.console.log(msg)

    def _safe(self, fn, *a, **kw):
        self.after(0, lambda: fn(*a, **kw))

    def _safe_log(self, msg): self._safe(self._log, msg)

    def sync_first_signal_bin(self):
        try:
            self.first_signal_bin.set(int(self.pretrigger_bins.get()) + 1)
            self.preset_name.set("Custom")
        except Exception:
            pass

    def _update_overlap_ui(self):
        """Enable/disable overlap inputs based on selected mode."""
        if not hasattr(self, "overlap_file_entry"):
            return
        mode = self.overlap_mode.get()
        if mode == "Disabled":
            self.overlap_file_entry.configure(state="disabled")
            self.overlap_file_btn.configure(state="disabled")
            self.overlap_omin_entry.configure(state="disabled")
            self.overlap_help_label.configure(
                text="Overlap correction disabled. NRB pipeline runs BG → R² (current default).",
                text_color=theme.TEXT_MUTED,
            )
        elif mode == "Analytical (from hardware)":
            self.overlap_file_entry.configure(state="disabled")
            self.overlap_file_btn.configure(state="disabled")
            self.overlap_omin_entry.configure(state="normal")
            self.overlap_help_label.configure(
                text="O(R) computed from telescope/laser/detector spec (Rice CDF model). "
                     "Inserted between BG sub and R² range correction.",
                text_color=theme.TEXT_SECONDARY,
            )
        else:  # "Load from file"
            self.overlap_file_entry.configure(state="normal")
            self.overlap_file_btn.configure(state="normal")
            self.overlap_omin_entry.configure(state="normal")
            self.overlap_help_label.configure(
                text="Load O(R) from CSV/Excel (2 columns: range_m, O). "
                     "Will be interpolated onto the NRB range grid.",
                text_color=theme.TEXT_SECONDARY,
            )

    def _pick_overlap_file(self):
        p = filedialog.askopenfilename(
            title="Overlap function O(R)",
            filetypes=[("Tabular", "*.csv *.xlsx *.xls"), ("CSV", "*.csv"), ("Excel", "*.xlsx *.xls")],
        )
        if p:
            self.overlap_file.set(p)

    def _update_afterpulse_ui(self):
        if not hasattr(self, "afterpulse_file_entry"):
            return
        mode = self.afterpulse_mode.get()
        if mode == "Disabled":
            self.afterpulse_file_entry.configure(state="disabled")
            self.afterpulse_file_btn.configure(state="disabled")
            self.afterpulse_help_label.configure(
                text="Afterpulse correction disabled. Pipeline skips the A(R) subtraction step.",
                text_color=theme.TEXT_MUTED,
            )
        else:  # Load from file
            self.afterpulse_file_entry.configure(state="normal")
            self.afterpulse_file_btn.configure(state="normal")
            self.afterpulse_help_label.configure(
                text="Detector ghost-signal correction. Accept .dat (auto-processed) "
                     "or CSV/Excel with (range_m, afterpulse_MHz). "
                     "Applied right after BG subtraction.",
                text_color=theme.TEXT_SECONDARY,
            )

    def _pick_afterpulse_file(self):
        p = filedialog.askopenfilename(
            title="Afterpulse calibration file",
            filetypes=[
                ("All supported", "*.dat *.csv *.xlsx *.xls"),
                ("TR40 .dat", "*.dat"),
                ("CSV", "*.csv"),
                ("Excel", "*.xlsx *.xls"),
            ],
        )
        if p:
            self.afterpulse_file.set(p)

    def _update_bg_mode_ui(self):
        if not hasattr(self, "bg_start_entry"):
            return
        mode = self.bg_mode.get().strip().lower()
        fixed_state = "normal" if mode == "fixed" else "disabled"
        try:
            self.bg_start_entry.configure(state=fixed_state)
            self.bg_end_entry.configure(state=fixed_state)
        except Exception:
            pass
        if mode == "pretrigger":
            self.bg_mode_help_var.set("BG source: mean of pretrigger bins after dead-time correction.")
            self.pretrigger_role_var.set("used for BG + layout/cut")
        elif mode == "far_range":
            self.bg_mode_help_var.set("BG source: auto far-range window 0.88*rmax to 0.98*rmax (meters). bg_start_m/bg_end_m ignored.")
            self.pretrigger_role_var.set("used for layout/cut only (set 0 if file has no pretrigger)")
        elif mode == "fixed":
            self.bg_mode_help_var.set("BG source: user-defined range bg_start_m to bg_end_m (meters).")
            self.pretrigger_role_var.set("used for layout/cut only (set 0 if file has no pretrigger)")
        elif mode == "rayleigh_fit":
            self.bg_mode_help_var.set("BG source: intercept of a signal-vs-molecular fit in an aerosol-free "
                                      "window (4-6 km); 3-sigma gate avoids over-subtraction. Best for daytime.")
            self.pretrigger_role_var.set("used for layout/cut only (set 0 if file has no pretrigger)")
        else:
            self.bg_mode_help_var.set("")
            self.pretrigger_role_var.set("")

    def _update_plot_mode_options(self):
        if not hasattr(self, "plot_mode_box"):
            return
        vals = RAW_PLOT_MODES if self.data_source.get() == "Raw .dat" else PROCESSED_PLOT_MODES
        self.plot_mode_box.configure(values=vals)
        if self.plot_mode.get() not in vals:
            self.plot_mode.set(vals[0])

    def apply_preset(self, name: str):
        if name == "Licel pretrigger 1024":
            self.bg_mode.set("pretrigger"); self.pretrigger_bins.set(1024); self.first_signal_bin.set(1025)
            self.first_signal_range_m.set(3.75); self.blend_r1_m.set(1200.0); self.blend_r2_m.set(1800.0)
            self.min_toggle_rate.set(10.0); self.max_toggle_rate.set(40.0)
            self.day_min_toggle_rate.set(75.0); self.day_max_toggle_rate.set(130.0)
            self.toggle_bg_switch_threshold_mhz.set(10.0); self.pretrigger_trim_bins.set(24)
            self.sig_start_m.set(0.0); self.sig_end_m.set(15000.0); self.energy_mj.set(25.0)
            self.bin_shift_bins.set(0)
        elif name == "Legacy no pretrigger":
            self.bg_mode.set("fixed"); self.pretrigger_bins.set(0); self.first_signal_bin.set(1)
            self.first_signal_range_m.set(3.75); self.bin_shift_bins.set(0)
            self.bg_start_m.set(13000.0); self.bg_end_m.set(14500.0)
            self.blend_r1_m.set(1200.0); self.blend_r2_m.set(1800.0)
            self.min_toggle_rate.set(10.0); self.max_toggle_rate.set(40.0)
            self.day_min_toggle_rate.set(75.0); self.day_max_toggle_rate.set(130.0)
            self.toggle_bg_switch_threshold_mhz.set(10.0); self.pretrigger_trim_bins.set(0)
            self.sig_start_m.set(0.0); self.sig_end_m.set(15000.0); self.energy_mj.set(25.0)
        self.preset_name.set(name)
        self._update_bg_mode_ui()

    def auto_detect_bins(self):
        folder = self.folder.get().strip()
        if not folder or not os.path.isdir(folder):
            messagebox.showerror("Error", "Choose a folder first.")
            return
        files = sorted(Path(folder).glob(self.pattern.get().strip() or "*.dat"))
        if not files:
            messagebox.showerror("Error", "No .dat files found.")
            return
        try:
            arr = _read_tr40_dat_ascii_array(files[0])
            bins = int(arr.shape[0])
            self._log(f"Auto detect: {files[0].name} → {bins} bins")
            self.apply_preset("Licel pretrigger 1024" if bins >= 5024 else "Legacy no pretrigger")
        except Exception as e:
            messagebox.showerror("Auto detect failed", str(e))

    def pick_folder(self):
        p = filedialog.askdirectory(title="Select .dat folder")
        if not p:
            return
        self.folder.set(p)
        self._log(f"Folder: {p}")
        self.out_path.set(str(Path(p) / f"NRB-{self.date.get()}.xlsx"))
        self._refresh_time_list()

    def pick_output(self):
        out = filedialog.asksaveasfilename(defaultextension=".xlsx", filetypes=[("Excel", "*.xlsx")])
        if out:
            self.out_path.set(out)

    def _refresh_time_list(self):
        if not hasattr(self, "time_list"):
            return
        self.time_list.delete(0, "end")
        self._times_map.clear()
        folder = self.folder.get().strip()
        if not folder or not os.path.isdir(folder):
            return
        try:
            ordered, _ = nrb_collect_actual_timestamps(
                Path(folder),
                pattern=self.pattern.get().strip() or "*.dat",
                date_str=self.date.get().strip(),
                start_time=self.start_time.get().strip(),
                logger=None,
            )
        except Exception:
            return
        for ts, f in ordered:
            hhmm = ts.strftime("%H:%M")
            if hhmm not in self._times_map:
                self._times_map[hhmm] = f
                self.time_list.insert("end", hhmm)

    def _selected_times(self):
        return [self.time_list.get(i) for i in self.time_list.curselection()]

    def _gluing_mode_str(self) -> str:
        # Auto day/night wins: the engine then picks per profile from the BG.
        if bool(self.glue_auto_daynight.get()):
            return "auto_day_night"
        return "photon_only" if bool(self.photon_only.get()) else "auto"

    def _overlap_mode_key(self) -> str:
        """Map GUI dropdown label to overlap.get_overlap() mode string."""
        m = self.overlap_mode.get().strip().lower()
        if m.startswith("disabled"):
            return "disabled"
        if m.startswith("analytical"):
            return "analytical"
        if m.startswith("load"):
            return "load"
        return "disabled"

    def _compute_range_axis_for_file(self, path: Path) -> np.ndarray:
        """Pre-read a .dat file to determine the actual range axis (after trimming
        trailing zeros + first_signal_bin cut). Needed to build O(R) before calling
        the engine."""
        arr = _read_tr40_dat_ascii_array(path)
        total_bins = int(arr.shape[0])
        pretrigger_bins = int(self.pretrigger_bins.get())
        first_signal_bin = int(self.first_signal_bin.get())
        if first_signal_bin > total_bins:
            raise ValueError(
                f"first_signal_bin={first_signal_bin} exceeds total bins ({total_bins}) in {path.name}"
            )
        n = total_bins - (first_signal_bin - 1)
        first_signal_range_m = float(self.first_signal_range_m.get())
        dr_m = float(self.bin_spacing_m.get())
        return first_signal_range_m + np.arange(n, dtype=float) * dr_m

    def _build_overlap_for_path(self, path: Path) -> Optional[np.ndarray]:
        """Build O(R) for a single .dat file based on current UI overlap settings.
        Returns None if overlap is disabled or module unavailable."""
        mode_key = self._overlap_mode_key()
        if mode_key == "disabled":
            return None
        if not _HAS_OVERLAP:
            self._safe(messagebox.showwarning, "Overlap module missing",
                       "overlap.py not found — running without overlap correction.")
            return None
        try:
            r_axis = self._compute_range_axis_for_file(path)
            return _get_overlap_array(
                mode=mode_key,
                r_m_target=r_axis,
                file_path=self.overlap_file.get().strip() or None,
                hardware=None,  # uses NARIT defaults
            )
        except Exception as e:
            self._safe(messagebox.showerror, "Overlap error",
                       f"Could not build O(R):\n{e}")
            return None

    def _afterpulse_mode_key(self) -> str:
        m = self.afterpulse_mode.get().strip().lower()
        if m.startswith("disabled"):
            return "disabled"
        if m.startswith("load"):
            return "load"
        return "disabled"

    def _build_afterpulse_for_path(self, path: Path) -> Optional[np.ndarray]:
        """Build A(R) for the current measurement based on UI settings.

        The afterpulse calibration file is shared across all profiles (same
        hardware) — but is interpolated onto the per-file range grid.
        Returns None if disabled or module unavailable."""
        mode_key = self._afterpulse_mode_key()
        if mode_key == "disabled":
            return None
        if not _HAS_AFTERPULSE:
            self._safe(messagebox.showwarning, "Afterpulse module missing",
                       "afterpulse.py not found — running without afterpulse correction.")
            return None
        file_path = self.afterpulse_file.get().strip()
        if not file_path:
            self._safe(messagebox.showerror, "Afterpulse",
                       "Please choose an afterpulse calibration file (.dat / .csv / .xlsx).")
            return None
        try:
            r_axis = self._compute_range_axis_for_file(path)
            # The calibration .dat may have a different layout from the measurement
            # files: if it carries no pretrigger block, read it with 0 pretrigger
            # bins and take the BG from the far range instead.
            no_pre = bool(self.ap_no_pretrigger.get())
            return _get_afterpulse_array(
                mode="load",
                r_m_target=r_axis,
                file_path=file_path,
                # Use same hardware-related params so .dat files process consistently
                dr_m=float(self.bin_spacing_m.get()),
                dead_time_ns=float(self.dead_time_ns.get()),
                pretrigger_bins=0 if no_pre else int(self.pretrigger_bins.get()),
                first_signal_bin=1 if no_pre else int(self.first_signal_bin.get()),
                first_signal_range_m=float(self.first_signal_range_m.get()),
                pretrigger_trim_bins=0 if no_pre else int(self.pretrigger_trim_bins.get()),
                bg_mode="far_range" if no_pre else "pretrigger",
            )
        except Exception as e:
            self._safe(messagebox.showerror, "Afterpulse error",
                       f"Could not build A(R):\n{e}")
            return None

    def _build_profile_for_plot(self, hhmm):
        path = self._times_map.get(hhmm)
        if path is None:
            raise ValueError(f"No file for {hhmm}")
        overlap_O_R = self._build_overlap_for_path(path)
        afterpulse_A_R = self._build_afterpulse_for_path(path)
        return build_single_profile(
            path,
            dr_m=float(self.bin_spacing_m.get()), dead_time_ns=float(self.dead_time_ns.get()),
            bg_mode=self.bg_mode.get().strip().lower(),
            bg_start_m=float(self.bg_start_m.get()), bg_end_m=float(self.bg_end_m.get()),
            pretrigger_bins=int(self.pretrigger_bins.get()),
            first_signal_bin=int(self.first_signal_bin.get()),
            first_signal_range_m=float(self.first_signal_range_m.get()),
            blend_r1_m=float(self.blend_r1_m.get()), blend_r2_m=float(self.blend_r2_m.get()),
            shift_mode="manual", bin_shift_bins=0,
            sig_start_m=float(self.sig_start_m.get()), sig_end_m=float(self.sig_end_m.get()),
            min_toggle_rate=float(self.min_toggle_rate.get()),
            max_toggle_rate=float(self.max_toggle_rate.get()),
            auto_toggle_selector=bool(self.auto_toggle_selector.get()),
            day_min_toggle_rate=float(self.day_min_toggle_rate.get()),
            day_max_toggle_rate=float(self.day_max_toggle_rate.get()),
            toggle_bg_switch_threshold_mhz=float(self.toggle_bg_switch_threshold_mhz.get()),
            pretrigger_trim_bins=int(self.pretrigger_trim_bins.get()),
            energy_mj=float(self.energy_mj.get()),
            auto_blend=bool(self.auto_blend.get()),
            gluing_mode=self._gluing_mode_str(),
            min_range_m=float(self.min_range_m.get()),
            overlap_O_R=overlap_O_R,
            overlap_O_min=float(self.overlap_o_min.get()),
            afterpulse_A_R=afterpulse_A_R,
        )

    def _build_plot_df(self, hhmm):
        prof, _ = self._build_profile_for_plot(hhmm)
        src = self.data_source.get()
        mode = self.plot_mode.get()
        out = pd.DataFrame({"Range (m)": prof["range_m"].to_numpy(float)})
        if src == "Raw .dat":
            out[hhmm] = prof["analog_mV" if mode == "Analog Raw" else "photon_MHz"].to_numpy(float)
        else:
            col = {"Photon DT": "photon_deadtime_corr_MHz",
                   "Analog Scaled": "analog_scaled_MHz",
                   "Glue": "glued_profile_MHz",
                   "NRB": "nrb"}[mode]
            out[hhmm] = prof[col].to_numpy(float)
        return out

    def _plot_glue_overlay(self, hhmm):
        prof, meta = self._build_profile_for_plot(hhmm)
        r = prof["range_m"].to_numpy(float)
        ph_dt = prof["photon_deadtime_corr_MHz"].to_numpy(float)
        an_sc = prof["analog_scaled_MHz"].to_numpy(float)
        glued = prof["glued_profile_MHz"].to_numpy(float)

        def _plot_finite(x, y, **kw):
            m = np.isfinite(x) & np.isfinite(y)
            if m.any():
                self.ax2.plot(x[m], y[m], **kw)

        _plot_finite(r, ph_dt, color=theme.NAVY, linewidth=1.0, alpha=0.85, label="Photon DT")
        _plot_finite(r, an_sc, color=theme.GREEN, linewidth=1.0, linestyle="--", alpha=0.85, label="Scaled Analog")
        _plot_finite(r, glued, color=theme.ORANGE, linewidth=1.8, label="Glued")

        min_tog = float(meta.get("min_toggle_rate", np.nan))
        max_tog = float(meta.get("max_toggle_rate", np.nan))
        r1 = float(meta.get("blend_r1_used_m", np.nan))
        r2 = float(meta.get("blend_r2_used_m", np.nan))
        if np.isfinite(min_tog):
            self.ax2.axhline(min_tog, color=theme.TEXT_MUTED, linestyle=":", linewidth=0.9,
                             alpha=0.7, label=f"min toggle = {min_tog:g}")
        if np.isfinite(max_tog):
            self.ax2.axhline(max_tog, color=theme.TEXT_MUTED, linestyle=":", linewidth=0.9,
                             alpha=0.7, label=f"max toggle = {max_tog:g}")
        if np.isfinite(r1):
            self.ax2.axvline(r1, color=theme.BROWN, linestyle="--", linewidth=0.9,
                             alpha=0.85, label=f"r1 = {r1:.0f} m")
        if np.isfinite(r2):
            self.ax2.axvline(r2, color=theme.RED, linestyle="--", linewidth=0.9,
                             alpha=0.85, label=f"r2 = {r2:.0f} m")

        glue_mode_txt = str(meta.get("glue_mode", "")) or str(meta.get("gluing_mode", ""))
        self.ax2.set_title(self.chart_title_var.get() or f"Glue Overlay · {hhmm} · {glue_mode_txt}")

    def refresh_plot(self):
        times = self._selected_times()
        if not times:
            return
        self.ax2.clear()
        mode = self.plot_mode.get()
        if mode == "Glue Overlay":
            try:
                self._plot_glue_overlay(times[0])
            except Exception as e:
                self.ax2.set_title(f"Error: {e}")
        else:
            gate_nrb = bool(self.snr_gate.get()) and mode == "NRB"
            trusted_tops = []
            for hhmm in times:
                try:
                    df = self._build_plot_df(hhmm)
                    rx = df["Range (m)"].to_numpy(float)
                    y = df[hhmm].to_numpy(float)
                    m = np.isfinite(rx) & np.isfinite(y)
                    if m.any():
                        self.ax2.plot(rx[m], y[m], linewidth=1.3, label=hhmm)
                        if gate_nrb:
                            # NRB is masked above the SNR-trusted range → the last
                            # finite bin marks that top; annotate it.
                            trusted_tops.append(float(np.nanmax(rx[m])))
                except Exception as e:
                    self.ax2.set_title(str(e))
            for i, xt in enumerate(trusted_tops):
                if np.isfinite(xt):
                    self.ax2.axvline(xt, color=theme.TEXT_MUTED, ls="--", lw=0.9, alpha=0.7,
                                     label="SNR-trusted top" if i == 0 else None)
            self.ax2.set_title(self.chart_title_var.get()
                               or f"{self.data_source.get()} · {mode}")
        self.ax2.set_xlabel(self.x_title_var.get() or "Range (m)")
        self.ax2.set_ylabel(self.y_title_var.get() or "Signal")
        self.ax2.grid(True, alpha=0.3)
        if mode == "Glue Overlay" or len(times) > 1:
            self.ax2.legend(fontsize=8, loc="best")
        self.apply_axes(redraw=False)
        self.fig2.tight_layout()
        self.canvas2.draw_idle()

    @staticmethod
    def _parse_lim(s):
        s = s.strip()
        return None if s == "" else float(s)

    def apply_axes(self, redraw: bool = True):
        try:
            xmin = self._parse_lim(self.xmin_var.get())
            xmax = self._parse_lim(self.xmax_var.get())
            ymin = self._parse_lim(self.ymin_var.get())
            ymax = self._parse_lim(self.ymax_var.get())
            if xmin is not None or xmax is not None:
                self.ax2.set_xlim(left=xmin, right=xmax)
            if ymin is not None or ymax is not None:
                self.ax2.set_ylim(bottom=ymin, top=ymax)
            if redraw:
                self.canvas2.draw_idle()
        except Exception:
            pass

    def auto_scale(self):
        for v in [self.xmin_var, self.xmax_var, self.ymin_var, self.ymax_var]:
            v.set("")
        self.ax2.relim()
        self.ax2.autoscale_view()
        self.canvas2.draw_idle()

    def save_png(self):
        out = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")])
        if out:
            self.fig2.savefig(out, dpi=150, bbox_inches="tight")
            self._log(f"Saved PNG: {out}")

    def save_csv(self):
        times = self._selected_times()
        if not times:
            messagebox.showinfo("No selection", "Select a time first.")
            return
        out = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not out:
            return
        try:
            df = self._build_plot_df(times[0])
            df.to_csv(out, index=False)
            self._log(f"Saved CSV: {out}")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def run(self):
        if not _HAS_NRB:
            messagebox.showerror("Missing", "nrb_engine.py not found.")
            return
        folder = self.folder.get().strip()
        out_path = self.out_path.get().strip()
        if not folder or not os.path.isdir(folder):
            messagebox.showerror("Error", "Choose a valid folder.")
            return
        if not out_path:
            messagebox.showerror("Error", "Choose output path.")
            return
        try:
            pd.to_datetime(self.date.get().strip())
            _parse_hhmm_text(self.start_time.get().strip(), field_name="Start time")
        except Exception as e:
            messagebox.showerror("Error", str(e))
            return

        self.run_btn.configure(state="disabled")
        self.progress.set(0.0); self.pb.set(0.0)
        self.status.set("Running…", "running")
        self._log("=== START ===")
        self._refresh_time_list()

        def progress_cb(v):
            self._safe(self.progress.set, v)
            self._safe(self.pb.set, max(0.0, min(1.0, v / 100.0)))

        def worker():
            try:
                # Build O(R) and A(R) once using the first .dat file's range axis
                # (all files share the same hardware → same correction functions).
                overlap_O_R = None
                afterpulse_A_R = None
                try:
                    first_file = next(Path(folder).glob(
                        self.pattern.get().strip() or "*.dat"))
                except StopIteration:
                    first_file = None

                if first_file is not None and self._overlap_mode_key() != "disabled":
                    try:
                        overlap_O_R = self._build_overlap_for_path(first_file)
                        if overlap_O_R is not None:
                            n_trust = int(np.sum(overlap_O_R >= float(self.overlap_o_min.get())))
                            self._safe(self._log,
                                       f"Overlap correction enabled: "
                                       f"{self._overlap_mode_key()} mode · "
                                       f"{n_trust}/{len(overlap_O_R)} bins trusted "
                                       f"(O >= {self.overlap_o_min.get():.2f})")
                    except Exception as e:
                        self._safe(self._log, f"[WARN] overlap setup: {e}")

                if first_file is not None and self._afterpulse_mode_key() != "disabled":
                    try:
                        afterpulse_A_R = self._build_afterpulse_for_path(first_file)
                        if afterpulse_A_R is not None:
                            self._safe(self._log,
                                       f"Afterpulse correction enabled: "
                                       f"{len(afterpulse_A_R)} bins · "
                                       f"A(R~10m) = {afterpulse_A_R[2]:.3e} MHz")
                    except Exception as e:
                        self._safe(self._log, f"[WARN] afterpulse setup: {e}")

                profile_df, qc_df, params_df = nrb_build_daily_profile_from_folder(
                    Path(folder),
                    date_str=self.date.get().strip(),
                    pattern=self.pattern.get().strip() or "*.dat",
                    out_path=Path(out_path),
                    start_time=self.start_time.get().strip(),
                    dr_m=float(self.bin_spacing_m.get()),
                    dead_time_ns=float(self.dead_time_ns.get()),
                    bg_mode=self.bg_mode.get().strip().lower(),
                    bg_start_m=float(self.bg_start_m.get()),
                    bg_end_m=float(self.bg_end_m.get()),
                    pretrigger_bins=int(self.pretrigger_bins.get()),
                    first_signal_bin=int(self.first_signal_bin.get()),
                    first_signal_range_m=float(self.first_signal_range_m.get()),
                    blend_r1_m=float(self.blend_r1_m.get()),
                    blend_r2_m=float(self.blend_r2_m.get()),
                    shift_mode="manual", bin_shift_bins=0,
                    sig_start_m=float(self.sig_start_m.get()),
                    sig_end_m=float(self.sig_end_m.get()),
                    min_toggle_rate=float(self.min_toggle_rate.get()),
                    max_toggle_rate=float(self.max_toggle_rate.get()),
                    auto_toggle_selector=bool(self.auto_toggle_selector.get()),
                    day_min_toggle_rate=float(self.day_min_toggle_rate.get()),
                    day_max_toggle_rate=float(self.day_max_toggle_rate.get()),
                    toggle_bg_switch_threshold_mhz=float(self.toggle_bg_switch_threshold_mhz.get()),
                    pretrigger_trim_bins=int(self.pretrigger_trim_bins.get()),
                    energy_mj=float(self.energy_mj.get()),
                    auto_blend=bool(self.auto_blend.get()),
                    gluing_mode=self._gluing_mode_str(),
                    min_range_m=float(self.min_range_m.get()),
                    overlap_O_R=overlap_O_R,
                    overlap_O_min=float(self.overlap_o_min.get()),
                    afterpulse_A_R=afterpulse_A_R,
                    snr_gate=bool(self.snr_gate.get()),
                    snr_min=float(self.snr_min.get()),
                    exclude_saturated=bool(self.exclude_saturated.get()),
                    strict=bool(self.strict.get()),
                    logger=self._safe_log,
                    progress_cb=progress_cb,
                )
                self._latest_profile_df = profile_df
                ts_cols = [pd.Timestamp(c) for c in profile_df.columns[1:]
                           if pd.notna(pd.to_datetime(c, errors="coerce"))]
                interval_min = _infer_interval_minutes(ts_cols)
                self._safe(self._log, f"Profiles used: {len(ts_cols)}")
                if interval_min is not None:
                    self._safe(self._log, f"Inferred interval: {interval_min:g} min")
                self._safe(self._log, f"[OK] Saved: {Path(out_path).resolve()}")
                self._safe(self.status.set, "Done", "ok")
                self._safe(self.progress.set, 100.0); self._safe(self.pb.set, 1.0)
                self._safe(self.app_state.set_step2, str(Path(out_path).resolve()))
                self._safe(self._refresh_time_list)
                self._safe(messagebox.showinfo, "Step 2 Complete", f"Saved:\n{out_path}")
            except Exception as e:
                self._safe(self._log, f"[FAILED] {e}")
                self._safe(self.status.set, "Failed", "error")
                self._safe(messagebox.showerror, "Failed", str(e))
            finally:
                self._safe(self.run_btn.configure, state="normal")
                self._safe(self._log, "=== END ===")

        threading.Thread(target=worker, daemon=True).start()


# ═════════════════════════════════════════════════════════════════════════════
# Step 3 Page  –  ALT Calculator
# ═════════════════════════════════════════════════════════════════════════════
# auto_no_mpl needs no MPL window at all (its own low-pass + Haar window, 300-4000 m);
# median |ALT - MPL PBL| 209 m against 90 m for the MPL-guided modes, so it is the
# fallback for slots the MPL does not cover.
DETECTION_MODES = ["dual", "mpl_guided", "nrb_profile", "auto_no_mpl"]


class Step3Page(ctk.CTkFrame):
    def __init__(self, master, app_state: AppState):
        super().__init__(master, fg_color="transparent")
        self.app_state = app_state

        self.engine_path = tk.StringVar(value=self._auto_engine())
        self.nrb_path = tk.StringVar()
        self.nrb_sheet = tk.StringVar()
        self.rmin_path = tk.StringVar()
        self.rmin_sheet = tk.StringVar()
        self.out_path = tk.StringVar()
        self.tol_min = tk.StringVar(value="3")
        self.min_valid_frac = tk.StringVar(value="0.50")
        self.min_valid_bins = tk.StringVar(value="50")
        self.detection_mode = tk.StringVar(value="dual")
        self.profile_rmin = tk.StringVar(value="0")
        self.profile_rmax = tk.StringVar(value="4000")
        self.tol_m = tk.StringVar(value="250")  # HWCT Haar half-window (m)
        # ── Track 3 — Cloud detection ───────────────────────────────────────
        self.cloud_detect_enable = tk.BooleanVar(value=False)
        # NRB-magnitude cloud cap = primary guard so ALT is not mistaken for a
        # (water OR ice) cloud edge. ON by default; the surface-BL guard makes it
        # a no-op on clean profiles. Uses the cloud_threshold below.
        self.nrb_cloud_cap = tk.BooleanVar(value=True)
        self.cloud_threshold = tk.StringVar(value="0.3")
        self.cloud_min_thickness = tk.StringVar(value="100")
        self.cloud_max_layers = tk.StringVar(value="3")
        # SNR-trusted-range cap: keep the ALT search out of the noise floor.
        # Reads the "SNR" sheet from the NRB workbook (Depol/Step-2 output).
        # run the same ALT detector on the MPL's own NRB (like-for-like comparison)
        self.same_method_mpl = tk.BooleanVar(value=True)
        self.snr_cap = tk.BooleanVar(value=True)
        self.snr_cap_min = tk.StringVar(value="3.0")
        # ── Track 2 — Depolarization aid (from Step 6) ──────────────────────
        self.depol_file = tk.StringVar(value="")
        self.depol_cloud_screen = tk.BooleanVar(value=False)
        self.depol_ice_thr = tk.StringVar(value="0.35")
        self.depol_confirm = tk.BooleanVar(value=False)
        self.depol_confirm_tol = tk.StringVar(value="300")
        # two layer tops (ALT_lower_m / ALT_upper_m) + delta of each layer — new columns only
        self.alt_two_layer = tk.BooleanVar(value=False)

        self._build_ui()
        app_state.register_cb(self._on_state_change)

    @staticmethod
    def _auto_engine() -> str:
        for name in ENGINE_CANDIDATES:
            p = os.path.join(_DIR, name)
            if os.path.exists(p):
                return p
        return ""

    def _on_state_change(self):
        """Auto-populate paths when upstream steps complete."""
        if self.app_state.step2_output and not self.nrb_path.get():
            self.nrb_path.set(self.app_state.step2_output)
            self.load_nrb_sheets()
        if self.app_state.step1_output and not self.rmin_path.get():
            self.rmin_path.set(self.app_state.step1_output)
            self.load_rmin_sheets()
        # Auto-chain: Depolarization (Step 3) output → ALT depol aid field
        if getattr(self.app_state, "depol_output", None) and not self.depol_file.get().strip():
            self.depol_file.set(self.app_state.depol_output)
            self.depol_confirm.set(True)   # turn the cross-check on by default once δ is available

    # ── Layout ─────────────────────────────────────────────────────────────
    def _build_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        header = PageHeader(
            self,
            title="Step 4 · ALT Calculator",
            subtitle="NRB profile → Aerosol Layer Top, with optional MPL-guided rmin/rmax",
            badge=("FFT + HWCT", "navy"),
        )
        header.grid(row=0, column=0, sticky="ew", pady=(0, 16))

        # Resizable split
        self.paned = tk.PanedWindow(
            self, orient="horizontal", bg=theme.APP_BG,
            sashrelief="flat", sashwidth=8, sashpad=0, bd=0, showhandle=False,
        )
        self.paned.grid(row=1, column=0, sticky="nsew")

        # ── Left pane: form ────────────────────────────────────────────────
        left_pane = tk.Frame(self.paned, bg=theme.APP_BG, bd=0, highlightthickness=0)
        left_pane.grid_columnconfigure(0, weight=1)
        left_pane.grid_rowconfigure(0, weight=1)
        self.paned.add(left_pane, minsize=400, width=620, stretch="always")

        left = ctk.CTkScrollableFrame(left_pane, fg_color="transparent")
        left.grid(row=0, column=0, sticky="nsew")
        left.grid_columnconfigure(0, weight=1)

        self._build_engine_card(left).grid(row=0, column=0, sticky="ew", pady=(0, 12), padx=(0, 10))
        self._build_nrb_card(left).grid(row=1, column=0, sticky="ew", pady=(0, 12), padx=(0, 10))
        self._build_rmin_card(left).grid(row=2, column=0, sticky="ew", pady=(0, 12), padx=(0, 10))
        self._build_output_card(left).grid(row=3, column=0, sticky="ew", pady=(0, 12), padx=(0, 10))
        self._build_options_card(left).grid(row=4, column=0, sticky="ew", pady=(0, 12), padx=(0, 10))
        self._build_run_card(left).grid(row=5, column=0, sticky="ew", padx=(0, 10))

        # ── Right pane: console + status ───────────────────────────────────
        right_pane = tk.Frame(self.paned, bg=theme.APP_BG, bd=0, highlightthickness=0)
        right_pane.grid_columnconfigure(0, weight=1)
        right_pane.grid_rowconfigure(0, weight=1)
        self.paned.add(right_pane, minsize=380, stretch="always")

        right = ctk.CTkFrame(right_pane, fg_color="transparent")
        right.grid(row=0, column=0, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(0, weight=1)

        self.console = ConsoleLog(right, title="Console Log")
        self.console.grid(row=0, column=0, sticky="nsew", pady=(0, 8))

        self.status = StatusBar(right)
        self.status.grid(row=1, column=0, sticky="ew", pady=(4, 0))

    # ── Card builders ──────────────────────────────────────────────────────
    def _build_engine_card(self, parent) -> "Card":
        card = Card(parent, title="ALT Engine Script", icon="🔧")
        body = card.body
        body.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            body, text="Python engine file (pbl_engine.py)",
            font=theme.F_SMALL, text_color=theme.TEXT_SECONDARY, anchor="w",
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 4))
        ctk.CTkEntry(body, textvariable=self.engine_path, **theme.input_style()).grid(
            row=1, column=0, sticky="ew", padx=(0, 8))
        ctk.CTkButton(
            body, text="Browse…", command=self.pick_engine, width=100,
            **theme.secondary_button_style(),
        ).grid(row=1, column=1)
        if not self.engine_path.get():
            ctk.CTkLabel(
                body, text="⚠  Engine not found. Browse to pbl_engine.py",
                font=theme.F_TINY, text_color=theme.RED, anchor="w",
            ).grid(row=2, column=0, columnspan=2, sticky="w", pady=(4, 0))
        return card

    def _build_nrb_card(self, parent) -> "Card":
        card = Card(parent, title="NRB Excel File", icon="📊")
        body = card.body
        body.grid_columnconfigure(0, weight=1)
        ctk.CTkEntry(body, textvariable=self.nrb_path, **theme.input_style()).grid(
            row=0, column=0, sticky="ew", padx=(0, 8))
        ctk.CTkButton(
            body, text="Browse…", command=self.pick_nrb, width=100,
            **theme.secondary_button_style(),
        ).grid(row=0, column=1)

        row2 = ctk.CTkFrame(body, fg_color="transparent")
        row2.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        row2.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(row2, text="Sheet:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=0, padx=(0, 8))
        self.nrb_combo = ctk.CTkOptionMenu(
            row2, variable=self.nrb_sheet, values=[""], width=300,
            fg_color=theme.CARD_BG, button_color=theme.CARD_BG, button_hover_color=theme.CREAM_SOFT,
            text_color=theme.TEXT_PRIMARY, dropdown_fg_color=theme.CARD_BG,
            dropdown_text_color=theme.TEXT_PRIMARY, dropdown_hover_color=theme.CREAM,
            corner_radius=theme.RADIUS_INPUT, height=32, font=theme.F_BODY,
        )
        self.nrb_combo.grid(row=0, column=1, sticky="w")
        ctk.CTkButton(
            row2, text="↻ Reload", command=self.load_nrb_sheets,
            **theme.ghost_button_style(width=90, height=32),
        ).grid(row=0, column=2, padx=(8, 0))
        return card

    def _build_rmin_card(self, parent) -> "Card":
        card = Card(parent, title="MPL rmin-rmax Excel (optional for nrb_profile mode)", icon="📐")
        body = card.body
        body.grid_columnconfigure(0, weight=1)
        ctk.CTkEntry(body, textvariable=self.rmin_path, **theme.input_style()).grid(
            row=0, column=0, sticky="ew", padx=(0, 8))
        ctk.CTkButton(
            body, text="Browse…", command=self.pick_rmin, width=100,
            **theme.secondary_button_style(),
        ).grid(row=0, column=1)

        row2 = ctk.CTkFrame(body, fg_color="transparent")
        row2.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        row2.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(row2, text="Sheet:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=0, padx=(0, 8))
        self.rmin_combo = ctk.CTkOptionMenu(
            row2, variable=self.rmin_sheet, values=[""], width=300,
            fg_color=theme.CARD_BG, button_color=theme.CARD_BG, button_hover_color=theme.CREAM_SOFT,
            text_color=theme.TEXT_PRIMARY, dropdown_fg_color=theme.CARD_BG,
            dropdown_text_color=theme.TEXT_PRIMARY, dropdown_hover_color=theme.CREAM,
            corner_radius=theme.RADIUS_INPUT, height=32, font=theme.F_BODY,
        )
        self.rmin_combo.grid(row=0, column=1, sticky="w")
        ctk.CTkButton(
            row2, text="↻ Reload", command=self.load_rmin_sheets,
            **theme.ghost_button_style(width=90, height=32),
        ).grid(row=0, column=2, padx=(8, 0))
        return card

    def _build_output_card(self, parent) -> "Card":
        card = Card(parent, title="Output", icon="💾")
        body = card.body
        body.grid_columnconfigure(0, weight=1)
        ctk.CTkEntry(body, textvariable=self.out_path, **theme.input_style()).grid(
            row=0, column=0, sticky="ew", padx=(0, 8))
        ctk.CTkButton(
            body, text="Save As…", command=self.pick_output, width=100,
            **theme.secondary_button_style(),
        ).grid(row=0, column=1)
        return card

    def _build_options_card(self, parent) -> "Card":
        card = Card(parent, title="Options", icon="⚙️")
        body = card.body
        body.grid_columnconfigure(0, weight=1)

        # Detection mode + NRB range row
        row1 = ctk.CTkFrame(body, fg_color="transparent")
        row1.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        row1.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(row1, text="ALT detection mode:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=0, padx=(0, 8))
        ctk.CTkOptionMenu(
            row1, variable=self.detection_mode, values=DETECTION_MODES, width=140,
            fg_color=theme.CARD_BG, button_color=theme.CARD_BG, button_hover_color=theme.CREAM_SOFT,
            text_color=theme.TEXT_PRIMARY, dropdown_fg_color=theme.CARD_BG,
            dropdown_text_color=theme.TEXT_PRIMARY, dropdown_hover_color=theme.CREAM,
            corner_radius=theme.RADIUS_INPUT, height=32, font=theme.F_BODY,
        ).grid(row=0, column=1, sticky="w")

        # NRB range row
        row2 = ctk.CTkFrame(body, fg_color="transparent")
        row2.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        ctk.CTkLabel(row2, text="NRB profile range (m):", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=0, padx=(0, 8))
        ctk.CTkEntry(row2, textvariable=self.profile_rmin, width=80,
                     **theme.input_style()).grid(row=0, column=1, padx=(0, 4))
        ctk.CTkLabel(row2, text="to", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=2, padx=4)
        ctk.CTkEntry(row2, textvariable=self.profile_rmax, width=80,
                     **theme.input_style()).grid(row=0, column=3, padx=(4, 0))
        ctk.CTkLabel(row2, text="HWCT tol_m (m):", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=4, padx=(20, 8))
        ctk.CTkEntry(row2, textvariable=self.tol_m, width=80,
                     **theme.input_style()).grid(row=0, column=5)
        ctk.CTkLabel(row2, text="Haar step half-window — broad BL top ~250, sharp edge ~25",
                     font=theme.F_TINY, text_color=theme.TEXT_MUTED).grid(
            row=1, column=0, columnspan=6, sticky="w", pady=(3, 0))

        # Numerical options row
        row3 = ctk.CTkFrame(body, fg_color="transparent")
        row3.grid(row=2, column=0, sticky="ew")
        for i in range(3):
            row3.grid_columnconfigure(i, weight=1)
        FieldRow(row3, "Tol (min)", self.tol_min).grid(row=0, column=0, sticky="ew", padx=(0, 6))
        FieldRow(row3, "min_valid_frac", self.min_valid_frac).grid(row=0, column=1, sticky="ew", padx=3)
        FieldRow(row3, "min_valid_bins", self.min_valid_bins).grid(row=0, column=2, sticky="ew", padx=(6, 0))

        # Checkbox helper + style (used by the cloud / depol sections below).
        check_kw = dict(
            font=theme.F_SMALL, text_color=theme.TEXT_PRIMARY,
            fg_color=theme.ORANGE, hover_color=theme.ORANGE_HOVER,
            border_color=theme.BORDER, checkmark_color="#fff",
            corner_radius=4, border_width=2,
            onvalue=True, offvalue=False,
        )

        def _add_cb(parent, text, var, **pack_kw):
            """Create CTkCheckBox and sync its visual state to the variable's
            initial value (workaround for CTkCheckBox not honouring BooleanVar
            initial value when created)."""
            cb = ctk.CTkCheckBox(parent, text=text, variable=var, **check_kw)
            cb.pack(**pack_kw)
            if bool(var.get()):
                cb.select()
            else:
                cb.deselect()
            return cb

        # ── Cloud detection (Track 3) ──────────────────────────────────────
        ctk.CTkLabel(
            body, text="CLOUD DETECTION (Track 3) — cap ALT below clouds + 'Cloud_results'",
            font=(theme.FONT_FAMILY, 10, "bold"),
            text_color=theme.TEXT_MUTED, anchor="w",
        ).grid(row=8, column=0, sticky="ew", pady=(12, 4))

        # NRB-magnitude cloud cap = primary guard (catches water + ice clouds)
        cd_row0 = ctk.CTkFrame(body, fg_color="transparent")
        cd_row0.grid(row=9, column=0, sticky="ew", pady=(0, 2))
        _add_cb(cd_row0, "Cap ALT search below the lowest cloud (detector v2: ≥4× signal jump)",
                self.nrb_cloud_cap, side="left")

        # Enable + threshold row (shared NRB threshold for cap + detection)
        cd_row1 = ctk.CTkFrame(body, fg_color="transparent")
        cd_row1.grid(row=10, column=0, sticky="ew", pady=(0, 4))
        _add_cb(cd_row1, "Also list layers (Cloud_results) — NRB threshold:",
                self.cloud_detect_enable, side="left")
        ctk.CTkEntry(cd_row1, textvariable=self.cloud_threshold, width=70,
                     **theme.input_style()).pack(side="left", padx=(8, 4))
        ctk.CTkLabel(cd_row1, text="(legacy detector only; v2 ignores it)",
                     font=theme.F_TINY, text_color=theme.TEXT_MUTED).pack(side="left")

        # Thickness + max layers row
        cd_row2 = ctk.CTkFrame(body, fg_color="transparent")
        cd_row2.grid(row=11, column=0, sticky="ew", pady=(4, 0))
        ctk.CTkLabel(cd_row2, text="Min thickness (m):",
                     font=theme.F_SMALL, text_color=theme.TEXT_SECONDARY).pack(side="left")
        ctk.CTkEntry(cd_row2, textvariable=self.cloud_min_thickness, width=70,
                     **theme.input_style()).pack(side="left", padx=(4, 12))
        ctk.CTkLabel(cd_row2, text="Max layers per profile:",
                     font=theme.F_SMALL, text_color=theme.TEXT_SECONDARY).pack(side="left")
        ctk.CTkEntry(cd_row2, textvariable=self.cloud_max_layers, width=70,
                     **theme.input_style()).pack(side="left", padx=(4, 0))

        # ── Depolarization aid (Track 2) ───────────────────────────────────
        ctk.CTkLabel(
            body, text="DEPOLARIZATION AID (Track 2) — use δ from Step 6 to help ALT",
            font=(theme.FONT_FAMILY, 10, "bold"),
            text_color=theme.TEXT_MUTED, anchor="w",
        ).grid(row=12, column=0, sticky="ew", pady=(12, 4))

        dp_row0 = ctk.CTkFrame(body, fg_color="transparent")
        dp_row0.grid(row=13, column=0, sticky="ew", pady=(0, 4))
        dp_row0.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(dp_row0, text="Depol workbook (Step 6 output, optional):",
                     font=theme.F_SMALL, text_color=theme.TEXT_SECONDARY).grid(
            row=0, column=0, sticky="w", columnspan=2)
        ctk.CTkEntry(dp_row0, textvariable=self.depol_file, **theme.input_style()).grid(
            row=1, column=0, sticky="ew", padx=(0, 8), pady=(2, 0))
        ctk.CTkButton(dp_row0, text="Browse…", command=self._pick_depol, width=90,
                      **theme.secondary_button_style(height=34, font=theme.F_SMALL)).grid(
            row=1, column=1, pady=(2, 0))

        dp_row1 = ctk.CTkFrame(body, fg_color="transparent")
        dp_row1.grid(row=14, column=0, sticky="ew", pady=(4, 0))
        _add_cb(dp_row1, "Cloud screen (cap below ice cloud) — δ ice thr:",
                self.depol_cloud_screen, side="left")
        ctk.CTkEntry(dp_row1, textvariable=self.depol_ice_thr, width=60,
                     **theme.input_style()).pack(side="left", padx=(8, 4))

        dp_row2 = ctk.CTkFrame(body, fg_color="transparent")
        dp_row2.grid(row=15, column=0, sticky="ew", pady=(4, 0))
        _add_cb(dp_row2, "Confirm edge (δ-based ALT cross-check) — tol (m):",
                self.depol_confirm, side="left")
        ctk.CTkEntry(dp_row2, textvariable=self.depol_confirm_tol, width=60,
                     **theme.input_style()).pack(side="left", padx=(8, 4))
        _add_cb(dp_row2, "Two layer tops + δ + layer names (S5)", self.alt_two_layer, side="left")

        # ── Same-method comparison against the MPL ─────────────────────────
        ctk.CTkLabel(
            body, text="COMPARISON — run this same detector on the MPL's own NRB",
            font=(theme.FONT_FAMILY, 10, "bold"),
            text_color=theme.TEXT_MUTED, anchor="w",
        ).grid(row=14, column=0, sticky="ew", pady=(12, 4))
        sm_row = ctk.CTkFrame(body, fg_color="transparent")
        sm_row.grid(row=15, column=0, sticky="ew", pady=(0, 2))
        _add_cb(sm_row, "Also compute ALT from the MPL NRB with the same settings (like-for-like)",
                self.same_method_mpl, side="left")
        ctk.CTkLabel(
            body,
            text="Our ALT is the aerosol-layer top from the Haar wavelet covariance of NRB; "
                 "SigmaMPL's PBL uses its own wavelet settings (SigmaMPL manual p. 25), so the two "
                 "answer different questions and differ by ~90 m at night. Running our detector on "
                 "the MPL's NRB isolates the instrument from the algorithm. Adds the columns "
                 "ALT_same_method_MPL_m and Delta_ALT_ours_minus_MPLdata_m; uses the MPL workbook "
                 "chosen above (sheet copol_nrb_norm).",
            font=theme.F_TINY, text_color=theme.TEXT_MUTED, anchor="w",
            wraplength=520, justify="left",
        ).grid(row=15, column=0, sticky="ew", pady=(22, 0))

        # ── Signal quality (SNR-trusted-range cap) ─────────────────────────
        ctk.CTkLabel(
            body, text="SIGNAL QUALITY — keep the ALT search out of the noise floor",
            font=(theme.FONT_FAMILY, 10, "bold"),
            text_color=theme.TEXT_MUTED, anchor="w",
        ).grid(row=16, column=0, sticky="ew", pady=(12, 4))
        sq_row = ctk.CTkFrame(body, fg_color="transparent")
        sq_row.grid(row=17, column=0, sticky="ew", pady=(0, 2))
        _add_cb(sq_row, "Cap ALT search at SNR-trusted range (from the NRB 'SNR' sheet) — min SNR:",
                self.snr_cap, side="left")
        ctk.CTkEntry(sq_row, textvariable=self.snr_cap_min, width=60,
                     **theme.input_style()).pack(side="left", padx=(8, 4))
        ctk.CTkLabel(
            body,
            text="Above the SNR-trusted top the profile is noise×R², so any layer there is "
                 "spurious. Reads the SNR sheet the NRB/Depol workbook already writes; no "
                 "extra file needed. Complements the cloud caps (this guards the noise floor).",
            font=theme.F_TINY, text_color=theme.TEXT_MUTED, anchor="w",
            wraplength=520, justify="left",
        ).grid(row=18, column=0, sticky="w", pady=(0, 4))

        return card

    def _pick_depol(self):
        p = filedialog.askopenfilename(
            title="Depol workbook (Step 6 output)",
            filetypes=[("Excel", "*.xlsx *.xls")])
        if p:
            self.depol_file.set(p)

    def _build_run_card(self, parent) -> "Card":
        card = Card(parent)
        body = card.body
        body.grid_columnconfigure(0, weight=1)
        self.run_btn = ctk.CTkButton(
            body, text="▶  Calculate ALT", command=self.run_pbl,
            **theme.primary_button_style(width=240),
        )
        self.run_btn.grid(row=0, column=0, sticky="w")
        return card

    # ── Helpers ────────────────────────────────────────────────────────────
    def _log(self, msg): self.console.log(msg)

    def _safe(self, fn, *a, **kw):
        self.after(0, lambda: fn(*a, **kw))

    # ── Pickers ────────────────────────────────────────────────────────────
    def pick_engine(self):
        p = filedialog.askopenfilename(title="Select engine", filetypes=[("Python", "*.py")])
        if p:
            self.engine_path.set(p)

    def pick_nrb(self):
        p = filedialog.askopenfilename(title="NRB Excel", filetypes=[("Excel", "*.xlsx *.xls")])
        if not p:
            return
        self.nrb_path.set(p)
        self.load_nrb_sheets()
        if not self.out_path.get():
            self.out_path.set(os.path.join(
                os.path.dirname(p),
                f"ALT_{os.path.splitext(os.path.basename(p))[0]}.xlsx",
            ))

    def pick_rmin(self):
        p = filedialog.askopenfilename(title="rmin-rmax Excel", filetypes=[("Excel", "*.xlsx *.xls")])
        if not p:
            return
        self.rmin_path.set(p)
        self.load_rmin_sheets()

    def pick_output(self):
        p = filedialog.asksaveasfilename(defaultextension=".xlsx", filetypes=[("Excel", "*.xlsx")])
        if p:
            self.out_path.set(p)

    def load_nrb_sheets(self):
        p = self.nrb_path.get().strip()
        if not p:
            return
        try:
            sheets = list(pd.ExcelFile(p).sheet_names)
            self.nrb_combo.configure(values=sheets if sheets else [""])
            self.nrb_sheet.set(PREF_NRB_SHEET if PREF_NRB_SHEET in sheets else (sheets[0] if sheets else ""))
            self._log(f"NRB sheets: {sheets}")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def load_rmin_sheets(self):
        p = self.rmin_path.get().strip()
        if not p:
            return
        try:
            sheets = list(pd.ExcelFile(p).sheet_names)
            self.rmin_combo.configure(values=sheets if sheets else [""])
            self.rmin_sheet.set(PREF_RMIN_SHEET if PREF_RMIN_SHEET in sheets else (sheets[0] if sheets else ""))
            self._log(f"rmin sheets: {sheets}")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    # ── Run ────────────────────────────────────────────────────────────────
    def run_pbl(self):
        engine = self.engine_path.get().strip()
        nrb = self.nrb_path.get().strip()
        nrb_sheet = self.nrb_sheet.get().strip()
        rmin = self.rmin_path.get().strip()
        rmin_sheet = self.rmin_sheet.get().strip()
        out = self.out_path.get().strip()
        det_mode = self.detection_mode.get().strip() or "dual"
        need_rmin = det_mode in ("mpl_guided", "dual")

        for msg, cond in [
            ("Select engine.", not engine or not os.path.exists(engine)),
            ("NRB file not found.", not nrb or not os.path.exists(nrb)),
            ("rmin-rmax file not found for MPL-guided / dual mode.",
                need_rmin and (not rmin or not os.path.exists(rmin))),
            ("Select NRB sheet.", not nrb_sheet),
            ("Select rmin sheet for MPL-guided / dual mode.", need_rmin and not rmin_sheet),
            ("Specify output path.", not out),
        ]:
            if cond:
                messagebox.showerror("Input error", msg)
                return

        try:
            tol = float(self.tol_min.get())
            mvf = float(self.min_valid_frac.get())
            mvb = int(float(self.min_valid_bins.get()))
            prmin = float(self.profile_rmin.get())
            prmax = float(self.profile_rmax.get())
            tol_m_val = float(self.tol_m.get())
        except Exception:
            tol, mvf, mvb, prmin, prmax, tol_m_val = 3.0, 0.50, 50, 0.0, 4000.0, 250.0

        self.run_btn.configure(state="disabled")
        self.status.set("Running…", "running")
        self._log("=== RUN START ===")
        self._log(f"Engine: {engine}")

        def worker():
            tmp_path = None
            try:
                df_nrb = pd.read_excel(nrb, sheet_name=nrb_sheet).dropna(how="all").dropna(axis=1, how="all")
                if df_nrb.empty or df_nrb.shape[1] < 2:
                    raise ValueError("NRB sheet empty.")
                prof_cols = list(df_nrb.columns[1:])
                base_dates = pd.to_datetime(prof_cols, errors="coerce")
                base_dates = base_dates[~pd.isna(base_dates)]
                base_date = (
                    pd.Timestamp(base_dates[0]) if len(base_dates) > 0
                    else (_s3_guess_date(nrb) or _s3_guess_date(rmin) or pd.Timestamp.today())
                )
                slot_times = _s3_parse_times(prof_cols, pd.Timestamp(base_date))
                new_cols = [df_nrb.columns[0]] + [
                    pd.Timestamp(t).strftime("%Y-%m-%d %H:%M:%S") for t in slot_times
                ]
                df_nrb2 = df_nrb.copy()
                df_nrb2.columns = new_cols

                if rmin and os.path.exists(rmin):
                    df_rmin = pd.read_excel(rmin, sheet_name=rmin_sheet).dropna(how="all").dropna(axis=1, how="all")
                    if df_rmin.empty:
                        raise ValueError("rmin-rmax sheet empty.")
                    df_map = _s3_map_slots(df_rmin, slot_times, tol_min=tol)
                    matched = int(df_map["rmin"].notna().sum())
                else:
                    df_map = pd.DataFrame({
                        "Time": slot_times,
                        "Slot": [pd.Timestamp(t).strftime("%H:%M") for t in slot_times],
                        "PBL from MPL (m)": np.nan,
                        "rmin": np.nan,
                        "rmax": np.nan,
                        "MPL_Time": pd.NaT,
                        "dt_min": np.nan,
                    })
                    matched = 0
                self._safe(self._log, f"Matched MPL/rmin-rmax: {matched}/{len(slot_times)} slots")

                tmp_fd, tmp_path = tempfile.mkstemp(prefix="pbl_", suffix=".xlsx")
                os.close(tmp_fd)
                # Carry the SNR sheet across too: the engine reads --snr_sheet from
                # this temp workbook, and without it the SNR cap silently disabled
                # itself on every GUI run.
                df_snr2 = None
                try:
                    if "SNR" in pd.ExcelFile(nrb).sheet_names:
                        df_snr = pd.read_excel(nrb, sheet_name="SNR").dropna(how="all").dropna(axis=1, how="all")
                        if list(df_snr.columns[1:]) == list(df_nrb.columns[1:]):
                            df_snr2 = df_snr.copy()
                            df_snr2.columns = new_cols
                except Exception:
                    df_snr2 = None
                with pd.ExcelWriter(tmp_path, engine="openpyxl") as w:
                    df_nrb2.to_excel(w, sheet_name=PREF_NRB_SHEET, index=False)
                    df_map.to_excel(w, sheet_name=PREF_RMIN_SHEET, index=False)
                    if df_snr2 is not None:
                        df_snr2.to_excel(w, sheet_name="SNR", index=False)

                cmd = [
                    sys.executable, engine, "--nrb", tmp_path, "--sheet", PREF_NRB_SHEET,
                    "--rminrmax_sheet", PREF_RMIN_SHEET, "--out", out,
                    "--min_valid_frac", str(mvf), "--min_valid_bins", str(mvb),
                    "--detection_mode", det_mode,
                    *(["--mpl_nrb", rmin, "--mpl_nrb_sheet", "copol_nrb_norm"]
                      if bool(self.same_method_mpl.get()) and rmin and os.path.exists(rmin) else []),
                    "--profile_rmin", str(prmin), "--profile_rmax", str(prmax),
                    "--tol_m", str(tol_m_val),
                ]
                # Track 3 — Cloud detection flags
                try:
                    cd_thr = float(self.cloud_threshold.get())
                except Exception:
                    cd_thr = 0.3
                cap_on = bool(self.nrb_cloud_cap.get())
                cmd += ["--cloud_cap_method", "v2"]
                if cap_on:
                    cmd.append("--nrb_cloud_cap")
                if bool(self.cloud_detect_enable.get()):
                    cmd.append("--cloud_detect")
                    try:
                        cd_thick = float(self.cloud_min_thickness.get())
                    except Exception:
                        cd_thick = 100.0
                    try:
                        cd_max = int(float(self.cloud_max_layers.get()))
                    except Exception:
                        cd_max = 3
                    cmd += [
                        "--cloud_threshold", str(cd_thr),
                        "--cloud_min_thickness_m", str(cd_thick),
                        "--cloud_max_layers", str(cd_max),
                    ]
                elif cap_on:
                    # cap needs the threshold even when full cloud-detect is off
                    cmd += ["--cloud_threshold", str(cd_thr)]
                # ── Track 2: depolarization aid (optional) ───────────────────
                depf = self.depol_file.get().strip()
                if depf and os.path.isfile(depf):
                    cmd += ["--depol_file", depf, "--depol_sheet", "Depol_delta_v"]
                    if bool(self.depol_cloud_screen.get()):
                        cmd += ["--depol_cloud_screen",
                                "--depol_ice_thr", str(self.depol_ice_thr.get())]
                    if bool(self.depol_confirm.get()):
                        cmd += ["--depol_confirm",
                                "--depol_confirm_tol_m", str(self.depol_confirm_tol.get())]
                # two layer tops (the layer delta needs the depol file above)
                if bool(self.alt_two_layer.get()):
                    cmd.append("--two_layer")
                # ── Signal quality: SNR-trusted-range cap (reads the NRB 'SNR' sheet) ──
                if bool(self.snr_cap.get()):
                    cmd += ["--snr_cap", "--snr_sheet", "SNR",
                            "--snr_cap_min", str(self.snr_cap_min.get())]
                self._safe(self._log, "CMD: " + " ".join(cmd))
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.stdout:
                    self._safe(self._log, proc.stdout.strip())
                if proc.stderr:
                    self._safe(self._log, proc.stderr.strip())
                if proc.returncode == 0:
                    self._safe(self._log, "=== RUN OK ===")
                    self._safe(self.status.set, "Done", "ok")
                    self._safe(self.app_state.set_step3, str(Path(out).resolve()))
                    self._safe(messagebox.showinfo, "Step 3 Complete", f"Saved:\n{out}")
                else:
                    self._safe(self._log, "=== RUN FAILED ===")
                    self._safe(self.status.set, "Failed", "error")
                    self._safe(messagebox.showerror, "Failed", "See log for details.")
            except Exception as e:
                self._safe(self._log, f"[FAILED] {e}")
                self._safe(self.status.set, "Failed", "error")
                self._safe(messagebox.showerror, "Error", str(e))
            finally:
                try:
                    if tmp_path and os.path.exists(tmp_path):
                        os.remove(tmp_path)
                except Exception:
                    pass
                self._safe(self.run_btn.configure, state="normal")

        threading.Thread(target=worker, daemon=True).start()


# ═════════════════════════════════════════════════════════════════════════════
# Step 4 Page  –  RTI Visualizer
# ═════════════════════════════════════════════════════════════════════════════
# Preset figure sizes for "Save Figure PNG"
FIGSIZE_PRESETS = {
    "Auto (current canvas)": None,
    "Wide 14 × 10 (default)": (14.0, 10.0),
    "Square 12 × 12":         (12.0, 12.0),
    "Tall 12 × 14":           (12.0, 14.0),
    "Compact 10 × 8":         (10.0, 8.0),
    "A4 landscape 11.7 × 8.3": (11.69, 8.27),
    "A4 portrait 8.3 × 11.7": (8.27, 11.69),
    # Golden ratio φ=1.618 (landscape: width = short-side × φ), short side 6–12 in
    "Golden φ  9.71 × 6":    (9.71, 6.0),
    "Golden φ  11.33 × 7":   (11.33, 7.0),
    "Golden φ  12.94 × 8":   (12.94, 8.0),
    "Golden φ  14.56 × 9":   (14.56, 9.0),
    "Golden φ  16.18 × 10":  (16.18, 10.0),
    "Golden φ  17.80 × 11":  (17.80, 11.0),
    "Golden φ  19.42 × 12":  (19.42, 12.0),
    "Custom (W × H)":         "custom",
}


class FigsizeDialog(ctk.CTkToplevel):
    """Modal dialog to pick figure size before saving."""

    def __init__(self, master, default_choice: str = "Golden φ  9.71 × 6",
                 default_w: float = 9.71, default_h: float = 6.0,
                 default_dpi: int = 600):
        super().__init__(master)
        self.title("Save figure — size options")
        self.geometry("440x300")
        self.resizable(False, False)
        self.transient(master)
        self.configure(fg_color=theme.APP_BG)
        self.result: Optional[Tuple[float, float, int]] = None

        self.choice = tk.StringVar(value=default_choice)
        self.w_var = tk.StringVar(value=str(default_w))
        self.h_var = tk.StringVar(value=str(default_h))
        self.dpi_var = tk.StringVar(value=str(default_dpi))

        ctk.CTkLabel(
            self, text="Figure size", font=theme.F_H2,
            text_color=theme.TEXT_PRIMARY, anchor="w",
        ).pack(fill="x", padx=20, pady=(18, 4))

        ctk.CTkLabel(
            self,
            text="Pick a preset or set custom width × height (inches). "
                 "Higher DPI = sharper PNG but larger file.",
            font=theme.F_SMALL, text_color=theme.TEXT_SECONDARY,
            wraplength=400, justify="left",
        ).pack(fill="x", padx=20, pady=(0, 14))

        ctk.CTkOptionMenu(
            self, variable=self.choice, values=list(FIGSIZE_PRESETS.keys()),
            command=self._on_choice,
            fg_color=theme.CARD_BG, button_color=theme.CARD_BG,
            button_hover_color=theme.CREAM_SOFT,
            text_color=theme.TEXT_PRIMARY,
            dropdown_fg_color=theme.CARD_BG, dropdown_text_color=theme.TEXT_PRIMARY,
            dropdown_hover_color=theme.CREAM,
            corner_radius=theme.RADIUS_INPUT, height=36, width=400,
        ).pack(padx=20, pady=(0, 12))

        row = ctk.CTkFrame(self, fg_color="transparent")
        row.pack(fill="x", padx=20, pady=(0, 14))
        for col in range(3):
            row.grid_columnconfigure(col, weight=1)
        for i, (lbl, var) in enumerate([("Width (in)", self.w_var),
                                        ("Height (in)", self.h_var),
                                        ("DPI", self.dpi_var)]):
            FieldRow(row, lbl, var).grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 6, 0))

        btns = ctk.CTkFrame(self, fg_color="transparent")
        btns.pack(fill="x", padx=20, pady=(0, 18))
        ctk.CTkButton(
            btns, text="Cancel", command=self._cancel,
            **theme.secondary_button_style(width=120, height=36),
        ).pack(side="right", padx=(8, 0))
        ctk.CTkButton(
            btns, text="Save…", command=self._confirm,
            **theme.primary_button_style(width=140, height=36),
        ).pack(side="right")

        self._on_choice(default_choice)
        self.grab_set()
        self.wait_window(self)

    def _on_choice(self, value: str):
        size = FIGSIZE_PRESETS.get(value)
        if isinstance(size, tuple):
            self.w_var.set(str(size[0]))
            self.h_var.set(str(size[1]))

    def _confirm(self):
        try:
            w = float(self.w_var.get())
            h = float(self.h_var.get())
            dpi = int(float(self.dpi_var.get()))
            if w <= 0 or h <= 0 or dpi <= 0:
                raise ValueError
        except Exception:
            messagebox.showerror("Invalid input", "Width, height, and DPI must be positive numbers.", parent=self)
            return
        self.result = (w, h, dpi)
        self.destroy()

    def _cancel(self):
        self.result = None
        self.destroy()


class Step4Page(ctk.CTkFrame):
    def __init__(self, master, app_state: AppState):
        super().__init__(master, fg_color="transparent")
        self.app_state = app_state
        self._init_data()
        self._init_vars()
        self._build_ui()
        self._init_blank_plot()

    # ── State init ─────────────────────────────────────────────────────────
    def _init_data(self):
        self.proto_path = self.mpl_path = None
        self.proto_date = None
        self.r_proto = self.t_proto = self.t_labels_hhmm = self.t_list_labels = None
        self.Z_proto = self.r_mpl = self.t_mpl = self.Z_mpl = None
        # Channel matrices keyed by label (co / cross / δ), on their own r grid.
        # Populated when the workbook has NRB_cross / Depol_delta_v / MPL_crosspol.
        self._proto_mats = {}   # {"NRB parallel": Z, "NRB perpendicular": Z, "δ_v": Z}
        self._proto_sig = {}    # signal sheets: {"Analog_par": Z, "Glued_perp": Z, ...}
        self._mpl_mats = {}     # {"NRB parallel": Z, "NRB perpendicular": Z}
        self.match_idx = self.dt_min = self.Z_mpl_on_proto = None
        self.alt_df = self.alt_proto_by_slot = self.alt_mpl_by_slot = None
        self.alt_feature_by_slot = None   # ALT_feature per time slot (cloud/aerosol)
        self.r_proto_den_src = self.t_proto_den_src = self.Z_proto_den_src = None
        self.Z_proto_den = None
        self.Z_proto_snr = None   # prototype SNR curtain (from the "SNR" sheet)
        # Cloud detection (from Cloud_results sheet of ALT file)
        self.cloud_df = None
        self.cloud_base_by_slot = None  # dict {layer_index: ndarray[nT]}
        self.cloud_top_by_slot = None   # dict {layer_index: ndarray[nT]}
        self.cloud_max_layer = 0

    def _init_vars(self):
        self.date_str = tk.StringVar(value="")
        self.show_proto_var = tk.BooleanVar(value=True)
        self.show_mpl_var = tk.BooleanVar(value=True)
        self.show_profile_var = tk.BooleanVar(value=True)
        # Channel selectors (real values; co/cross/δ from the loaded workbook)
        self.proto_rti_source = tk.StringVar(value="NRB parallel")
        self.mpl_rti_source = tk.StringVar(value="NRB parallel")
        self.profile_source = tk.StringVar(value="Duo")
        self.profile_channels = tk.StringVar(value="Selected channel")
        self.profile_proto_mode_var = tk.StringVar(value="raw")
        self.show_alt_overlay_var = tk.BooleanVar(value=False)
        self.show_alt_compare_var = tk.BooleanVar(value=False)
        self.show_cloud_markers_var = tk.BooleanVar(value=False)
        self.show_cloud_panel_var = tk.BooleanVar(value=False)
        # RTI-as-lines: stacked vertical NRB profiles at each timestamp (the 5th
        # summary figure) shown live as its own panel. Default OFF.
        self.show_rti_lines_var = tk.BooleanVar(value=False)
        # SNR curtain: heatmap of the prototype photon SNR over range × time,
        # marking the trusted range across the day. Default OFF.
        self.show_snr_var = tk.BooleanVar(value=False)
        # X-axis date: ON = auto MM-DD when the span crosses days (default),
        # OFF = HH:MM only (some users prefer time-only labels for a 2-day plot).
        self.rti_show_date_var = tk.BooleanVar(value=True)
        # Graph title: ON = show (default). OFF = no title at all — for figures
        # going into a paper, where the caption lives below the figure instead.
        self.rti_show_title_var = tk.BooleanVar(value=True)
        self.max_dt_min_var = tk.StringVar(value="3")
        self.alt_path_var = tk.StringVar(value="")
        self.alt_proto_col = tk.StringVar(value=ALT_COL_PROTO_CHOICES[0])
        self.cmap_var = tk.StringVar(value="jet")
        self.interp_var = tk.StringVar(value="nearest")
        self.discrete_var = tk.BooleanVar(value=False)
        self.step_var = tk.StringVar(value="0.05")
        self.use_log_color_var = tk.BooleanVar(value=False)
        self.vmin_var = tk.DoubleVar(value=0.0)
        self.vmax_var = tk.DoubleVar(value=1.0)
        self.scale_mode_var = tk.StringVar(value="preset")
        self.rti_tickN_var = tk.StringVar(value="2")
        # RTI display starts at 120 m (real valid-NRB floor) — display crop only;
        # the workbook data is untouched. Applies to both Prototype and MPL RTI.
        # Top at 15 km (team request 2026-11-03): the Mini-MPL book reaches 15.02 km and
        # the prototype NRB 30 km. The auto run's picture archive uses these defaults too.
        self.rti_ymin_var = tk.StringVar(value="120")
        self.rti_ymax_var = tk.StringVar(value="15000")
        self.rti_ytick_var = tk.StringVar(value="1000")
        self.prof_xmin_var = tk.StringVar(value="0")
        self.prof_xmax_var = tk.StringVar(value="15000")
        self.prof_ymin_var = tk.StringVar(value="0")
        self.prof_ymax_var = tk.StringVar(value="1")
        self.prof_ytick_var = tk.StringVar(value="0.1")
        self.alt_tickN_var = tk.StringVar(value="2")
        # 15 km like every other height axis (team request 2026-11-03)
        self.alt_ymin_var = tk.StringVar(value="120")
        self.alt_ymax_var = tk.StringVar(value="15000")
        self.alt_ytick_var = tk.StringVar(value="1000")
        self.log_nrb_axis_var = tk.BooleanVar(value=False)
        self.log_base_var = tk.StringVar(value="10")
        # Titles hold the BASE name only; the date/time range is appended
        # automatically from the loaded data (see _title_with_date).
        self.title_rti_proto_var = tk.StringVar(value="Prototype")
        self.title_rti_mpl_var = tk.StringVar(value="Mini MPL")
        self.title_prof_var = tk.StringVar(value="Prototype VS Mini MPL")
        self.title_altcmp_var = tk.StringVar(value="Prototype VS Mini MPL")
        self.rti_xlabel_var = tk.StringVar(value="Time (Local time)")
        self.rti_ylabel_var = tk.StringVar(value="Height (m)")
        self.prof_xlabel_var = tk.StringVar(value="Height (m)")
        self.prof_ylabel_var = tk.StringVar(value="Normalized Relative Backscatter (a.u.)")
        self.alt_xlabel_var = tk.StringVar(value="Time (Local time)")
        # Editable legend names for the profile view (blank = auto label)
        self.proto_legend_prefix = tk.StringVar(value="Prototype")
        self.mpl_legend_prefix = tk.StringVar(value="Mini MPL")
        # Editable legend names for the ALT-compare panel (blank = auto label)
        self.alt_proto_legend = tk.StringVar(value="Prototype Aerosol Layer Top (ALT)")
        self.alt_mpl_legend = tk.StringVar(value="Mini MPL Aerosol Layer Top (ALT)")
        # Line style (Excel "Format Data Series") for Profile + ALT-compare lines.
        # Color blank = auto (matplotlib cycle, useful for multi-time profiles).
        self.proto_line_width = tk.StringVar(value="2.0")
        self.proto_line_color = tk.StringVar(value="#FF5632")
        self.proto_line_dash  = tk.StringVar(value="solid")
        self.mpl_line_width = tk.StringVar(value="2.0")
        self.mpl_line_color = tk.StringVar(value="#35375B")
        self.mpl_line_dash  = tk.StringVar(value="dashed")
        # Font controls for ALL Display axes (like a Word/Excel font toolbar).
        self.font_family = tk.StringVar(value="Times New Roman")
        self.font_bold = tk.BooleanVar(value=True)
        self.font_title_size = tk.StringVar(value="17")
        self.font_label_size = tk.StringVar(value="15")
        self.font_tick_size = tk.StringVar(value="12")
        self.font_legend_size = tk.StringVar(value="12")
        # Export colour mode: CMYK (print, saved as TIFF) vs RGB PNG.
        self.cmyk_var = tk.BooleanVar(value=True)
        self.alt_ylabel_var = tk.StringVar(value="Height (m)")
        self.cbar_label_var = tk.StringVar(value="Normalized Relative Backscatter (a.u.)")

    # ── UI build ───────────────────────────────────────────────────────────
    def _build_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        header = PageHeader(
            self,
            title="Step 6 · Display / Visualize",
            subtitle="Range-Time Intensity · Prototype vs Mini MPL · ALT overlay · drag the divider to resize panels",
            badge=("Final stage", "navy"),
        )
        header.grid(row=0, column=0, sticky="ew", pady=(0, 16))

        # Resizable split
        self.paned = tk.PanedWindow(
            self, orient="horizontal", bg=theme.APP_BG,
            sashrelief="flat", sashwidth=8, sashpad=0, bd=0, showhandle=False,
        )
        self.paned.grid(row=1, column=0, sticky="nsew")

        # ── Left pane: control cards (scrollable) ─────────────────────────
        left_pane = tk.Frame(self.paned, bg=theme.APP_BG, bd=0, highlightthickness=0)
        left_pane.grid_columnconfigure(0, weight=1)
        left_pane.grid_rowconfigure(0, weight=1)
        self.paned.add(left_pane, minsize=380, width=440, stretch="never")

        left = ctk.CTkScrollableFrame(left_pane, fg_color="transparent")
        left.grid(row=0, column=0, sticky="nsew")
        left.grid_columnconfigure(0, weight=1)

        row = 0
        self._build_load_card(left).grid(row=row, column=0, sticky="ew", pady=(0, 10), padx=(0, 10)); row += 1
        self._build_alt_card(left).grid(row=row, column=0, sticky="ew", pady=(0, 10), padx=(0, 10)); row += 1
        self._build_show_hide_card(left).grid(row=row, column=0, sticky="ew", pady=(0, 10), padx=(0, 10)); row += 1
        self._build_time_card(left).grid(row=row, column=0, sticky="ew", pady=(0, 10), padx=(0, 10)); row += 1
        self._build_save_card(left).grid(row=row, column=0, sticky="ew", pady=(0, 10), padx=(0, 10)); row += 1
        self._build_display_card(left).grid(row=row, column=0, sticky="ew", pady=(0, 10), padx=(0, 10)); row += 1
        self._build_axis_card(left).grid(row=row, column=0, sticky="ew", pady=(0, 10), padx=(0, 10)); row += 1
        self._build_titles_card(left).grid(row=row, column=0, sticky="ew", pady=(0, 10), padx=(0, 10)); row += 1
        self._build_line_style_card(left).grid(row=row, column=0, sticky="ew", pady=(0, 10), padx=(0, 10)); row += 1
        self._build_font_card(left).grid(row=row, column=0, sticky="ew", pady=(0, 10), padx=(0, 10)); row += 1

        # ── Right pane: figure + toolbar ──────────────────────────────────
        right_pane = tk.Frame(self.paned, bg=theme.APP_BG, bd=0, highlightthickness=0)
        right_pane.grid_columnconfigure(0, weight=1)
        right_pane.grid_rowconfigure(0, weight=1)
        self.paned.add(right_pane, minsize=600, stretch="always")

        plot_card = Card(right_pane, title="Visualization", icon="🖼")
        plot_card.grid(row=0, column=0, sticky="nsew")
        plot_card.body.grid_columnconfigure(0, weight=1)
        plot_card.body.grid_rowconfigure(0, weight=1)

        canvas_wrap = ctk.CTkFrame(
            plot_card.body, fg_color=theme.CARD_BG,
            corner_radius=theme.RADIUS_INPUT, border_width=1, border_color=theme.BORDER,
        )
        canvas_wrap.grid(row=0, column=0, sticky="nsew")
        canvas_wrap.grid_columnconfigure(0, weight=1)
        canvas_wrap.grid_rowconfigure(0, weight=1)

        self.fig = plt.Figure(figsize=(12, 8.5), facecolor=theme.CARD_BG)
        self._setup_axes()
        self.cbar1 = self.cbar2 = None
        self.im1 = self.im2 = None
        self.sel_lines = []
        self._mpl_cid = None
        self.canvas = FigureCanvasTkAgg(self.fig, master=canvas_wrap)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew", padx=4, pady=4)

        # matplotlib toolbar (native style — outside the card for visual breathing room)
        toolbar_wrap = tk.Frame(plot_card.body, bg=theme.CARD_BG)
        toolbar_wrap.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        self.toolbar = NavigationToolbar2Tk(self.canvas, toolbar_wrap, pack_toolbar=False)
        self.toolbar.configure(background=theme.CARD_BG)
        for child in self.toolbar.winfo_children():
            try:
                child.configure(background=theme.CARD_BG)
            except Exception:
                pass
        self.toolbar.update()
        self.toolbar.pack(side="left", fill="x")

        # Status row below toolbar
        self.status = StatusBar(plot_card.body)
        self.status.grid(row=2, column=0, sticky="ew", pady=(6, 0))

    # ── Cards ──────────────────────────────────────────────────────────────
    def _build_load_card(self, parent) -> "Card":
        card = Card(parent, title="Load Files", icon="📂")
        body = card.body
        body.grid_columnconfigure(0, weight=1)

        # Buttons row (3 wrap-friendly)
        br = ctk.CTkFrame(body, fg_color="transparent")
        br.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        for i in range(3):
            br.grid_columnconfigure(i, weight=1)
        ctk.CTkButton(
            br, text="Load Prototype", command=self.load_prototype,
            **theme.primary_button_style(height=34, font=theme.F_SMALL),
        ).grid(row=0, column=0, sticky="ew", padx=(0, 4))
        ctk.CTkButton(
            br, text="Load Folder", command=self.load_prototype_folder,
            **theme.secondary_button_style(height=34, font=theme.F_SMALL),
        ).grid(row=0, column=1, sticky="ew", padx=2)
        ctk.CTkButton(
            br, text="Load MPL", command=self.load_mpl,
            **theme.secondary_button_style(height=34, font=theme.F_SMALL),
        ).grid(row=0, column=2, sticky="ew", padx=(4, 0))

        # Match ± row
        ar = ctk.CTkFrame(body, fg_color="transparent")
        ar.grid(row=1, column=0, sticky="ew", pady=(2, 0))
        ar.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(ar, text="Match ±", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=0, padx=(0, 6))
        ctk.CTkEntry(ar, textvariable=self.max_dt_min_var, width=70,
                     **theme.input_style()).grid(row=0, column=1, sticky="w")
        ctk.CTkLabel(ar, text="min", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=2, padx=(4, 8))
        ctk.CTkButton(
            ar, text="↺ Re-align", command=self.align_and_refresh,
            **theme.ghost_button_style(width=110, height=32),
        ).grid(row=0, column=3, sticky="e")

        return card

    def _build_alt_card(self, parent) -> "Card":
        card = Card(parent, title="ALT Results", icon="📊")
        body = card.body
        body.grid_columnconfigure(0, weight=1)
        ctk.CTkEntry(body, textvariable=self.alt_path_var, **theme.input_style()).grid(
            row=0, column=0, sticky="ew", padx=(0, 8))
        ctk.CTkButton(
            body, text="Load ALT", command=self.load_alt, width=100,
            **theme.secondary_button_style(),
        ).grid(row=0, column=1)

        row2 = ctk.CTkFrame(body, fg_color="transparent")
        row2.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        ctk.CTkLabel(row2, text="Proto ALT column:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).pack(side="left", padx=(0, 6))
        self.alt_proto_combo = ctk.CTkOptionMenu(
            row2, variable=self.alt_proto_col, values=ALT_COL_PROTO_CHOICES,
            command=lambda _v: self.apply_alt_settings(),
            fg_color=theme.CARD_BG, button_color=theme.CARD_BG, button_hover_color=theme.CREAM_SOFT,
            text_color=theme.TEXT_PRIMARY, dropdown_fg_color=theme.CARD_BG,
            dropdown_text_color=theme.TEXT_PRIMARY, dropdown_hover_color=theme.CREAM,
            corner_radius=theme.RADIUS_INPUT, height=32, font=theme.F_BODY, width=200,
        )
        self.alt_proto_combo.pack(side="left")
        return card

    def _build_show_hide_card(self, parent) -> "Card":
        card = Card(parent, title="Show / Hide", icon="👁")
        body = card.body
        body.grid_columnconfigure(0, weight=1)
        items = [
            ("Prototype RTI", self.show_proto_var),
            ("Mini MPL RTI", self.show_mpl_var),
            ("RTI as lines (proto vs MPL)", self.show_rti_lines_var),
            ("SNR profile (proto, lines)", self.show_snr_var),
            ("Profile view", self.show_profile_var),
            ("ALT overlay (white line)", self.show_alt_overlay_var),
            ("ALT Compare (time series)", self.show_alt_compare_var),
            ("Cloud markers (on RTI)", self.show_cloud_markers_var),
            ("Cloud layers panel", self.show_cloud_panel_var),
            ("Show date (X-axis + title)", self.rti_show_date_var),
            ("Show graph title (off for paper)", self.rti_show_title_var),
        ]
        for i, (txt, var) in enumerate(items):
            cb = ctk.CTkCheckBox(
                body, text=txt, variable=var, command=self.refresh_all,
                font=theme.F_SMALL, text_color=theme.TEXT_PRIMARY,
                fg_color=theme.ORANGE, hover_color=theme.ORANGE_HOVER,
                border_color=theme.BORDER, checkmark_color="#fff",
                corner_radius=4, border_width=2,
                onvalue=True, offvalue=False,
            )
            cb.grid(row=i, column=0, sticky="w", pady=2)
            # Sync visual state to BooleanVar initial value
            cb.select() if bool(var.get()) else cb.deselect()

        # Channel selectors (co / cross / δ — populated from the loaded workbook)
        row = len(items)

        def _src_menu(label, var, cmd):
            nonlocal row
            ctk.CTkLabel(body, text=label, font=theme.F_SMALL,
                         text_color=theme.TEXT_SECONDARY, anchor="w").grid(
                row=row, column=0, sticky="w", pady=(8, 0)); row += 1
            m = ctk.CTkOptionMenu(
                body, variable=var, values=["NRB parallel"], command=lambda _v: cmd(),
                fg_color=theme.CARD_BG, button_color=theme.CARD_BG, button_hover_color=theme.CREAM_SOFT,
                text_color=theme.TEXT_PRIMARY, dropdown_fg_color=theme.CARD_BG,
                dropdown_text_color=theme.TEXT_PRIMARY, dropdown_hover_color=theme.CREAM,
                corner_radius=theme.RADIUS_INPUT, height=30, font=theme.F_SMALL, width=220)
            m.grid(row=row, column=0, sticky="w", pady=(0, 2)); row += 1
            return m

        self._proto_src_menu = _src_menu("Prototype channel (RTI + profile)",
                                         self.proto_rti_source, self._apply_proto_source)
        self._mpl_src_menu = _src_menu("Mini MPL channel (RTI + profile)",
                                       self.mpl_rti_source, self._apply_mpl_source)
        self._prof_src_menu = _src_menu("Profile source (dataset)",
                                        self.profile_source, self._apply_profile_source)
        self._prof_ch_menu = _src_menu("Profile channels",
                                       self.profile_channels, self._apply_profile_source)
        self._prof_ch_menu.configure(values=["Selected channel", "Parallel + Perpendicular"])
        self._refresh_source_menus()
        return card

    def _build_time_card(self, parent) -> "Card":
        card = Card(parent, title="Profile Time", icon="🕐")
        body = card.body
        body.grid_columnconfigure(0, weight=1)

        # Listbox in styled wrap
        list_wrap = ctk.CTkFrame(
            body, fg_color=theme.CREAM_SOFT, corner_radius=theme.RADIUS_INPUT,
            border_width=1, border_color=theme.BORDER, height=160,
        )
        list_wrap.grid(row=0, column=0, sticky="ew")
        list_wrap.grid_columnconfigure(0, weight=1)
        list_wrap.grid_rowconfigure(0, weight=1)
        list_wrap.grid_propagate(False)
        self.time_list = tk.Listbox(
            list_wrap, height=8, selectmode=tk.EXTENDED, exportselection=False,
            bg=theme.CREAM_SOFT, fg=theme.TEXT_PRIMARY,
            selectbackground=theme.ORANGE_SOFT, selectforeground=theme.ORANGE,
            activestyle="none", relief="flat", bd=0, highlightthickness=0,
            font=(theme.FONT_FAMILY, 11),
        )
        self.time_list.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        self.time_list.bind("<<ListboxSelect>>", lambda _: self.update_profile_plot(True))

        # Display button — redraw EVERYTHING for the current selection (RTI time
        # cursor + profile overlay + ALT markers), right here so there's no need
        # to scroll. Selecting a time already auto-updates the profile preview;
        # this forces the full render.
        ctk.CTkButton(
            body, text="🔄  Display selected", command=self.refresh_all,
            **theme.primary_button_style(height=36, font=theme.F_SMALL),
        ).grid(row=1, column=0, sticky="ew", pady=(8, 0))

        # Raw / Denoised radio
        rad = ctk.CTkFrame(body, fg_color="transparent")
        rad.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        ctk.CTkLabel(rad, text="Proto profile:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).pack(side="left", padx=(0, 8))
        radio_kw = dict(
            font=theme.F_SMALL, text_color=theme.TEXT_PRIMARY,
            fg_color=theme.ORANGE, hover_color=theme.ORANGE_HOVER,
            border_color=theme.BORDER, command=self.refresh_all,
        )
        ctk.CTkRadioButton(rad, text="Raw", value="raw",
                           variable=self.profile_proto_mode_var, **radio_kw).pack(side="left", padx=(0, 8))
        ctk.CTkRadioButton(rad, text="Denoised", value="denoised",
                           variable=self.profile_proto_mode_var, **radio_kw).pack(side="left")
        return card

    def _build_save_card(self, parent) -> "Card":
        card = Card(parent, title="Save", icon="💾")
        body = card.body
        body.grid_columnconfigure(0, weight=1)

        # Two action buttons side-by-side
        actions = ctk.CTkFrame(body, fg_color="transparent")
        actions.grid(row=0, column=0, sticky="ew")
        for i in range(2):
            actions.grid_columnconfigure(i, weight=1)
        ctk.CTkButton(
            actions, text="Save Figure PNG", command=self.save_png,
            **theme.primary_button_style(height=36, font=theme.F_SMALL),
        ).grid(row=0, column=0, sticky="ew", padx=(0, 4))
        ctk.CTkButton(
            actions, text="Save Profile PNG", command=self.save_profile_png,
            **theme.secondary_button_style(height=36, font=theme.F_SMALL),
        ).grid(row=0, column=1, sticky="ew", padx=(4, 0))
        ctk.CTkButton(
            body, text="Save all 4 × ∥ + ⊥ (Proto RTI · MPL RTI · RTI lines · RTI pair) + ALT compare",
            command=self.save_all_figures,
            **theme.primary_button_style(height=36, font=theme.F_SMALL),
        ).grid(row=1, column=0, sticky="ew", pady=(6, 0))
        ctk.CTkButton(
            body, text="Save MPL set (co/cross raw + NRB profile, par & perp)",
            command=self.save_mpl_set,
            **theme.secondary_button_style(height=36, font=theme.F_SMALL),
        ).grid(row=2, column=0, sticky="ew", pady=(6, 0))
        ctk.CTkButton(
            body, text="Save prototype set (Analog / Photon / Glue / NRB, par & perp)",
            command=self.save_proto_set,
            **theme.secondary_button_style(height=36, font=theme.F_SMALL),
        ).grid(row=3, column=0, sticky="ew", pady=(6, 0))
        ctk.CTkButton(
            body, text="Save NRB compare (Prototype vs MPL · par & perp · 2 per time)",
            command=self.save_nrb_compare_set,
            **theme.secondary_button_style(height=36, font=theme.F_SMALL),
        ).grid(row=4, column=0, sticky="ew", pady=(6, 0))
        ctk.CTkButton(
            body, text="⭐ Save ALL → picture-<date> folder (summary + all sets)",
            command=self.save_all_organized,
            **theme.primary_button_style(height=40, font=theme.F_SMALL),
        ).grid(row=5, column=0, sticky="ew", pady=(10, 0))
        ctk.CTkCheckBox(
            body, text="CMYK for print (saves .tif)  — off = RGB .png",
            variable=self.cmyk_var,
            font=theme.F_SMALL, text_color=theme.TEXT_PRIMARY,
            fg_color=theme.ORANGE, hover_color=theme.ORANGE_HOVER,
            border_color=theme.BORDER, checkmark_color="#fff",
            corner_radius=4, border_width=2,
        ).grid(row=6, column=0, sticky="w", pady=(8, 0))

        # Hint
        ctk.CTkLabel(
            body, text=("Save ALL builds picture-<date>/ with 'result summary' (Proto RTI, MPL RTI, "
                        "RTI lines and RTI pair, each parallel + perpendicular, and the ALT compare) "
                        "+ prototype/MPL/NRB sets for every profile time. "
                        "Pick size & DPI once. Golden-ratio presets in the size list."),
            font=theme.F_TINY, text_color=theme.TEXT_MUTED, anchor="w",
            wraplength=440, justify="left",
        ).grid(row=7, column=0, sticky="w", pady=(6, 0))
        return card

    def _build_display_card(self, parent) -> "Card":
        card = Card(parent, title="Display", icon="🎨")
        body = card.body
        body.grid_columnconfigure(0, weight=1)

        # CMap + Interp row
        d0 = ctk.CTkFrame(body, fg_color="transparent")
        d0.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        d0.grid_columnconfigure(1, weight=1)
        d0.grid_columnconfigure(3, weight=1)
        ctk.CTkLabel(d0, text="CMap", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=0, padx=(0, 4))
        ctk.CTkOptionMenu(
            d0, variable=self.cmap_var, values=CMAP_CHOICES, width=110,
            fg_color=theme.CARD_BG, button_color=theme.CARD_BG, button_hover_color=theme.CREAM_SOFT,
            text_color=theme.TEXT_PRIMARY, dropdown_fg_color=theme.CARD_BG,
            dropdown_text_color=theme.TEXT_PRIMARY, dropdown_hover_color=theme.CREAM,
            corner_radius=theme.RADIUS_INPUT, height=30, font=theme.F_SMALL,
        ).grid(row=0, column=1, sticky="w", padx=(0, 14))
        ctk.CTkLabel(d0, text="Interp", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=2, padx=(0, 4))
        ctk.CTkOptionMenu(
            d0, variable=self.interp_var, values=INTERP_CHOICES, width=110,
            fg_color=theme.CARD_BG, button_color=theme.CARD_BG, button_hover_color=theme.CREAM_SOFT,
            text_color=theme.TEXT_PRIMARY, dropdown_fg_color=theme.CARD_BG,
            dropdown_text_color=theme.TEXT_PRIMARY, dropdown_hover_color=theme.CREAM,
            corner_radius=theme.RADIUS_INPUT, height=30, font=theme.F_SMALL,
        ).grid(row=0, column=3, sticky="w")

        # Discrete + step + log color
        d1 = ctk.CTkFrame(body, fg_color="transparent")
        d1.grid(row=1, column=0, sticky="ew", pady=(0, 6))
        ctk.CTkCheckBox(
            d1, text="Discrete", variable=self.discrete_var,
            font=theme.F_SMALL, text_color=theme.TEXT_PRIMARY,
            fg_color=theme.ORANGE, hover_color=theme.ORANGE_HOVER,
            border_color=theme.BORDER, checkmark_color="#fff",
            corner_radius=4, border_width=2,
        ).pack(side="left")
        ctk.CTkLabel(d1, text="Step", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).pack(side="left", padx=(8, 4))
        ctk.CTkEntry(d1, textvariable=self.step_var, width=70,
                     **theme.input_style()).pack(side="left", padx=(0, 10))
        ctk.CTkCheckBox(
            d1, text="Log colour", variable=self.use_log_color_var,
            font=theme.F_SMALL, text_color=theme.TEXT_PRIMARY,
            fg_color=theme.ORANGE, hover_color=theme.ORANGE_HOVER,
            border_color=theme.BORDER, checkmark_color="#fff",
            corner_radius=4, border_width=2,
        ).pack(side="left")

        # vmin/vmax sliders
        d2 = ctk.CTkFrame(body, fg_color="transparent")
        d2.grid(row=2, column=0, sticky="ew", pady=(0, 6))
        d2.grid_columnconfigure(1, weight=1)
        for i, (lbl, var) in enumerate([("vmin", self.vmin_var), ("vmax", self.vmax_var)]):
            ctk.CTkLabel(d2, text=lbl, font=theme.F_SMALL,
                         text_color=theme.TEXT_SECONDARY).grid(row=i, column=0, sticky="w", padx=(0, 6))
            ctk.CTkSlider(
                d2, variable=var, from_=-1, to=1, number_of_steps=200,
                command=lambda _v=None: self._on_manual_scale(),
                progress_color=theme.ORANGE, button_color=theme.ORANGE,
                button_hover_color=theme.ORANGE_HOVER, fg_color=theme.LIGHT_GRAY,
                height=14,
            ).grid(row=i, column=1, sticky="ew", padx=(0, 4))
            ctk.CTkLabel(d2, textvariable=var, font=theme.F_TINY,
                         text_color=theme.TEXT_MUTED, width=50,
                         anchor="e").grid(row=i, column=2, sticky="e")

        # Scale mode radio
        d3 = ctk.CTkFrame(body, fg_color="transparent")
        d3.grid(row=3, column=0, sticky="ew", pady=(0, 6))
        ctk.CTkLabel(d3, text="Scale:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).pack(side="left", padx=(0, 6))
        radio_kw = dict(
            font=theme.F_SMALL, text_color=theme.TEXT_PRIMARY,
            fg_color=theme.ORANGE, hover_color=theme.ORANGE_HOVER,
            border_color=theme.BORDER,
        )
        for val, txt in [("preset", "0–1"), ("auto", "Auto"), ("manual", "Manual")]:
            ctk.CTkRadioButton(
                d3, text=txt, value=val, variable=self.scale_mode_var, **radio_kw,
            ).pack(side="left", padx=(0, 8))

        ctk.CTkButton(
            body, text="Apply Display", command=self.apply_display,
            **theme.primary_button_style(height=34, font=theme.F_SMALL),
        ).grid(row=4, column=0, sticky="w", pady=(4, 0))
        return card

    def _build_axis_card(self, parent) -> "Card":
        card = Card(parent, title="Axis Settings", icon="📐")
        body = card.body
        body.grid_columnconfigure(0, weight=1)

        def row_pair(parent_, items, ridx):
            f = ctk.CTkFrame(parent_, fg_color="transparent")
            f.grid(row=ridx, column=0, sticky="ew", pady=2)
            for i in range(len(items)):
                f.grid_columnconfigure(i, weight=1)
            for ci, (lbl, var) in enumerate(items):
                FieldRow(f, lbl, var).grid(row=0, column=ci, sticky="ew",
                                           padx=(0 if ci == 0 else 4, 0))
            return f

        row_pair(body, [("RTI tickN", self.rti_tickN_var), ("RTI ytick", self.rti_ytick_var)], 0)
        row_pair(body, [("RTI ymin", self.rti_ymin_var), ("RTI ymax", self.rti_ymax_var)], 1)
        row_pair(body, [("Prof xmin", self.prof_xmin_var), ("Prof xmax", self.prof_xmax_var)], 2)
        row_pair(body, [("Prof ymin", self.prof_ymin_var), ("Prof ymax", self.prof_ymax_var)], 3)
        row_pair(body, [("Prof ytick", self.prof_ytick_var), ("Log base", self.log_base_var)], 4)

        ctk.CTkCheckBox(
            body, text="Log NRB (Profile Y axis)", variable=self.log_nrb_axis_var,
            font=theme.F_SMALL, text_color=theme.TEXT_PRIMARY,
            fg_color=theme.ORANGE, hover_color=theme.ORANGE_HOVER,
            border_color=theme.BORDER, checkmark_color="#fff",
            corner_radius=4, border_width=2,
        ).grid(row=5, column=0, sticky="w", pady=(4, 4))

        row_pair(body, [("ALT tickN", self.alt_tickN_var), ("ALT ytick", self.alt_ytick_var)], 6)
        row_pair(body, [("ALT ymin", self.alt_ymin_var), ("ALT ymax", self.alt_ymax_var)], 7)

        ctk.CTkButton(
            body, text="Apply Axis", command=self.apply_axis,
            **theme.primary_button_style(height=34, font=theme.F_SMALL),
        ).grid(row=8, column=0, sticky="w", pady=(6, 0))
        return card

    def _build_titles_card(self, parent) -> "Card":
        card = Card(parent, title="Titles & Labels", icon="✏️")
        body = card.body
        body.grid_columnconfigure(0, weight=1)

        def trow(items, ridx):
            f = ctk.CTkFrame(body, fg_color="transparent")
            f.grid(row=ridx, column=0, sticky="ew", pady=2)
            for i in range(len(items)):
                f.grid_columnconfigure(i, weight=1)
            for ci, (lbl, var) in enumerate(items):
                FieldRow(f, lbl, var).grid(row=0, column=ci, sticky="ew",
                                           padx=(0 if ci == 0 else 4, 0))

        trow([("RTI Prototype", self.title_rti_proto_var), ("RTI MPL", self.title_rti_mpl_var)], 0)
        trow([("Profile", self.title_prof_var), ("ALT Compare", self.title_altcmp_var)], 1)
        trow([("RTI X label", self.rti_xlabel_var), ("RTI Y label", self.rti_ylabel_var)], 2)
        trow([("Prof X label", self.prof_xlabel_var), ("Prof Y label", self.prof_ylabel_var)], 3)
        trow([("ALT X label", self.alt_xlabel_var), ("ALT Y label", self.alt_ylabel_var)], 4)
        trow([("CBar label", self.cbar_label_var)], 5)
        # Editable legend names for the Profile view (blank = auto). Time is kept.
        trow([("Profile legend (proto)", self.proto_legend_prefix),
              ("Profile legend (MPL)", self.mpl_legend_prefix)], 6)
        # Editable legend names for the ALT-compare panel (blank = auto).
        trow([("ALT legend (proto)", self.alt_proto_legend),
              ("ALT legend (MPL)", self.alt_mpl_legend)], 7)

        ctk.CTkButton(
            body, text="Apply Titles", command=self.apply_titles,
            **theme.primary_button_style(height=34, font=theme.F_SMALL),
        ).grid(row=8, column=0, sticky="w", pady=(6, 0))
        return card

    def _build_line_style_card(self, parent) -> "Card":
        """Excel-style 'Format Data Series' for the Profile + ALT-compare lines."""
        card = Card(parent, title="Line Style", icon="✏️")
        body = card.body
        body.grid_columnconfigure(0, weight=1)

        def _series_row(r, title, wvar, cvar, dvar):
            ctk.CTkLabel(body, text=title, font=(theme.FONT_FAMILY, 10, "bold"),
                         text_color=theme.TEXT_MUTED, anchor="w").grid(
                row=r, column=0, sticky="w", pady=(6 if r else 0, 2))
            rf = ctk.CTkFrame(body, fg_color="transparent")
            rf.grid(row=r + 1, column=0, sticky="ew")
            ctk.CTkLabel(rf, text="Width", font=theme.F_SMALL,
                         text_color=theme.TEXT_SECONDARY).grid(row=0, column=0, padx=(0, 2))
            ctk.CTkEntry(rf, textvariable=wvar, width=46, **theme.input_style()).grid(row=0, column=1, padx=(0, 8))
            ctk.CTkLabel(rf, text="Color", font=theme.F_SMALL,
                         text_color=theme.TEXT_SECONDARY).grid(row=0, column=2, padx=(0, 2))
            ctk.CTkEntry(rf, textvariable=cvar, width=76, **theme.input_style()).grid(row=0, column=3, padx=(0, 2))
            ctk.CTkButton(rf, text="🎨", width=30, command=lambda v=cvar: self._pick_color(v),
                          **theme.secondary_button_style(height=30, font=theme.F_SMALL)).grid(row=0, column=4, padx=(0, 8))
            ctk.CTkOptionMenu(
                rf, variable=dvar, values=self.LINE_DASH_CHOICES, width=96,
                command=lambda _v: self.refresh_all(),
                fg_color=theme.CARD_BG, button_color=theme.CARD_BG, button_hover_color=theme.CREAM_SOFT,
                text_color=theme.TEXT_PRIMARY, dropdown_fg_color=theme.CARD_BG,
                dropdown_text_color=theme.TEXT_PRIMARY, dropdown_hover_color=theme.CREAM,
                corner_radius=theme.RADIUS_INPUT, height=30, font=theme.F_SMALL,
            ).grid(row=0, column=5)

        _series_row(0, "Prototype", self.proto_line_width, self.proto_line_color, self.proto_line_dash)
        _series_row(2, "Mini MPL", self.mpl_line_width, self.mpl_line_color, self.mpl_line_dash)
        ctk.CTkLabel(body, text="Applies to Profile + ALT-compare. Color blank = auto per-time colours.",
                     font=theme.F_TINY, text_color=theme.TEXT_MUTED, anchor="w",
                     wraplength=440, justify="left").grid(row=4, column=0, sticky="w", pady=(6, 0))
        ctk.CTkButton(body, text="Apply Line Style", command=self.refresh_all,
                      **theme.primary_button_style(height=34, font=theme.F_SMALL)).grid(
            row=5, column=0, sticky="w", pady=(6, 0))
        return card

    def _build_font_card(self, parent) -> "Card":
        """Font toolbar for ALL Display axes — family, per-element size, bold."""
        card = Card(parent, title="Fonts", icon="🔤")
        body = card.body
        body.grid_columnconfigure(0, weight=1)

        fr = ctk.CTkFrame(body, fg_color="transparent")
        fr.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        ctk.CTkLabel(fr, text="Font", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=0, padx=(0, 4))
        ctk.CTkOptionMenu(
            fr, variable=self.font_family, width=170,
            values=["Times New Roman", "Arial", "Calibri", "Tahoma",
                    "DejaVu Sans", "DejaVu Serif"],
            command=lambda _v: self.refresh_all(),
            fg_color=theme.CARD_BG, button_color=theme.CARD_BG, button_hover_color=theme.CREAM_SOFT,
            text_color=theme.TEXT_PRIMARY, dropdown_fg_color=theme.CARD_BG,
            dropdown_text_color=theme.TEXT_PRIMARY, dropdown_hover_color=theme.CREAM,
            corner_radius=theme.RADIUS_INPUT, height=30, font=theme.F_SMALL,
        ).grid(row=0, column=1, padx=(0, 8))
        ctk.CTkCheckBox(
            fr, text="Bold", variable=self.font_bold, command=self.refresh_all,
            font=theme.F_SMALL, text_color=theme.TEXT_PRIMARY,
            fg_color=theme.ORANGE, hover_color=theme.ORANGE_HOVER,
            border_color=theme.BORDER, checkmark_color="#fff",
            corner_radius=4, border_width=2,
        ).grid(row=0, column=2)

        sizes = ctk.CTkFrame(body, fg_color="transparent")
        sizes.grid(row=1, column=0, sticky="ew")
        for i in range(4):
            sizes.grid_columnconfigure(i, weight=1)
        for ci, (lbl, var) in enumerate([
                ("Title", self.font_title_size), ("Label", self.font_label_size),
                ("Ticks", self.font_tick_size), ("Legend", self.font_legend_size)]):
            cell = ctk.CTkFrame(sizes, fg_color="transparent")
            cell.grid(row=0, column=ci, sticky="ew", padx=(0 if ci == 0 else 4, 0))
            ctk.CTkLabel(cell, text=lbl, font=theme.F_TINY,
                         text_color=theme.TEXT_SECONDARY, anchor="w").grid(row=0, column=0, sticky="w")
            ctk.CTkEntry(cell, textvariable=var, **theme.input_style()).grid(row=1, column=0, sticky="ew")

        ctk.CTkButton(body, text="Apply Fonts", command=self.refresh_all,
                      **theme.primary_button_style(height=34, font=theme.F_SMALL)).grid(
            row=2, column=0, sticky="w", pady=(8, 0))
        return card

    def _pick_color(self, var):
        from tkinter import colorchooser
        try:
            c = colorchooser.askcolor(color=(var.get().strip() or "#FF5632"),
                                      title="Line colour")
        except Exception:
            return
        if c and c[1]:
            var.set(c[1])
            self.refresh_all()

    # ── Status helper (sidebar status removed; reuse plot status) ──────────
    @property
    def status_var(self):
        return self.status.label.cget("text")

    def _set_status(self, msg, tone="info"):
        self.status.set(msg, tone)

    # ────────────────────────────────────────────────────────────────────────
    # The rest of the logic mirrors main.py Step4Frame 1:1.
    # ────────────────────────────────────────────────────────────────────────
    @staticmethod
    def _parse_date_from_filename(fname: str) -> Optional[pd.Timestamp]:
        """Pull a date out of common filename patterns (YYYY-MM-DD or YYYYMMDD)."""
        import re
        name = os.path.basename(str(fname))
        m = re.search(r"(\d{4})-(\d{2})-(\d{2})", name)
        if m:
            try:
                return pd.Timestamp(f"{m.group(1)}-{m.group(2)}-{m.group(3)}")
            except Exception:
                pass
        m = re.search(r"(\d{8})", name)
        if m:
            try:
                return pd.Timestamp(m.group(1))
            except Exception:
                pass
        return None

    def _read_wide(self, path, sheet, base_date=None):
        df = pd.read_excel(path, sheet_name=sheet)
        rc = df.columns[0]; tc = df.columns[1:]
        r = pd.to_numeric(df[rc], errors="coerce").to_numpy(float)
        Z = df[tc].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        base = base_date or (_r4_first_ts(tc) or pd.Timestamp.today())
        t = _r4_parse_tcols(tc, base)
        return r, t, Z

    def _merge_nrb_files(self, file_list, sheet, fallback_base_date=None):
        if not file_list:
            raise ValueError("No files provided.")
        # When time columns lack date info (e.g. MPL HH:MM headers), infer a
        # base date per file from its filename so consecutive days don't collide.
        # If the filename has no parseable date, use `fallback_base_date`
        # (typically the prototype date) instead of today().
        parts = []
        for fp in file_list:
            base_date = self._parse_date_from_filename(fp) or fallback_base_date
            parts.append(self._read_wide(fp, sheet, base_date=base_date))
        r_common = parts[0][0]
        nR = int(len(r_common))
        if len(file_list) == 1:
            r, t, Z = parts[0]
            same_r = (len(r) == nR) and bool(np.allclose(r, r_common, equal_nan=True))
            if same_r:
                return r_common, list(t), np.asarray(Z, float)
            nT = int(Z.shape[1])
            Z_out = np.full((nR, nT), np.nan, dtype=float)
            for j in range(nT):
                Z_out[:, j] = _r4_interp(r, Z[:, j], r_common)
            return r_common, list(t), Z_out
        records = []
        for r, t, Z in parts:
            same_r = (len(r) == nR) and bool(np.allclose(r, r_common, equal_nan=True))
            for j, ts in enumerate(t):
                if pd.isna(ts):
                    continue
                col = Z[:, j] if same_r else _r4_interp(r, Z[:, j], r_common)
                records.append((pd.Timestamp(ts), col))
        if not records:
            raise ValueError("No valid timestamped columns found in selected files.")
        records.sort(key=lambda x: x[0])
        interval_min = _r4_detect_interval_min([rec[0] for rec in records])
        t_anchor = records[0][0]
        t_last = records[-1][0]
        n_slots = int(np.ceil((t_last - t_anchor).total_seconds() / 60.0 / float(interval_min))) + 1
        expected = [t_anchor + pd.Timedelta(minutes=interval_min * k) for k in range(max(1, n_slots))]
        Z_out = np.full((nR, len(expected)), np.nan, dtype=float)
        expected_ns = np.array([e.value for e in expected], dtype=np.int64)
        tol_ns = int(interval_min * 30 * 1e9)
        # The timeline carries the ACTUAL timestamp wherever a profile lands.
        # A day whose cadence is phase-shifted from the grid (e.g. 04-21 at
        # :X5 vs a grid anchored at :X0) would otherwise be reported at the
        # grid time, throwing ALT/MPL time-alignment off by several minutes.
        t_axis = list(expected)
        for ts, col in records:
            idx = int(np.argmin(np.abs(expected_ns - ts.value)))
            if abs(expected_ns[idx] - ts.value) <= tol_ns:
                Z_out[:, idx] = col
                t_axis[idx] = ts
        return r_common, [pd.Timestamp(e) for e in t_axis], Z_out

    def _load_prototype_files(self, file_list):
        try:
            file_list = list(file_list)
            r, t, Z = self._merge_nrb_files(file_list, PROTO_SHEET)
            # Trim phantom all-NaN columns at the head/tail. A phase-mismatched
            # multi-day merge overshoots the fixed-interval grid by one slot
            # (e.g. an empty 06:40 slot after the last real 06:35 profile), which
            # renders as a black set_bad column. Interior all-NaN columns are kept
            # (genuine data gaps). The SAME [lo:hi] slice is applied to every
            # channel matrix below so all sheets stay column-aligned with t_proto.
            _nT0 = int(np.asarray(Z, float).shape[1]) if np.asarray(Z, float).ndim == 2 else len(t)
            _col_ok = np.isfinite(np.asarray(Z, float)).any(axis=0)
            if _col_ok.any():
                _lo = int(np.argmax(_col_ok))
                _hi = int(_col_ok.size - np.argmax(_col_ok[::-1]))
            else:
                _lo, _hi = 0, _nT0
            if (_lo, _hi) != (0, _nT0):
                t = list(t)[_lo:_hi]
                Z = np.asarray(Z, float)[:, _lo:_hi]
            base = next((x for x in t if not pd.isna(x)), pd.Timestamp.today())
            self.proto_date = pd.Timestamp(base)
            self.date_str.set(self.proto_date.strftime("%Y-%m-%d"))
            lhhmm = _r4_build_x_labels(t)
            llist = [pd.Timestamp(x).strftime("%Y-%m-%d %H:%M") if not pd.isna(x) else "NaT" for x in t]
            self.proto_path = file_list[0] if len(file_list) == 1 else f"{len(file_list)} files merged"
            self.r_proto = r; self.t_proto = t
            # Base co channel + any extra channels from a depol workbook.
            self._proto_mats = {"NRB parallel": Z}
            # co/cross each in normalised (÷ own max, 0-1) + real (physical) form;
            # δ_v = depolarization ratio.
            for label, sheet in [("NRB parallel (real)", "NRB_co"),
                                 ("NRB perpendicular", "NRB_cross_norm"),
                                 ("NRB perpendicular (real)", "NRB_cross"),
                                 ("δ_v", "Depol_delta_v")]:
                try:
                    if any(sheet in pd.ExcelFile(fp).sheet_names for fp in file_list):
                        _, _, Zx = self._merge_nrb_files(file_list, sheet)
                        Zx = np.asarray(Zx, float)
                        if Zx.ndim == 2 and Zx.shape[1] == _nT0 and (_lo, _hi) != (0, _nT0):
                            Zx = Zx[:, _lo:_hi]
                        self._proto_mats[label] = Zx
                except Exception:
                    pass
            # Per-channel signal sheets (analog/photon/glue) for the prototype
            # figure set — written by Step 3. Missing sheets are simply skipped.
            self._proto_sig = {}
            for sheet in ("Analog_par", "Analog_perp", "Photon_par", "Photon_perp",
                          "PhotonDT_par", "PhotonDT_perp", "AnalogScaled_par",
                          "AnalogScaled_perp", "Glued_par", "Glued_perp"):
                try:
                    if any(sheet in pd.ExcelFile(fp).sheet_names for fp in file_list):
                        _, _, Zx = self._merge_nrb_files(file_list, sheet)
                        Zx = np.asarray(Zx, float)
                        if Zx.ndim == 2 and Zx.shape[1] == _nT0 and (_lo, _hi) != (0, _nT0):
                            Zx = Zx[:, _lo:_hi]
                        self._proto_sig[sheet] = Zx
                except Exception:
                    pass
            # SNR curtain matrix (parallel/co photon SNR) — same [lo:hi] slice.
            self.Z_proto_snr = None
            try:
                if any("SNR" in pd.ExcelFile(fp).sheet_names for fp in file_list):
                    _, _, Zsnr = self._merge_nrb_files(file_list, "SNR")
                    Zsnr = np.asarray(Zsnr, float)
                    if Zsnr.ndim == 2 and Zsnr.shape[1] == _nT0 and (_lo, _hi) != (0, _nT0):
                        Zsnr = Zsnr[:, _lo:_hi]
                    self.Z_proto_snr = Zsnr
            except Exception:
                pass
            if self.proto_rti_source.get() not in self._proto_mats:
                self.proto_rti_source.set("NRB parallel")
            self.Z_proto = self._proto_mats.get(self.proto_rti_source.get(), Z)
            self._refresh_source_menus()
            self.t_labels_hhmm = lhhmm; self.t_list_labels = llist
            self.time_list.delete(0, tk.END)
            for lab in llist:
                self.time_list.insert(tk.END, lab)
            if llist:
                self.time_list.selection_set(0)
            self._rebuild_denoised(); self._align_alt()
            if len(file_list) == 1:
                self._set_status(f"Prototype: {os.path.basename(file_list[0])}", "ok")
            else:
                span = f"{lhhmm[0]} → {lhhmm[-1]}" if lhhmm else ""
                self._set_status(f"{len(file_list)} files merged ({span})", "ok")
            self.align_and_refresh()
        except Exception as e:
            messagebox.showerror("Load error", str(e))

    def load_prototype(self):
        fps = filedialog.askopenfilenames(
            title="Prototype NRB Excel (Ctrl+click for multiple days)",
            filetypes=[("Excel", "*.xlsx *.xls")],
        )
        if not fps:
            return
        self._load_prototype_files(fps)

    def load_prototype_folder(self):
        folder = filedialog.askdirectory(title="Folder containing NRB-*.xlsx files")
        if not folder:
            return
        files = sorted(Path(folder).glob("NRB-*.xlsx"))
        if not files:
            files = sorted(Path(folder).glob("*.xlsx"))
        if not files:
            messagebox.showerror("No files", f"No .xlsx files found in:\n{folder}")
            return
        self._load_prototype_files([str(f) for f in files])

    def load_mpl(self):
        fps = filedialog.askopenfilenames(
            title="MPL Excel (Ctrl+click for multiple days)",
            filetypes=[("Excel", "*.xlsx *.xls")],
        )
        if not fps:
            return
        self._load_mpl_files(list(fps))

    def _load_mpl_files(self, file_list):
        """Load 1+ MPL files. Multi-file inputs are merged by timeline.

        MPL `copol_nrb_norm` columns are HH:MM only (no date). The base date is
        taken from the filename when possible, otherwise falls back to the
        prototype's date so alignment with the prototype timeline still works.
        """
        try:
            file_list = list(file_list)
            r, t, Z = self._merge_nrb_files(
                file_list, MPL_SHEET, fallback_base_date=self.proto_date,
            )
            # Trim phantom all-NaN head/tail columns (same phase-mismatch grid
            # overshoot as the prototype loader); one [lo:hi] slice for every
            # MPL channel so all sheets stay column-aligned with t_mpl.
            _nT0 = int(np.asarray(Z, float).shape[1]) if np.asarray(Z, float).ndim == 2 else len(t)
            _col_ok = np.isfinite(np.asarray(Z, float)).any(axis=0)
            if _col_ok.any():
                _lo = int(np.argmax(_col_ok))
                _hi = int(_col_ok.size - np.argmax(_col_ok[::-1]))
            else:
                _lo, _hi = 0, _nT0
            if (_lo, _hi) != (0, _nT0):
                t = list(t)[_lo:_hi]
                Z = np.asarray(Z, float)[:, _lo:_hi]
            self.r_mpl = r; self.t_mpl = t
            self._mpl_mats = {"NRB parallel": Z}   # copol_nrb_norm (normalised)

            def _load_mpl_sheet(sheet):
                try:
                    if any(sheet in pd.ExcelFile(fp).sheet_names for fp in file_list):
                        _, _, Zx = self._merge_nrb_files(
                            file_list, sheet, fallback_base_date=self.proto_date)
                        Zx = np.asarray(Zx, float)
                        if Zx.ndim == 2 and Zx.shape[1] == _nT0 and (_lo, _hi) != (0, _nT0):
                            Zx = Zx[:, _lo:_hi]
                        return Zx
                except Exception:
                    pass
                return None

            Zco_real = _load_mpl_sheet("MPL_copol_nrb")
            if Zco_real is not None:
                self._mpl_mats["NRB parallel (real)"] = Zco_real
            Zcr = _load_mpl_sheet("MPL_crosspol_nrb")
            if Zcr is not None:
                # Each profile ÷ its own max in the lower troposphere, as the prototype's
                # NRB_cross_norm is: one max over the whole day is a cloud or far-range
                # spike, and it left the boundary layer at ~0 on the 0-1 scale.
                self._mpl_mats["NRB perpendicular"] = _norm_lower_troposphere(
                    r if len(r) == Zcr.shape[0] else None, Zcr)
                self._mpl_mats["NRB perpendicular (real)"] = Zcr     # physical
            # Raw co/cross counts (physical) — for the MPL figure set.
            Zrp = _load_mpl_sheet("MPL_copol_raw")
            if Zrp is not None:
                self._mpl_mats["raw parallel"] = Zrp
            Zrc = _load_mpl_sheet("MPL_crosspol_raw")
            if Zrc is not None:
                self._mpl_mats["raw perpendicular"] = Zrc
            if self.mpl_rti_source.get() not in self._mpl_mats:
                self.mpl_rti_source.set("NRB parallel")
            self.Z_mpl = self._mpl_mats.get(self.mpl_rti_source.get(), Z)
            self._refresh_source_menus()
            if len(file_list) == 1:
                self.mpl_path = file_list[0]
                self._set_status(f"MPL: {os.path.basename(file_list[0])}", "ok")
            else:
                self.mpl_path = f"{len(file_list)} files merged"
                self._set_status(f"MPL: {len(file_list)} files merged", "ok")
            self.align_and_refresh()
            # Warn if alignment produced zero matches (date mismatch symptom)
            if self.match_idx is not None:
                n_ok = sum(x is not None for x in self.match_idx)
                if n_ok == 0:
                    messagebox.showwarning(
                        "MPL alignment",
                        "MPL loaded but 0 profiles matched the prototype timeline.\n\n"
                        "Likely a date mismatch. Make sure:\n"
                        "  • You loaded the Step-1 output Excel "
                        "(with 'copol_nrb_norm' sheet), not the raw MPL CSV.\n"
                        "  • The MPL file date matches the prototype date.\n"
                        "  • The 'Match ±' tolerance is wide enough.",
                    )
        except Exception as e:
            messagebox.showerror("Load error", str(e))

    def load_alt(self):
        fps = filedialog.askopenfilenames(
            title="ALT Excel (Ctrl+click for multiple days)",
            filetypes=[("Excel", "*.xlsx *.xls")],
        )
        if not fps:
            return
        self._load_alt_files(list(fps))

    def _load_alt_files(self, file_list):
        """Load 1+ ALT files. The ALT_results sheets (long format with Time
        column) are concatenated and de-duplicated by Time. NRB_Denoised_FFT
        sheets are merged via the same wide-file logic used for Prototype."""
        try:
            file_list = list(file_list)
            dfs: List[pd.DataFrame] = []
            successful_files: List[str] = []
            for fp in file_list:
                try:
                    xl = pd.ExcelFile(fp)
                    sheet = (
                        ALT_SHEET if ALT_SHEET in xl.sheet_names
                        else (LEGACY_ALT_SHEET if LEGACY_ALT_SHEET in xl.sheet_names
                              else xl.sheet_names[0])
                    )
                    df = pd.read_excel(fp, sheet_name=sheet)
                    if "Time" not in df.columns:
                        continue
                    df["Time"] = pd.to_datetime(df["Time"], errors="coerce")
                    df = df.dropna(subset=["Time"]).reset_index(drop=True)
                    if df.empty:
                        continue
                    dfs.append(df)
                    successful_files.append(fp)
                except Exception:
                    continue
            if not dfs:
                raise ValueError("No valid ALT data found in selected files.")

            df_merged = (
                pd.concat(dfs, ignore_index=True)
                  .sort_values("Time")
                  .drop_duplicates(subset=["Time"], keep="last")
                  .reset_index(drop=True)
            )
            self.alt_df = df_merged

            if len(successful_files) == 1:
                self.alt_path_var.set(successful_files[0])
            else:
                self.alt_path_var.set(f"{len(successful_files)} ALT files merged")

            combo_values = [c for c in ALT_COL_PROTO_CHOICES if c in df_merged.columns]
            if combo_values:
                self.alt_proto_combo.configure(values=combo_values)
                if self.alt_proto_col.get() not in combo_values:
                    self.alt_proto_col.set(combo_values[0])

            # Reset denoised buffers
            self.r_proto_den_src = self.t_proto_den_src = self.Z_proto_den_src = None
            self.Z_proto_den = None
            den_ok = False
            try:
                # Re-use the wide-format merger across multiple ALT files
                files_with_denoised: List[str] = []
                for fp in successful_files:
                    try:
                        if DENOISED_SHEET in pd.ExcelFile(fp).sheet_names:
                            files_with_denoised.append(fp)
                    except Exception:
                        pass
                if files_with_denoised:
                    r_d, t_d, Z_d = self._merge_nrb_files(files_with_denoised, DENOISED_SHEET)
                    self.r_proto_den_src = r_d
                    self.t_proto_den_src = t_d
                    self.Z_proto_den_src = Z_d
                    self._rebuild_denoised()
                    den_ok = self.Z_proto_den is not None
            except Exception:
                pass

            self._align_alt()

            # ── Load Cloud_results sheet (Track 3 output) if present ──────────
            self.cloud_df = None
            cloud_ok = False
            try:
                cloud_parts = []
                for fp in successful_files:
                    try:
                        if "Cloud_results" in pd.ExcelFile(fp).sheet_names:
                            cdf = pd.read_excel(fp, sheet_name="Cloud_results")
                            if "Time" in cdf.columns and not cdf.empty:
                                cdf["Time"] = pd.to_datetime(cdf["Time"], errors="coerce")
                                cdf = cdf.dropna(subset=["Time"])
                                cloud_parts.append(cdf)
                    except Exception:
                        pass
                if cloud_parts:
                    self.cloud_df = (
                        pd.concat(cloud_parts, ignore_index=True)
                          .sort_values(["Time", "layer_index"])
                          .reset_index(drop=True)
                    )
                    cloud_ok = True
            except Exception:
                self.cloud_df = None
            self._align_clouds()

            if len(successful_files) == 1:
                msg = f"ALT: {os.path.basename(successful_files[0])}"
            else:
                msg = f"ALT: {len(successful_files)} files merged ({len(df_merged)} rows)"
            if den_ok:
                msg += f" + {DENOISED_SHEET}"
            if cloud_ok:
                msg += f" + Cloud_results ({len(self.cloud_df)} layers)"
            self._set_status(msg, "ok")
            self.refresh_all()
        except Exception as e:
            messagebox.showerror("Load error", str(e))

    def _align_clouds(self):
        """Map Cloud_results rows onto the prototype time grid (per layer)."""
        self.cloud_base_by_slot = None
        self.cloud_top_by_slot = None
        self.cloud_max_layer = 0
        if self.cloud_df is None or self.t_proto is None or len(self.t_proto) == 0:
            return
        try:
            tol = float(self.max_dt_min_var.get() or "3")
        except Exception:
            tol = 3.0
        df = self.cloud_df
        if "Time" not in df.columns or df.empty:
            return
        times = df["Time"]
        nT = len(self.t_proto)
        max_layer = int(pd.to_numeric(df.get("layer_index", pd.Series([0])),
                                      errors="coerce").max() or 0)
        if max_layer < 1:
            return
        base_by = {k: np.full(nT, np.nan) for k in range(1, max_layer + 1)}
        top_by = {k: np.full(nT, np.nan) for k in range(1, max_layer + 1)}
        for i, ts in enumerate(self.t_proto):
            if pd.isna(ts):
                continue
            try:
                ts = pd.Timestamp(ts)
                dt = (times - ts).dt.total_seconds().abs() / 60.0
                if dt.isna().all():
                    continue
                near = dt <= tol
            except Exception:
                continue
            if not bool(near.any()):
                continue
            sub = df[near]
            for _, row in sub.iterrows():
                k = int(row.get("layer_index", 0))
                if 1 <= k <= max_layer:
                    base_by[k][i] = pd.to_numeric(row.get("base_m"), errors="coerce")
                    top_by[k][i] = pd.to_numeric(row.get("top_m"), errors="coerce")
        self.cloud_base_by_slot = base_by
        self.cloud_top_by_slot = top_by
        self.cloud_max_layer = max_layer

    def _rebuild_denoised(self):
        self.Z_proto_den = None
        if self.r_proto is None:
            return
        # Preferred: an ALT file supplied a denoised source (NRB_Denoised_FFT) →
        # resample it onto the prototype grid (exact match to what ALT computed).
        if self.Z_proto_den_src is not None:
            mx = _r4_int(self.max_dt_min_var.get()) or 3
            mi, _ = _r4_nearest(self.t_proto, self.t_proto_den_src, max_min=mx)
            nR = self.r_proto.size; nT = len(self.t_proto)
            Zd = np.full((nR, nT), np.nan)
            for i in range(nT):
                j = mi[i]
                if j is not None:
                    Zd[:, i] = _r4_interp(self.r_proto_den_src, self.Z_proto_den_src[:, j], self.r_proto)
            self.Z_proto_den = Zd
            return
        # Fallback: no ALT file loaded → denoise the parallel (co) NRB on the fly
        # with the SAME FFT low-pass ALT uses, so "Denoised" works straight from a
        # Step-2 / Depolarization NRB without having to run ALT first.
        if not _HAS_PBL_DENOISE:
            return
        base = None
        if getattr(self, "_proto_mats", None):
            base = self._proto_mats.get("NRB parallel")
        if base is None:
            base = self.Z_proto
        if base is None:
            return
        r = np.asarray(self.r_proto, float)
        nR = r.size
        nT = min(base.shape[1], len(self.t_proto))
        Zd = np.full((nR, len(self.t_proto)), np.nan)
        for i in range(nT):
            try:
                y_dn, _ = _pbl_denoise(r, np.asarray(base[:, i], float),
                                       _PBL_FC, _PBL_ORDER, _PBL_PAD)
                Zd[:, i] = y_dn
            except Exception:
                pass
        self.Z_proto_den = Zd

    def _align_alt(self):
        self.alt_proto_by_slot = self.alt_mpl_by_slot = None
        self.alt_feature_by_slot = None
        if self.alt_df is None or self.t_proto is None:
            return
        try:
            tol = float(self.max_dt_min_var.get() or "3")
        except Exception:
            tol = 3.0
        df = self.alt_df; times = df["Time"]
        cp = self.alt_proto_col.get().strip()
        if cp not in df.columns:
            for c in ALT_COL_PROTO_CHOICES:
                if c in df.columns:
                    cp = c; self.alt_proto_col.set(c); break
        cm = next((c for c in ALT_COL_MPL_CHOICES if c in df.columns), None)
        has_feat = "ALT_feature" in df.columns
        nT = len(self.t_proto)
        ap = np.full(nT, np.nan); am = np.full(nT, np.nan)
        af = np.empty(nT, dtype=object); af[:] = ""
        times = pd.to_datetime(times, errors="coerce")
        if times is None or len(times) == 0 or times.isna().all():
            self.alt_proto_by_slot = ap; self.alt_mpl_by_slot = am
            self.alt_feature_by_slot = af if has_feat else None
            return
        # Bridge a constant DATE mismatch: .dat files without a date in their
        # filename default to 1900-01-01, so an ALT workbook's Time can be dated
        # differently from the (re-dated) prototype even though the times-of-day
        # match. Shift the ALT times by the whole-day offset so they align.
        try:
            proto_valid = pd.to_datetime(pd.Series(list(self.t_proto)),
                                         errors="coerce").dropna()
            if len(proto_valid):
                offset = proto_valid.min().normalize() - times.dropna().min().normalize()
                if abs(offset.days) >= 1:
                    times = times + offset
        except Exception:
            pass
        for i, ts in enumerate(self.t_proto):
            if pd.isna(ts):
                continue
            try:
                ts = pd.Timestamp(ts)
                dt = (times - ts).dt.total_seconds().abs() / 60.0
                if dt.isna().all():
                    continue
                j = int(dt.idxmin())
            except Exception:
                continue
            if float(dt.loc[j]) <= tol:
                if cp in df.columns:
                    ap[i] = pd.to_numeric(df.loc[j, cp], errors="coerce")
                if cm:
                    am[i] = pd.to_numeric(df.loc[j, cm], errors="coerce")
                if has_feat:
                    af[i] = str(df.loc[j, "ALT_feature"])
        self.alt_proto_by_slot = ap; self.alt_mpl_by_slot = am
        self.alt_feature_by_slot = af if has_feat else None

    # δ-classified ALT feature → marker colour (from Step-4 ALT 'ALT_feature').
    ALT_FEATURE_COLORS = {
        "aerosol":    "#00BE7C",  # green — real aerosol top (trustworthy)
        "dust_smoke": "#FF9E1F",  # amber — depolarizing aerosol
        "cloud_ice":  "#FF3257",  # red — ICE cloud (NOT a real ALT)
        "unknown":    "#9AA0B5",  # grey — δ unavailable (e.g. above ~3 km)
    }

    def _draw_alt_feature_markers(self, ax, y_slot, label=False, zorder=5):
        """Overlay ALT points coloured by δ-classified ALT_feature so aerosol
        tops vs cloud-flagged edges are visible. No-op without depol feature
        data. Returns True if anything was drawn."""
        feat = self.alt_feature_by_slot
        if feat is None or y_slot is None:
            return False
        y = np.asarray(y_slot, float)
        n = min(len(y), len(feat))
        x = np.arange(n)
        drew = False
        for key, color in self.ALT_FEATURE_COLORS.items():
            m = np.array([str(feat[i]) == key for i in range(n)]) & np.isfinite(y[:n])
            if m.any():
                ax.scatter(x[m], y[:n][m], s=24, c=color, edgecolors="black",
                           linewidths=0.5, zorder=zorder,
                           label=(f"ALT: {key}" if label else None))
                drew = True
        return drew

    def align_and_refresh(self):
        if self.Z_proto is None or self.Z_mpl is None:
            self.refresh_all(); return
        mx = _r4_int(self.max_dt_min_var.get()) or 3
        self.match_idx, self.dt_min = _r4_nearest(self.t_proto, self.t_mpl, max_min=mx)
        nR = self.r_proto.size; nT = len(self.t_proto)
        Zm = np.full((nR, nT), np.nan)
        for i in range(nT):
            j = self.match_idx[i]
            if j is not None:
                Zm[:, i] = _r4_interp(self.r_mpl, self.Z_mpl[:, j], self.r_proto)
        self.Z_mpl_on_proto = Zm
        self._rebuild_denoised(); self._align_alt(); self._align_clouds()
        n_ok = sum(x is not None for x in self.match_idx)
        self._set_status(f"Aligned: {n_ok}/{nT} matched (±{mx} min)", "ok")
        self.refresh_all()

    def apply_display(self):
        self._apply_scale_mode(); self.refresh_all()

    def apply_axis(self): self.refresh_all()
    def apply_titles(self): self.refresh_all()

    _DASH_MAP = {"solid": "-", "dashed": "--", "dotted": ":", "dash-dot": "-."}
    LINE_DASH_CHOICES = ["solid", "dashed", "dotted", "dash-dot"]

    def _line_style(self, which):
        """Excel-style line kwargs (width, colour, dash) for the proto/MPL series.
        Colour blank → matplotlib auto (per-time colours in the profile)."""
        if which == "proto":
            w = _r4_float(self.proto_line_width.get()) or 2.0
            c = self.proto_line_color.get().strip()
            ls = self._DASH_MAP.get(self.proto_line_dash.get(), "-")
        else:
            w = _r4_float(self.mpl_line_width.get()) or 2.0
            c = self.mpl_line_color.get().strip()
            ls = self._DASH_MAP.get(self.mpl_line_dash.get(), "--")
        kw = dict(lw=w, linestyle=ls)
        if c:
            kw["color"] = c
        return kw

    @staticmethod
    def _yticks_with_floor(ymin, ymax, ytick):
        """Tick list = the ymin floor (e.g. 120) + every `ytick` multiple above it,
        so the axis bottom value is always labelled."""
        ticks = [ymin]
        if ytick and ytick > 0:
            import math
            t = (math.floor(ymin / ytick) + 1) * ytick
            while t <= ymax + 1e-6:
                if t > ymin:
                    ticks.append(t)
                t += ytick
        return ticks

    def _prof_xlim(self, ax):
        """Height axis of a saved per-time figure (prototype set, MPL set, NRB compare):
        Prof xmin..xmax, 0-15 km by default — the window the live profile panel shows.
        Without it the axis ran to the end of the data (30 km for the prototype)."""
        xmin = _r4_float(self.prof_xmin_var.get())
        xmax = _r4_float(self.prof_xmax_var.get())
        if xmin is not None and xmax is not None and xmax > xmin:
            ax.set_xlim(xmin, xmax)

    def _title_date_suffix(self):
        """'YYYY-MM-DD (HH:MM-HH:MM)' single day, else 'start -- end', from the
        loaded prototype timeline. Empty when nothing is loaded. When the
        'Show date on X-axis' checkbox is OFF, the date is dropped and only the
        HH:MM range is kept (so the title matches the time-only axis)."""
        if not self.t_proto:
            return ""
        ts = [pd.Timestamp(t) for t in self.t_proto if not pd.isna(t)]
        if not ts:
            return ""
        d0, d1 = ts[0], ts[-1]
        show_date = self.rti_show_date_var.get()
        if d0.date() == d1.date():
            if show_date:
                return f"{d0:%Y-%m-%d} ({d0:%H:%M}-{d1:%H:%M})"
            return f"{d0:%H:%M}-{d1:%H:%M}"
        if show_date:
            return f"{d0:%Y-%m-%d %H:%M} -- {d1:%Y-%m-%d %H:%M}"
        return f"{d0:%H:%M} -- {d1:%H:%M}"

    def _title_with_date(self, base):
        """Append the auto date/time range to a base title (blank base → date only).
        Returns "" when 'Show graph title' is OFF, so every RTI/ALT/cloud plot and
        the exported figures come out title-free (for paper figures)."""
        if not self.rti_show_title_var.get():
            return ""
        suf = self._title_date_suffix()
        base = (base or "").strip()
        return f"{base} {suf}".strip() if suf else base

    def _log(self, msg):
        # Step4Page (Display) has no Console widget → print (ASCII-safe for the
        # Windows console, which can't render unicode).
        try:
            print(str(msg).encode("ascii", "replace").decode("ascii"))
        except Exception:
            pass

    def _safe(self, fn, *a, **kw):
        try:
            self.after(0, lambda: fn(*a, **kw))
        except Exception:
            pass

    def _date_tag_for_filename(self):
        """A filesystem-safe date tag from the loaded data, e.g. '2026-07-13' (single
        day) or '2026-07-13_to_2026-07-14' (multi-day). Blank if no timestamps."""
        if not self.t_proto:
            return ""
        ts = [pd.Timestamp(t) for t in self.t_proto if not pd.isna(t)]
        if not ts:
            return ""
        d0, d1 = ts[0], ts[-1]
        if d0.date() == d1.date():
            return f"{d0:%Y-%m-%d}"
        return f"{d0:%Y-%m-%d}_to_{d1:%Y-%m-%d}"
    def apply_alt_settings(self): self._align_alt(); self.refresh_all()

    # ── Channel selection (co / cross / δ) for the RTI panels + profile ────────
    def _refresh_source_menus(self):
        if getattr(self, "_proto_src_menu", None) is not None:
            self._proto_src_menu.configure(values=list(self._proto_mats.keys()) or ["NRB parallel"])
        if getattr(self, "_mpl_src_menu", None) is not None:
            self._mpl_src_menu.configure(values=list(self._mpl_mats.keys()) or ["NRB parallel"])
        if getattr(self, "_prof_src_menu", None) is not None:
            # Profile source = which DATASET to draw; the channel comes from the
            # Prototype/Mini MPL channel dropdowns above.
            opts = ["Prototype", "Mini MPL", "Duo"]
            self._prof_src_menu.configure(values=opts)
            if self.profile_source.get() not in opts:
                self.profile_source.set("Duo")

    def _maybe_auto_scale(self, src):
        # A physical "real" or δ channel does not fit the preset 0-1 colour scale
        # → switch to auto so it renders on its true value range.
        if (not self._source_is_normalized(src)
                and self.scale_mode_var.get() == "preset"):
            self.scale_mode_var.set("auto")

    def _apply_proto_source(self, *_):
        if self._proto_mats:
            self.Z_proto = self._proto_mats.get(self.proto_rti_source.get(), self.Z_proto)
        self._maybe_auto_scale(self.proto_rti_source.get())
        self.refresh_all()

    def _apply_mpl_source(self, *_):
        if self._mpl_mats:
            self.Z_mpl = self._mpl_mats.get(self.mpl_rti_source.get(), self.Z_mpl)
        self._maybe_auto_scale(self.mpl_rti_source.get())
        self.align_and_refresh()

    def _apply_profile_source(self, *_):
        self.refresh_all()

    def _mpl_time_for(self, i):
        """Time of the Mini MPL profile mapped to prototype slot i (the nearest one
        within ±'Max Δt'), or None when no MPL profile is that close."""
        mi = self.match_idx
        if mi is None or self.t_mpl is None or i >= len(mi) or mi[i] is None:
            return None
        try:
            return pd.Timestamp(self.t_mpl[mi[i]])
        except Exception:
            return None

    def _mpl_channel_on_proto(self, ch):
        """Resample an MPL channel matrix onto the prototype (r, t) grid."""
        Zc = self._mpl_mats.get(ch)
        if (Zc is None or self.match_idx is None or self.r_proto is None
                or self.t_proto is None or self.r_mpl is None):
            return None
        nR = len(self.r_proto); nT = len(self.t_proto)
        out = np.full((nR, nT), np.nan)
        for i in range(nT):
            j = self.match_idx[i] if i < len(self.match_idx) else None
            if j is not None:
                out[:, i] = _r4_interp(self.r_mpl, Zc[:, j], self.r_proto)
        return out

    def _denoised_active(self) -> bool:
        """True when the Raw/Denoised radio is on Denoised AND a denoised matrix
        exists (the denoise only applies to the parallel / co channel)."""
        return (self.profile_proto_mode_var.get().strip().lower() == "denoised"
                and self.Z_proto_den is not None)

    def _proto_mat_for(self, ch):
        """Prototype matrix for channel `ch`, honouring the Raw/Denoised radio so
        SAVED figures match what is on screen. Denoise exists only for the
        parallel (co) channel; every other channel returns its raw matrix."""
        if ch == "NRB parallel" and self._denoised_active():
            return self.Z_proto_den
        return self._proto_mats.get(ch)

    def _proto_profile_channel(self):
        """(Z, label, is_normalised) for the profile, using the Prototype channel
        dropdown (the same one that drives the Prototype RTI)."""
        ch = self.proto_rti_source.get()          # "NRB parallel", "NRB perpendicular", "δ_v", ...
        is_norm = self._source_is_normalized(ch)
        label = "Prototype " + ("δ_v" if ch == "δ_v" else ch.replace("NRB ", ""))
        if ch == "NRB parallel":                  # honour Raw/Denoised for the co channel
            mode = self.profile_proto_mode_var.get().strip().lower()
            if mode == "denoised" and self.Z_proto_den is not None:
                return self.Z_proto_den, label + " (Denoised)", is_norm
        return self._proto_mats.get(ch), label, is_norm

    def _mpl_profile_channel(self):
        """(Z_on_proto, label, is_normalised) for the profile, using the Mini MPL
        channel dropdown (resampled onto the prototype range grid)."""
        ch = self.mpl_rti_source.get()
        is_norm = self._source_is_normalized(ch)
        label = "MPL " + ch.replace("NRB ", "")
        return self._mpl_channel_on_proto(ch), label, is_norm

    def _profile_series(self):
        """The list of curves to draw in the profile panel, from Profile source
        (dataset: Prototype / Mini MPL / Duo) x Profile channels (single channel
        from the dropdown, or both parallel + perpendicular). Each item is
        (Z, label, is_norm, dataset, channel)."""
        src = self.profile_source.get()
        both = self.profile_channels.get().startswith("Parallel")
        show_proto = src in ("Prototype", "Duo")
        show_mpl = src in ("Mini MPL", "Duo")
        out = []
        if show_proto:
            if both:
                for ch in ("NRB parallel", "NRB perpendicular"):
                    Z = self._proto_mats.get(ch)
                    if Z is not None:
                        out.append((Z, "Prototype " + ch.replace("NRB ", ""),
                                    self._source_is_normalized(ch), "proto", ch))
            else:
                Z, lbl, nm = self._proto_profile_channel()
                out.append((Z, lbl, nm, "proto", self.proto_rti_source.get()))
        if show_mpl:
            if both:
                for ch in ("NRB parallel", "NRB perpendicular"):
                    Z = self._mpl_channel_on_proto(ch)
                    if Z is not None:
                        out.append((Z, "MPL " + ch.replace("NRB ", ""),
                                    self._source_is_normalized(ch), "mpl", ch))
            else:
                Z, lbl, nm = self._mpl_profile_channel()
                out.append((Z, lbl, nm, "mpl", self.mpl_rti_source.get()))
        return out

    def _profile_curve_style(self, dataset, ch, both):
        """Line style for a profile curve. In both-channel mode, COLOUR encodes
        the channel (parallel=navy, perpendicular=orange) so the two channels are
        easy to tell apart even within a single dataset, and the DASH encodes the
        dataset (Prototype=solid, Mini MPL=dashed). In single-channel mode the
        user's Line-style settings are honoured."""
        if both:
            color = theme.ORANGE if "perpendicular" in str(ch) else theme.NAVY
            ls = "--" if dataset == "mpl" else "-"
            return dict(color=color, linestyle=ls, linewidth=1.5)
        return self._line_style(dataset)

    def _on_manual_scale(self):
        if self.scale_mode_var.get() != "manual":
            self.scale_mode_var.set("manual")
        self.refresh_all()

    def _apply_scale_mode(self):
        mode = self.scale_mode_var.get()
        if mode == "preset":
            self.vmin_var.set(0.0); self.vmax_var.set(1.0)
        elif mode == "auto":
            vals = []
            for Z in (self.Z_proto, self.Z_mpl_on_proto):
                if Z is not None:
                    v = Z[np.isfinite(Z)]
                    if v.size:
                        vals.append(v)
            if vals:
                allv = np.concatenate(vals)
                p1, p99 = np.percentile(allv, [1, 99])
                self.vmin_var.set(float(p1)); self.vmax_var.set(float(p99))

    def _get_cmap(self):
        name = self.cmap_var.get().strip()
        cmap = plt.get_cmap(name if name in CMAP_CHOICES else "jet").copy()
        cmap.set_bad("black")
        return cmap

    def _get_norm(self, vmin, vmax, cmap):
        if self.use_log_color_var.get():
            return mcolors.LogNorm(vmin=max(vmin, 1e-8), vmax=max(vmax, max(vmin, 1e-8) * 10))
        if self.discrete_var.get():
            step = _r4_float(self.step_var.get()) or 0.05
            if step <= 0:
                step = 0.05
            levels = np.arange(vmin, vmax + step, step)
            if levels.size < 2:
                levels = np.array([vmin, vmax])
            return mcolors.BoundaryNorm(levels, ncolors=cmap.N, clip=True)
        return mcolors.Normalize(vmin=vmin, vmax=vmax)

    def _mask(self, Z):
        Z = np.asarray(Z, float)
        if self.use_log_color_var.get():
            return np.ma.masked_where(~np.isfinite(Z) | (Z <= 0), Z)
        return np.ma.masked_invalid(Z)

    def _setup_axes(self):
        self.fig.clear()
        self.ax_rti1 = self.fig.add_subplot(511)
        self.ax_rti2 = self.fig.add_subplot(512)
        self.ax_prof = self.fig.add_subplot(513)
        self.ax_altcmp = self.fig.add_subplot(514)
        self.ax_cloud = self.fig.add_subplot(515)
        self.ax_rti_lines = self.fig.add_subplot(616)  # repositioned by _apply_layout
        self.ax_rti_lines.set_visible(False)
        self.ax_snr = self.fig.add_subplot(717)         # SNR curtain, repositioned too
        self.ax_snr.set_visible(False)
        self.cax1 = self.fig.add_axes([0.935, 0.70, 0.015, 0.17])
        self.cax2 = self.fig.add_axes([0.935, 0.50, 0.015, 0.17])
        self.cax_snr = self.fig.add_axes([0.935, 0.30, 0.015, 0.17])
        self.cax_snr.set_visible(False)
        self.cbar_snr = None

    def _init_blank_plot(self):
        for ax in (self.ax_rti1, self.ax_rti2, self.ax_prof, self.ax_altcmp,
                   self.ax_cloud, self.ax_rti_lines, self.ax_snr):
            ax.clear()
        self._reset_cbars()
        self._apply_layout()
        self.canvas.draw_idle()

    def _reset_cbars(self):
        self.cax1.cla(); self.cax2.cla(); self.cbar1 = self.cbar2 = None
        self.cax1.set_visible(False); self.cax2.set_visible(False)
        self.cax_snr.cla(); self.cbar_snr = None; self.cax_snr.set_visible(False)

    def _apply_layout(self):
        vis = []
        if self.show_proto_var.get(): vis.append(("rti1", self.ax_rti1))
        if self.show_mpl_var.get(): vis.append(("rti2", self.ax_rti2))
        if self.show_rti_lines_var.get(): vis.append(("rtilines", self.ax_rti_lines))
        if self.show_snr_var.get(): vis.append(("snr", self.ax_snr))
        if self.show_profile_var.get(): vis.append(("prof", self.ax_prof))
        if self.show_alt_compare_var.get(): vis.append(("altcmp", self.ax_altcmp))
        if self.show_cloud_panel_var.get(): vis.append(("cloud", self.ax_cloud))
        for ax in (self.ax_rti1, self.ax_rti2, self.ax_prof, self.ax_altcmp,
                   self.ax_cloud, self.ax_rti_lines, self.ax_snr):
            ax.set_visible(False)
        if not vis:
            return
        left_ = 0.07; right_ = 0.885; top_ = 0.93; bottom_ = 0.075
        weights = [1.10 if n.startswith("rti") else 0.72 for n, _ in vis]
        gaps = []
        for i in range(len(vis) - 1):
            cur_name = vis[i][0]; next_name = vis[i + 1][0]
            if cur_name.startswith("rti") and next_name.startswith("rti"):
                gaps.append(0.135)
            elif cur_name.startswith("rti") or next_name.startswith("rti"):
                gaps.append(0.125)
            else:
                gaps.append(0.105)
        total_gap = sum(gaps)
        avail = (top_ - bottom_) - total_gap
        if avail <= 0.2:
            gaps = [0.09] * max(0, len(vis) - 1)
            total_gap = sum(gaps); avail = (top_ - bottom_) - total_gap
        sumw = float(sum(weights))
        heights = [avail * (w / sumw) for w in weights]
        y = top_
        for i, ((nm, ax), h) in enumerate(zip(vis, heights)):
            ax.set_position([left_, y - h, right_ - left_, h])
            ax.set_visible(True)
            if i < len(gaps):
                y = y - h - gaps[i]
            else:
                y = y - h
        self._place_cbars()

    def _place_cbars(self):
        pad, w = 0.012, 0.016
        self.cax1.set_visible(False); self.cax2.set_visible(False)
        rti_axes = []
        if self.show_proto_var.get() and self.ax_rti1.get_visible():
            rti_axes.append(self.ax_rti1)
        if self.show_mpl_var.get() and self.ax_rti2.get_visible():
            rti_axes.append(self.ax_rti2)
        caxes = [self.cax1, self.cax2]
        for ax, cax in zip(rti_axes, caxes):
            p = ax.get_position()
            cax.set_position([p.x1 + pad, p.y0, w, p.height])
            cax.set_visible(True)
        self.cax_snr.set_visible(False)   # SNR panel is a line plot — no colorbar

    def _axis_tick_labels(self):
        """X-axis tick labels honoring the 'Show date on X-axis' checkbox. When
        OFF, strip a leading 'MM-DD ' so only HH:MM remains — even for a span
        that crosses days (where _r4_build_x_labels auto-adds the date)."""
        labs = self.t_labels_hhmm or []
        if self.rti_show_date_var.get():
            return list(labs)
        return [str(s).split()[-1] if str(s).strip() else s for s in labs]

    def _rti_style(self, ax, *, show_xlabel=True, show_xticks=True):
        ax.set_xlabel(self.rti_xlabel_var.get() if show_xlabel else "", labelpad=8)
        ax.set_ylabel(self.rti_ylabel_var.get())
        ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:.0f}"))  # 10,000
        if self.t_labels_hhmm:
            labs = self._axis_tick_labels()
            stepN = max(1, _r4_int(self.rti_tickN_var.get()) or 4)
            xt = np.arange(0, len(self.t_labels_hhmm), stepN)
            ax.set_xticks(xt)
            if show_xticks:
                ax.set_xticklabels([labs[i] for i in xt], rotation=30, ha="right")
                ax.tick_params(axis="x", labelbottom=True, bottom=True, pad=1)
            else:
                ax.set_xticklabels([])
                ax.tick_params(axis="x", labelbottom=False, bottom=False)
        ymin = _r4_float(self.rti_ymin_var.get())
        ymax = _r4_float(self.rti_ymax_var.get())
        ytick = _r4_float(self.rti_ytick_var.get())
        if ymin is not None and ymax is not None and ymax > ymin:
            ax.set_ylim(ymin, ymax)
            # include the ymin floor (120 m) as a labelled tick
            ax.set_yticks(self._yticks_with_floor(ymin, ymax, ytick))

    def _update_cbars(self):
        label = self.cbar_label_var.get()
        self.cbar1 = None; self.cbar2 = None
        visible_images = []
        if self.show_proto_var.get() and self.ax_rti1.get_visible() and self.im1 is not None:
            visible_images.append((self.cax1 if not visible_images else self.cax2, self.im1))
        if self.show_mpl_var.get() and self.ax_rti2.get_visible() and self.im2 is not None:
            visible_images.append((self.cax1 if not visible_images else self.cax2, self.im2))
        for cax in (self.cax1, self.cax2):
            if cax.get_visible():
                cax.cla()
        if len(visible_images) >= 1 and visible_images[0][0].get_visible():
            self.cbar1 = self.fig.colorbar(visible_images[0][1], cax=visible_images[0][0])
            self.cbar1.set_label(label)
        if len(visible_images) >= 2 and visible_images[1][0].get_visible():
            self.cbar2 = self.fig.colorbar(visible_images[1][1], cax=visible_images[1][0])
            self.cbar2.set_label(label)

    def _style_altcmp(self):
        self.ax_altcmp.set_title(self._title_with_date(self.title_altcmp_var.get()), pad=8)
        self.ax_altcmp.set_xlabel(self.alt_xlabel_var.get())
        self.ax_altcmp.set_ylabel(self.alt_ylabel_var.get())
        if self.t_labels_hhmm:
            labs = self._axis_tick_labels()
            stepN = max(1, _r4_int(self.alt_tickN_var.get()) or 4)
            xt = np.arange(0, len(self.t_labels_hhmm), stepN)
            self.ax_altcmp.set_xticks(xt)
            self.ax_altcmp.set_xticklabels(
                [labs[i] for i in xt], rotation=30, ha="right")
            self.ax_altcmp.tick_params(axis="x", pad=2)
        ymin = _r4_float(self.alt_ymin_var.get())
        ymax = _r4_float(self.alt_ymax_var.get())
        ytick = _r4_float(self.alt_ytick_var.get())
        if ymin is not None and ymax is not None and ymax > ymin:
            self.ax_altcmp.set_ylim(ymin, ymax)
            self.ax_altcmp.set_yticks(self._yticks_with_floor(ymin, ymax, ytick))
        self.ax_altcmp.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:.0f}"))
        self.ax_altcmp.grid(True, alpha=0.25)

    def _paper_rc(self):
        """User-configurable font (family / sizes / bold) for the Display figure,
        scoped here so other steps keep their default font."""
        weight = "bold" if self.font_bold.get() else "normal"
        fam = self.font_family.get().strip() or "Times New Roman"

        def _sz(var, default):
            v = _r4_float(var.get())
            return v if (v and v > 0) else default
        return {
            "font.family": fam,
            "mathtext.fontset": "stix",
            "font.weight": weight,
            "text.color": "black",
            "axes.edgecolor": "black", "axes.labelcolor": "black",
            "xtick.color": "black", "ytick.color": "black",
            "axes.titlesize": _sz(self.font_title_size, 17),
            "axes.titleweight": weight, "axes.titlecolor": "black",
            "axes.labelsize": _sz(self.font_label_size, 15), "axes.labelweight": weight,
            "xtick.labelsize": _sz(self.font_tick_size, 12),
            "ytick.labelsize": _sz(self.font_tick_size, 12),
            "legend.fontsize": _sz(self.font_legend_size, 12),
        }

    def refresh_all(self):
        with plt.rc_context(self._paper_rc()):
            self._draw_all()

    def _draw_all(self):
        for ax in (self.ax_rti1, self.ax_rti2, self.ax_prof, self.ax_altcmp,
                   self.ax_cloud, self.ax_rti_lines, self.ax_snr):
            ax.clear()
        self._reset_cbars(); self._apply_layout()
        cmap = self._get_cmap()
        interp = self.interp_var.get().strip()
        if interp not in INTERP_CHOICES:
            interp = "nearest"
        vmin = float(self.vmin_var.get())
        vmax = float(self.vmax_var.get())
        if vmax <= vmin:
            vmax = vmin + 1e-6
        norm = self._get_norm(vmin, vmax, cmap)
        self.im1 = None
        if (self.show_proto_var.get() and self.ax_rti1.get_visible()
                and self.Z_proto is not None and self.r_proto is not None):
            Zm = self._mask(np.clip(self.Z_proto, vmin, vmax)
                            if self.scale_mode_var.get() == "preset" else self.Z_proto)
            self.im1 = self.ax_rti1.imshow(
                Zm, aspect="auto", origin="lower",
                extent=[0, Zm.shape[1] - 1,
                        float(np.nanmin(self.r_proto)), float(np.nanmax(self.r_proto))],
                cmap=cmap, norm=norm, interpolation=interp, resample=False)
        if self.ax_rti1.get_visible():
            self.ax_rti1.set_title(self._title_with_date(self.title_rti_proto_var.get()), pad=8)
            self._rti_style(self.ax_rti1, show_xlabel=True, show_xticks=True)
        self.im2 = None
        if (self.show_mpl_var.get() and self.ax_rti2.get_visible()
                and self.Z_mpl_on_proto is not None and self.r_proto is not None):
            Zm = self._mask(np.clip(self.Z_mpl_on_proto, vmin, vmax)
                            if self.scale_mode_var.get() == "preset" else self.Z_mpl_on_proto)
            self.im2 = self.ax_rti2.imshow(
                Zm, aspect="auto", origin="lower",
                extent=[0, Zm.shape[1] - 1,
                        float(np.nanmin(self.r_proto)), float(np.nanmax(self.r_proto))],
                cmap=cmap, norm=norm, interpolation=interp, resample=False)
        if self.ax_rti2.get_visible():
            self.ax_rti2.set_title(self._title_with_date(self.title_rti_mpl_var.get()), pad=8)
            self._rti_style(self.ax_rti2, show_xlabel=True, show_xticks=True)
        if self.show_alt_overlay_var.get() and self.t_labels_hhmm:
            x = np.arange(len(self.t_labels_hhmm))
            # White line + black halo stays visible over ANY colormap value
            # (a plain red line vanishes inside the red high-NRB aerosol band).
            _alt_stroke = [mpe.withStroke(linewidth=3.4, foreground="black")]
            if self.ax_rti1.get_visible() and self.alt_proto_by_slot is not None:
                self.ax_rti1.plot(x, self.alt_proto_by_slot.astype(float),
                                  color="white", lw=1.6, alpha=1.0,
                                  path_effects=_alt_stroke)
                # colour each ALT point by its δ feature (aerosol/cloud)
                self._draw_alt_feature_markers(self.ax_rti1, self.alt_proto_by_slot)
            if self.ax_rti2.get_visible() and self.alt_mpl_by_slot is not None:
                # MPL ALT in a distinct colour (amber) so it is clearly the MPL
                # panel's own line, not confused with the proto white line.
                self.ax_rti2.plot(x, self.alt_mpl_by_slot.astype(float),
                                  color="#FFD400", lw=1.6, alpha=1.0,
                                  path_effects=_alt_stroke)
        if (self.show_profile_var.get() and self.ax_prof.get_visible()) or \
           (self.show_snr_var.get() and self.ax_snr.get_visible()):
            self.update_profile_plot(True)   # also refreshes the SNR line panel
        else:
            self._update_markers()
        if self.show_alt_compare_var.get() and self.ax_altcmp.get_visible():
            self._style_altcmp()
            if self.t_labels_hhmm and self.alt_proto_by_slot is not None:
                x = np.arange(len(self.t_labels_hhmm))
                # Prototype first, MPL dashed on top: guided ALT tracks MPL
                # closely (~140 m apart), so a thin MPL line drawn under the
                # thick proto line gets hidden. Dashed + on top keeps both.
                proto_lab = (self.alt_proto_legend.get().strip()
                             or f"Prototype ALT ({self.alt_proto_col.get()})")
                mpl_lab = self.alt_mpl_legend.get().strip() or "MPL ALT"
                self.ax_altcmp.plot(x, self.alt_proto_by_slot.astype(float),
                                    zorder=2, label=proto_lab,
                                    **self._line_style("proto"))
                if self.alt_mpl_by_slot is not None:
                    self.ax_altcmp.plot(x, self.alt_mpl_by_slot.astype(float),
                                        zorder=3, label=mpl_lab,
                                        **self._line_style("mpl"))
                # colour each prototype ALT point by δ feature (with legend here)
                self._draw_alt_feature_markers(self.ax_altcmp, self.alt_proto_by_slot,
                                               label=True)
                self.ax_altcmp.legend()

        # ── Cloud markers on RTI ───────────────────────────────────────────
        if self.show_cloud_markers_var.get():
            self._draw_cloud_markers()

        # ── Cloud layers panel ─────────────────────────────────────────────
        if self.show_cloud_panel_var.get() and self.ax_cloud.get_visible():
            self._draw_cloud_panel()

        # ── RTI-as-lines panel (stacked vertical profiles, proto vs MPL) ────
        if self.show_rti_lines_var.get() and self.ax_rti_lines.get_visible():
            self._render_rti_lines_panel(self.fig, self.ax_rti_lines)

        self._update_cbars()
        # Force the tick-label weight explicitly (rc font.weight does not always
        # survive tick regeneration). Honours the Bold toggle.
        _tw = "bold" if self.font_bold.get() else "normal"
        for ax in (self.ax_rti1, self.ax_rti2, self.ax_prof, self.ax_altcmp,
                   self.ax_cloud, self.ax_rti_lines, self.ax_snr):
            for lab in (ax.get_xticklabels() + ax.get_yticklabels()):
                lab.set_fontweight(_tw)
        for cb in (getattr(self, "cbar1", None), getattr(self, "cbar2", None),
                   getattr(self, "cbar_snr", None)):
            if cb is not None:
                for lab in cb.ax.get_yticklabels():
                    lab.set_fontweight(_tw)
        if self._mpl_cid is None:
            self._mpl_cid = self.canvas.mpl_connect("button_press_event", self._on_click)
        # Synchronous draw so tick labels are generated INSIDE the paper rc_context
        # (a deferred draw_idle would regenerate them with the default thin font).
        self.canvas.draw()

    def _get_sel(self):
        sel = list(self.time_list.curselection())
        if not sel and self.t_list_labels:
            sel = [0]; self.time_list.selection_set(0)
        return sel

    def _get_proto_mat(self):
        mode = self.profile_proto_mode_var.get().strip().lower()
        if mode == "denoised":
            if self.Z_proto_den is not None:
                return self.Z_proto_den, "Denoised", None
            return None, "Denoised", f"Load {DENOISED_SHEET} from ALT file first"
        return self.Z_proto, "Raw", None

    def update_profile_plot(self, redraw_markers=False):
        self.ax_prof.clear()
        self.ax_prof.set_title(self._title_with_date(self.title_prof_var.get()), pad=10)
        self.ax_prof.set_xlabel(self.prof_xlabel_var.get())
        self.ax_prof.set_ylabel(self.prof_ylabel_var.get())
        if self.r_proto is None or not self._proto_mats:
            self.ax_prof.text(0.5, 0.5, "Load Prototype first",
                              ha="center", va="center", transform=self.ax_prof.transAxes)
            return
        # Profile source picks the DATASET (Prototype / Mini MPL / Duo); Profile
        # channels picks a single channel (from the channel dropdown) or both
        # parallel + perpendicular of each shown dataset.
        series = self._profile_series()
        if not any(s[0] is not None for s in series):
            msg = ("Mini MPL: load / align MPL first"
                   if self.profile_source.get() == "Mini MPL"
                   else "No data (load / align first)")
            self.ax_prof.text(0.5, 0.5, msg, ha="center", va="center",
                              transform=self.ax_prof.transAxes)
            self._update_markers(); return
        r = self.r_proto
        both = self.profile_channels.get().startswith("Parallel")
        proto_pref = self.proto_legend_prefix.get().strip()
        mpl_pref = self.mpl_legend_prefix.get().strip()
        sel = self._get_sel()
        lc = 0
        all_norm = True
        for (Z, lbl, nm, dataset, ch) in series:
            if Z is None:
                continue
            all_norm = all_norm and nm
            style = self._profile_curve_style(dataset, ch, both)
            pref = proto_pref if dataset == "proto" else mpl_pref
            base = lbl if both else (pref or lbl)
            for idx in sel[:10]:
                if idx >= Z.shape[1]:
                    continue
                y = Z[:, idx]; m = np.isfinite(y)
                if m.any():
                    self.ax_prof.plot(r[m], y[m],
                                      label=f"{base} {self.t_labels_hhmm[idx]}", **style)
                    lc += 1
        self.ax_prof.grid(True, alpha=0.25)
        self.ax_prof.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:.0f}"))  # Range 2,000
        if lc > 0:
            self.ax_prof.legend()
        try:
            xmin = _r4_float(self.prof_xmin_var.get())
            xmax = _r4_float(self.prof_xmax_var.get())
            ymin = _r4_float(self.prof_ymin_var.get())
            ymax = _r4_float(self.prof_ymax_var.get())
            if xmin is not None and xmax is not None and xmax > xmin:
                self.ax_prof.set_xlim(xmin, xmax)
            # Clamp Y (default 0-1) only when EVERY shown curve is normalised;
            # a physical "(real)" or δ curve auto-scales to its own range.
            if all_norm and ymin is not None and ymax is not None and ymax > ymin:
                self.ax_prof.set_ylim(ymin, ymax)
        except Exception:
            pass
        self._update_markers()
        # The SNR line panel tracks the same time selection → refresh it here so a
        # profile-time change updates it too, then push the redraw to screen.
        self._refresh_snr_panel()
        self.canvas.draw_idle()

    @staticmethod
    def _source_is_normalized(src: str) -> bool:
        """A source is 0-1 normalised unless it is a physical '(real)' channel,
        a raw-counts channel, or the depolarization ratio δ."""
        s = str(src)
        return ("(real)" not in s) and ("δ" not in s) and ("raw" not in s)

    def _update_markers(self):
        for ln in self.sel_lines:
            try:
                ln.remove()
            except Exception:
                pass
        self.sel_lines = []
        for idx in self._get_sel():
            for ax in (self.ax_rti1, self.ax_rti2):
                if ax.get_visible():
                    self.sel_lines.append(ax.axvline(idx, color="white", lw=1.0, alpha=0.85))

    # ── Cloud visualization ────────────────────────────────────────────────
    # Per-layer colors (white / cyan / pink stand out on jet/turbo colormap).
    _CLOUD_COLORS = ["#FFFFFF", "#22D3EE", "#FF3257", "#FACC15"]

    def _draw_cloud_markers(self):
        """Overlay cloud base (circle) and top (triangle) markers on the RTI axes."""
        if self.cloud_base_by_slot is None or not self.t_labels_hhmm:
            return
        x = np.arange(len(self.t_labels_hhmm))
        rti_axes = [ax for ax in (self.ax_rti1, self.ax_rti2) if ax.get_visible()]
        for ax in rti_axes:
            for layer in range(1, self.cloud_max_layer + 1):
                base = self.cloud_base_by_slot.get(layer)
                top = self.cloud_top_by_slot.get(layer)
                if base is None:
                    continue
                color = self._CLOUD_COLORS[(layer - 1) % len(self._CLOUD_COLORS)]
                m_base = np.isfinite(base)
                if np.any(m_base):
                    # connect base-top with thin vertical lines
                    if top is not None:
                        for xi in x[m_base]:
                            b, t = base[xi], top[xi]
                            if np.isfinite(b) and np.isfinite(t):
                                ax.plot([xi, xi], [b, t], color=color,
                                        lw=0.7, alpha=0.55)
                    ax.scatter(x[m_base], base[m_base], s=18, marker="o",
                               facecolors="none", edgecolors=color, linewidths=1.1,
                               alpha=0.95, zorder=5,
                               label=f"Cloud {layer} base" if ax is rti_axes[0] else None)
                if top is not None:
                    m_top = np.isfinite(top)
                    if np.any(m_top):
                        ax.scatter(x[m_top], top[m_top], s=20, marker="v",
                                   facecolors=color, edgecolors=color, linewidths=0.8,
                                   alpha=0.85, zorder=5)

    def _draw_cloud_panel(self):
        """Dedicated panel: cloud base/top time series per layer + cloud fraction."""
        ax = self.ax_cloud
        ax.clear()
        ax.set_title("Cloud Layers", pad=8)
        ax.set_xlabel(self.rti_xlabel_var.get())
        ax.set_ylabel("Height (m)")

        if self.cloud_base_by_slot is None or not self.t_labels_hhmm:
            ax.text(0.5, 0.5, "Load ALT file with Cloud_results sheet",
                    ha="center", va="center", transform=ax.transAxes, fontsize=9)
            return

        x = np.arange(len(self.t_labels_hhmm))
        # x-axis ticks (reuse RTI tick step)
        stepN = max(1, _r4_int(self.rti_tickN_var.get()) or 4)
        xt = np.arange(0, len(self.t_labels_hhmm), stepN)
        labs = self._axis_tick_labels()
        ax.set_xticks(xt)
        ax.set_xticklabels([labs[i] for i in xt], rotation=30, ha="right")
        ax.tick_params(axis="x", labelsize=8)
        ax.tick_params(axis="y", labelsize=8)

        total_slots = len(x)
        any_cloud = np.zeros(total_slots, dtype=bool)
        for layer in range(1, self.cloud_max_layer + 1):
            base = self.cloud_base_by_slot.get(layer)
            top = self.cloud_top_by_slot.get(layer)
            if base is None:
                continue
            color = self._CLOUD_COLORS[(layer - 1) % len(self._CLOUD_COLORS)]
            # Use a darker variant for line visibility on white panel
            line_color = {"#FFFFFF": "#94A3B8"}.get(color, color)
            m = np.isfinite(base)
            any_cloud |= m
            if np.any(m):
                ax.plot(x[m], base[m], "o-", color=line_color, ms=3, lw=1.0,
                        alpha=0.9, label=f"Layer {layer} base")
                if top is not None:
                    mt = np.isfinite(top)
                    if np.any(mt):
                        ax.plot(x[mt], top[mt], "v--", color=line_color, ms=3, lw=0.8,
                                alpha=0.7, label=f"Layer {layer} top")
                        # fill between base and top
                        both = m & mt
                        if np.any(both):
                            ax.fill_between(x[both], base[both], top[both],
                                            color=line_color, alpha=0.12)

        # Cloud fraction annotation
        n_cloud = int(np.sum(any_cloud))
        frac = 100.0 * n_cloud / total_slots if total_slots else 0.0
        ax.text(0.015, 0.95, f"Cloud fraction: {frac:.0f}%  ({n_cloud}/{total_slots} slots)",
                transform=ax.transAxes, ha="left", va="top", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.25", facecolor=theme.CREAM,
                          edgecolor=theme.ORANGE))

        ymin = _r4_float(self.rti_ymin_var.get())
        ymax = _r4_float(self.rti_ymax_var.get())
        if ymin is not None and ymax is not None and ymax > ymin:
            ax.set_ylim(ymin, ymax)
        ax.grid(True, alpha=0.25)
        if self.cloud_max_layer >= 1 and n_cloud > 0:
            ax.legend(fontsize=7, loc="upper right", ncol=2)

    def _on_click(self, event):
        if self.t_list_labels is None:
            return
        if event.inaxes not in (self.ax_rti1, self.ax_rti2):
            return
        if event.xdata is None:
            return
        idx = max(0, min(len(self.t_list_labels) - 1, int(round(event.xdata))))
        self.time_list.selection_clear(0, tk.END)
        self.time_list.selection_set(idx)
        self.time_list.see(idx)
        self.update_profile_plot(True)
        self.canvas.draw_idle()

    # ── Save (with figsize chooser) ────────────────────────────────────────
    def _savefig(self, fig, path, dpi, bbox="tight"):
        """Save a figure. CMYK mode → RGB rendered then converted to a CMYK TIFF
        (print), else a normal RGB PNG. Returns the path actually written."""
        if self.cmyk_var.get():
            import io
            from PIL import Image
            base, ext = os.path.splitext(path)
            if ext.lower() not in (".tif", ".tiff"):
                path = base + ".tif"
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=dpi, bbox_inches=bbox, pad_inches=0.15)
            buf.seek(0)
            Image.open(buf).convert("RGB").convert("CMYK").save(
                path, format="TIFF", dpi=(dpi, dpi))
        else:
            fig.savefig(path, dpi=dpi, bbox_inches=bbox, pad_inches=0.15)
        return path

    def _save_ext(self):
        return ".tif" if self.cmyk_var.get() else ".png"

    def save_png(self):
        dlg = FigsizeDialog(self.winfo_toplevel())
        if dlg.result is None:
            return
        w, h, dpi = dlg.result
        ext = self._save_ext()
        fp = filedialog.asksaveasfilename(
            defaultextension=ext,
            filetypes=[("TIFF (CMYK)", "*.tif")] if ext == ".tif" else [("PNG", "*.png")])
        if not fp:
            return
        try:
            orig = self.fig.get_size_inches()
            with plt.rc_context(self._paper_rc()):
                self.fig.set_size_inches(w, h)
                self.fig.canvas.draw()          # render ticks under the paper rc
                fp = self._savefig(self.fig, fp, dpi)
            self.fig.set_size_inches(orig)
            self.refresh_all()
            messagebox.showinfo("Saved", f"Saved ({w:g}×{h:g} in @ {dpi} DPI):\n{fp}")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def _render_rti_panel(self, fig, ax, Z, title_base, which):
        """Draw one RTI heatmap (+ colorbar + optional ALT overlay) on a fresh ax."""
        if Z is None or self.r_proto is None:
            ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
            return
        cmap = self._get_cmap()
        interp = self.interp_var.get().strip()
        if interp not in INTERP_CHOICES:
            interp = "nearest"
        vmin = float(self.vmin_var.get()); vmax = float(self.vmax_var.get())
        if vmax <= vmin:
            vmax = vmin + 1e-6
        norm = self._get_norm(vmin, vmax, cmap)
        Zm = self._mask(np.clip(Z, vmin, vmax)
                        if self.scale_mode_var.get() == "preset" else Z)
        im = ax.imshow(
            Zm, aspect="auto", origin="lower",
            extent=[0, Zm.shape[1] - 1,
                    float(np.nanmin(self.r_proto)), float(np.nanmax(self.r_proto))],
            cmap=cmap, norm=norm, interpolation=interp, resample=False)
        ax.set_title(self._title_with_date(title_base), pad=8)
        self._rti_style(ax, show_xlabel=True, show_xticks=True)
        cb = fig.colorbar(im, ax=ax, pad=0.02)
        cb.set_label(self.cbar_label_var.get())
        if self.show_alt_overlay_var.get() and self.t_labels_hhmm:
            x = np.arange(len(self.t_labels_hhmm))
            stroke = [mpe.withStroke(linewidth=3.4, foreground="black")]
            if which == "proto" and self.alt_proto_by_slot is not None:
                ax.plot(x, self.alt_proto_by_slot.astype(float),
                        color="white", lw=1.6, path_effects=stroke)
            elif which == "mpl" and self.alt_mpl_by_slot is not None:
                ax.plot(x, self.alt_mpl_by_slot.astype(float),
                        color="#FFD400", lw=1.6, path_effects=stroke)
        tw = "bold" if self.font_bold.get() else "normal"
        for lab in (ax.get_xticklabels() + ax.get_yticklabels()):
            lab.set_fontweight(tw)
        for lab in cb.ax.get_yticklabels():
            lab.set_fontweight(tw)

    def _refresh_snr_panel(self):
        """Re-render the SNR line panel if it is visible (selection-dependent,
        like the Profile view)."""
        if self.show_snr_var.get() and self.ax_snr.get_visible():
            self.ax_snr.clear()
            self._render_snr_panel(self.ax_snr)

    def _render_snr_panel(self, ax):
        """SNR as LINE profiles (like Step 2): SNR vs Height for the selected
        time(s), on a log-y axis, with the SNR=3 trusted threshold marked."""
        Z = self.Z_proto_snr
        if Z is None or self.r_proto is None:
            ax.text(0.5, 0.5, "no SNR data (needs the 'SNR' sheet)",
                    ha="center", va="center", transform=ax.transAxes)
            return None
        Z = np.asarray(Z, float); r = np.asarray(self.r_proto, float)
        lc = 0
        for idx in self._get_sel()[:10]:
            if idx >= Z.shape[1]:
                continue
            y = Z[:, idx]
            m = np.isfinite(r) & np.isfinite(y) & (y > 0)
            if m.any():
                ax.plot(r[m], y[m], lw=1.3, label=f"SNR {self.t_labels_hhmm[idx]}")
                lc += 1
        ax.axhline(3.0, color="#e24a3b", lw=1.2, ls="--",
                   label="trusted (SNR=3)" if lc else None)
        ax.set_yscale("log"); ax.set_ylim(0.3, 300)
        ax.set_xlabel("Height (m)"); ax.set_ylabel("SNR")
        ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:.0f}"))
        xmin = _r4_float(self.prof_xmin_var.get()); xmax = _r4_float(self.prof_xmax_var.get())
        if xmin is not None and xmax is not None and xmax > xmin:
            ax.set_xlim(xmin, xmax)
        ax.set_title(self._title_with_date("Prototype SNR (parallel)"), pad=8)
        ax.grid(True, which="both", alpha=0.2)
        if lc:
            ax.legend()
        return None

    def _denoise_matrix(self, Z):
        """Every profile of Z through the FFT low-pass ALT uses (Z itself when
        pbl_engine is missing) — the perpendicular counterpart of Z_proto_den."""
        if Z is None or not _HAS_PBL_DENOISE or self.r_proto is None:
            return Z
        r = np.asarray(self.r_proto, float)
        out = np.array(Z, float, copy=True)
        for i in range(out.shape[1]):
            try:
                out[:, i], _ = _pbl_denoise(r, np.asarray(Z[:, i], float),
                                            _PBL_FC, _PBL_ORDER, _PBL_PAD)
            except Exception:
                pass
        return out

    def _render_rti_lines_panel(self, fig, ax, channel=None):
        """5th summary figure — the RTI drawn as LINES instead of a heatmap:
        each time slot's NRB profile is a vertical curve anchored at its own
        timestamp on the x-axis, deflecting rightward by the (normalised) NRB
        amplitude. Prototype (denoised) in teal, the nearest-sample MiniMPL in
        red, with the gap between them shaded — a compact 'small-multiples'
        comparison of every profile across the day.

        channel="NRB parallel" / "NRB perpendicular" draws that channel of BOTH
        datasets (the summary saves one of each); None keeps the live view
        (denoised parallel prototype vs the selected Mini MPL channel)."""
        import matplotlib.dates as mdates
        from matplotlib.lines import Line2D
        if channel is None:
            Zp = self.Z_proto_den if self.Z_proto_den is not None \
                else self._proto_mats.get("NRB parallel")
            Zm = self.Z_mpl_on_proto
        else:
            Zp = (self.Z_proto_den if channel == "NRB parallel" and self.Z_proto_den is not None
                  else self._denoise_matrix(self._proto_mats.get(channel)))
            Zm = self._mpl_channel_on_proto(channel)
        if Zp is None or self.r_proto is None:
            ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
            return
        r = np.asarray(self.r_proto, float)          # metres — same Y axis as the other RTIs
        ts = [pd.Timestamp(t) if not pd.isna(t) else None for t in (self.t_proto or [])]
        xnum = np.array([mdates.date2num(t.to_pydatetime()) if t is not None else np.nan
                         for t in ts], float)
        valid = np.sort(xnum[np.isfinite(xnum)])
        gap = float(np.median(np.diff(valid))) if valid.size >= 2 else (10.0 / 1440.0)
        # A full-amplitude (=1) profile deflects 0.8 of the slot spacing, so even the
        # widest near-field spike stops short of the next profile → no overlap.
        xscale = gap * 0.8
        # Each profile is normalised by its max in the lower troposphere (0.15-6 km),
        # so a brighter cirrus or far-range noise above 6 km reads 3-10x (10 Nov 2026:
        # up to 10.6 on ⊥) and ran across many slots once the axis reached 15 km. The
        # deflection is capped at the colour-bar top (vmax, 1 by default) — a flat
        # full-width stretch here is the dark red of the heatmap RTI.
        try:
            vtop = float(self.vmax_var.get())
        except Exception:
            vtop = 1.0
        if not (np.isfinite(vtop) and vtop > 0):
            vtop = 1.0
        ymin = _r4_float(self.rti_ymin_var.get()); ymax = _r4_float(self.rti_ymax_var.get())
        y0, y1 = (ymin, ymax) if (ymin is not None and ymax is not None and ymax > ymin) \
            else (float(np.nanmin(r)), float(np.nanmax(r)))
        TEAL, RED = "#2b8ca6", "#e24a3b"
        nT = int(Zp.shape[1])
        for i in range(nT):
            x0 = xnum[i] if i < xnum.size else np.nan
            if not np.isfinite(x0):
                continue
            yp = Zp[:, i].astype(float)
            mp = np.isfinite(yp) & (r >= y0) & (r <= y1)
            if not mp.any():
                continue
            ax.axvline(x0, color="#c9ced6", lw=0.5, zorder=1)
            xp = x0 + xscale * np.clip(yp / vtop, 0.0, 1.0)
            if Zm is not None and i < Zm.shape[1]:
                ym = Zm[:, i].astype(float)
                mm = np.isfinite(ym) & (r >= y0) & (r <= y1)
                if mm.any():
                    xm = x0 + xscale * np.clip(ym / vtop, 0.0, 1.0)
                    both = mp & mm
                    ax.fill_betweenx(r[both], xm[both], xp[both],
                                     color="#8a8f98", alpha=0.30, lw=0, zorder=2)
                    ax.fill_betweenx(r[mm], x0, xm[mm], color=RED, alpha=0.10, lw=0, zorder=2)
                    ax.plot(xm[mm], r[mm], color=RED, lw=0.8, zorder=4)
            ax.fill_betweenx(r[mp], x0, xp[mp], color=TEAL, alpha=0.10, lw=0, zorder=3)
            ax.plot(xp[mp], r[mp], color=TEAL, lw=0.8, zorder=5)
        if valid.size:
            ax.set_xlim(valid.min() - gap * 0.5, valid.max() + xscale + gap * 0.5)
        # Y axis in metres, matching the other RTIs (RTI ymin/ymax + ytick step)
        ax.set_ylim(y0, y1)
        ax.set_ylabel(self.rti_ylabel_var.get())
        ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:.0f}"))
        ytick = _r4_float(self.rti_ytick_var.get())
        if ymin is not None and ymax is not None and ymax > ymin:
            ax.set_yticks(self._yticks_with_floor(ymin, ymax, ytick))
        # X ticks at the ACTUAL profile timestamps, stepped by 'RTI tickN' and
        # honouring the Show-date checkbox — not auto hour ticks.
        labs = self._axis_tick_labels()
        stepN = max(1, _r4_int(self.rti_tickN_var.get()) or 4)
        idxs = [i for i in range(0, nT, stepN)
                if i < xnum.size and np.isfinite(xnum[i]) and i < len(labs)]
        ax.set_xticks([xnum[i] for i in idxs])
        ax.set_xticklabels([labs[i] for i in idxs], rotation=30, ha="right")
        ax.set_xlabel(self.rti_xlabel_var.get())
        ax.set_title(self._title_with_date(
            "Prototype vs Mini MPL" + (f" ({channel.split()[-1]})" if channel else "")), pad=8)
        ax.grid(True, axis="y", alpha=0.20)
        # Legend in the upper-left empty region (above the aerosol layer) with an
        # opaque box, so it never sits on top of the profile lines.
        leg = ax.legend([Line2D([0], [0], color=TEAL, lw=1.4),
                         Line2D([0], [0], color=RED, lw=1.4)],
                        ["Prototype", "Mini MPL"], loc="upper left", framealpha=0.95)
        leg.set_zorder(20)
        tw = "bold" if self.font_bold.get() else "normal"
        for lab in (ax.get_xticklabels() + ax.get_yticklabels()):
            lab.set_fontweight(tw)
        for lab in ax.get_yticklabels():
            lab.set_fontweight(tw)

    def save_rti_pair(self):
        """Export Mini MPL + Prototype RTI side-by-side in a single figure."""
        if self.Z_proto is None:
            messagebox.showinfo("No data", "Load Prototype first."); return
        dlg = FigsizeDialog(self.winfo_toplevel())
        if dlg.result is None:
            return
        w, h, dpi = dlg.result
        ext = self._save_ext()
        fp = filedialog.asksaveasfilename(
            defaultextension=ext,
            filetypes=[("TIFF (CMYK)", "*.tif")] if ext == ".tif" else [("PNG", "*.png")])
        if not fp:
            return
        try:
            with plt.rc_context(self._paper_rc()):
                fig = plt.Figure(figsize=(w * 2, h))   # double width for 2 panels
                ax1 = fig.add_subplot(121)   # Mini MPL (left, like the example)
                ax2 = fig.add_subplot(122)   # Prototype (right)
                fig.subplots_adjust(wspace=0.14, left=0.06, right=0.96)
                self._render_rti_panel(fig, ax1, self.Z_mpl_on_proto,
                                       self.title_rti_mpl_var.get(), "mpl")
                self._render_rti_panel(fig, ax2, self.Z_proto,
                                       self.title_rti_proto_var.get(), "proto")
                fp = self._savefig(fig, fp, dpi)
            messagebox.showinfo("Saved", f"Saved RTI pair (MPL + Prototype):\n{fp}")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    # The whole-day summary is saved for both polarisation channels:
    # (filename tag, word for the titles, matrix key in _proto_mats / _mpl_mats)
    SUMMARY_CHANNELS = [("parallel", "parallel", "NRB parallel"),
                        ("perpendicular", "perpendicular", "NRB perpendicular")]

    def save_all_figures(self, folder=None, size=None, announce=True):
        """Whole-day summary for BOTH channels, parallel and perpendicular: the
        Prototype RTI, the Mini MPL RTI, the side-by-side RTI pair and the
        RTI-as-lines overlay of each (<suffix>_parallel / <suffix>_perpendicular),
        plus the ALT compare once — the ALT does not depend on the channel. One
        size/DPI prompt, one base name. When `folder` is given (batch mode) the
        files land there as <date>_<suffix>, using `size` and no messagebox.
        A channel a workbook does not carry is skipped and listed."""
        if self.Z_proto is None:
            if announce:
                messagebox.showinfo("No data", "Load Prototype first.")
            return
        if size is None:
            dlg = FigsizeDialog(self.winfo_toplevel())
            if dlg.result is None:
                return
            size = dlg.result
        w, h, dpi = size
        ext = self._save_ext()
        date_tag = self._date_tag_for_filename()
        if folder is not None:
            stem = str(Path(folder) / (date_tag or "figure"))
        else:
            base = filedialog.asksaveasfilename(
                defaultextension=ext,
                filetypes=[("TIFF (CMYK)", "*.tif")] if ext == ".tif" else [("PNG", "*.png")],
                initialfile=(f"{date_tag}{ext}" if date_tag else None),
                title="Base name — 9 files saved with suffixes (parallel + perpendicular)")
            if not base:
                return
            stem = os.path.splitext(base)[0]
        written: List[str] = []
        missing: List[str] = []
        vars_ = (self.show_proto_var, self.show_mpl_var, self.show_profile_var,
                 self.show_alt_compare_var, self.show_cloud_panel_var,
                 self.show_rti_lines_var, self.show_snr_var)
        only = {"proto": (True, False, False, False, False, False, False),
                "mpl":   (False, True, False, False, False, False, False),
                "alt":   (False, False, False, True, False, False, False)}
        saved_vis = tuple(v.get() for v in vars_)
        saved_src = (self.proto_rti_source.get(), self.mpl_rti_source.get())
        saved_titles = (self.title_rti_proto_var.get(), self.title_rti_mpl_var.get())
        orig = self.fig.get_size_inches()

        def panel(cfg, name):
            """Show one stacked panel alone at the chosen size and save it."""
            for v, val in zip(vars_, cfg):
                v.set(val)
            self.fig.set_size_inches(w, h)
            self.refresh_all()
            with plt.rc_context(self._paper_rc()):
                written.append(self._savefig(self.fig, f"{stem}_{name}{ext}", dpi))

        def wide(name, draw):
            """A double-width figure (each panel keeps the chosen aspect)."""
            with plt.rc_context(self._paper_rc()):
                fig = plt.Figure(figsize=(w * 2, h))
                draw(fig)
                written.append(self._savefig(fig, f"{stem}_{name}{ext}", dpi))

        try:
            for tag, word, key in self.SUMMARY_CHANNELS:
                has_p, has_m = key in self._proto_mats, key in self._mpl_mats
                if not (has_p and has_m):
                    missing.append(f"{word}: " + ", ".join(
                        n for n, ok in (("prototype", has_p), ("Mini MPL", has_m)) if not ok))
                if not (has_p or has_m):
                    continue
                # both datasets on this channel, as the two channel dropdowns would set them
                if has_p:
                    self.proto_rti_source.set(key); self.Z_proto = self._proto_mats[key]
                if has_m:
                    self.mpl_rti_source.set(key); self.Z_mpl = self._mpl_mats[key]
                    self.align_and_refresh()             # Mini MPL resampled onto the prototype grid
                self.title_rti_proto_var.set(f"{saved_titles[0]} ({word})".strip())
                self.title_rti_mpl_var.set(f"{saved_titles[1]} ({word})".strip())
                if has_p:
                    panel(only["proto"], f"prototype_rti_{tag}")
                if has_m:
                    panel(only["mpl"], f"mpl_rti_{tag}")
                if has_p and has_m:
                    def pair(fig):
                        ax1 = fig.add_subplot(121); ax2 = fig.add_subplot(122)
                        fig.subplots_adjust(wspace=0.14, left=0.06, right=0.96)
                        self._render_rti_panel(fig, ax1, self.Z_mpl_on_proto,
                                               self.title_rti_mpl_var.get(), "mpl")
                        self._render_rti_panel(fig, ax2, self.Z_proto,
                                               self.title_rti_proto_var.get(), "proto")

                    def lines(fig, key=key):
                        ax = fig.add_subplot(111)
                        fig.subplots_adjust(left=0.06, right=0.98, bottom=0.16, top=0.92)
                        self._render_rti_lines_panel(fig, ax, channel=key)
                    wide(f"rti_pair_{tag}", pair)
                    wide(f"rti_lines_{tag}", lines)
            panel(only["alt"], "alt_compare")
        except Exception as e:
            messagebox.showerror("Error", str(e))
        finally:
            for v, val in zip(vars_, saved_vis):
                v.set(val)
            self.title_rti_proto_var.set(saved_titles[0]); self.title_rti_mpl_var.set(saved_titles[1])
            self.proto_rti_source.set(saved_src[0]); self.mpl_rti_source.set(saved_src[1])
            if self._proto_mats:
                self.Z_proto = self._proto_mats.get(saved_src[0], self.Z_proto)
            if self._mpl_mats:
                self.Z_mpl = self._mpl_mats.get(saved_src[1], self.Z_mpl)
            self.fig.set_size_inches(orig)
            self.align_and_refresh()
            self.canvas.draw_idle()
        if missing:
            self._log("summary: no " + "; ".join(missing) + " channel in the workbook — skipped")
        if written and announce:
            messagebox.showinfo(f"Saved {len(written)} images",
                                "\n".join(written)
                                + ("\n\nSkipped (channel not in the workbook): " + "; ".join(missing)
                                   if missing else ""))
        return written

    def save_profile_png(self):
        if self.r_proto is None:
            messagebox.showinfo("No data", "Load Prototype first."); return
        sel = self._get_sel()
        if not sel:
            messagebox.showinfo("No selection", "Select at least one time."); return
        dlg = FigsizeDialog(self.winfo_toplevel())
        if dlg.result is None:
            return
        w, h, dpi = dlg.result
        ext = self._save_ext()
        fp = filedialog.asksaveasfilename(
            defaultextension=ext,
            filetypes=[("TIFF (CMYK)", "*.tif")] if ext == ".tif" else [("PNG", "*.png")])
        if not fp:
            return
        try:
            with plt.rc_context(self._paper_rc()):
                fig = plt.Figure(figsize=(w, h), facecolor=theme.CARD_BG)
                ax = fig.add_subplot(111)
                ax.set_title(self._title_with_date(self.title_prof_var.get()), pad=10)
                ax.set_xlabel(self.prof_xlabel_var.get())
                ax.set_ylabel(self.prof_ylabel_var.get())
                r = self.r_proto
                both = self.profile_channels.get().startswith("Parallel")
                proto_pref = self.proto_legend_prefix.get().strip()
                mpl_pref = self.mpl_legend_prefix.get().strip()
                for (Z, lbl, nm, dataset, ch) in self._profile_series():
                    if Z is None:
                        continue
                    style = self._profile_curve_style(dataset, ch, both)
                    pref = proto_pref if dataset == "proto" else mpl_pref
                    base = lbl if both else (pref or lbl)
                    for idx in sel:
                        if idx >= Z.shape[1]:
                            continue
                        y = Z[:, idx]; m = np.isfinite(y)
                        if m.any():
                            ax.plot(r[m], y[m], label=f"{base} {self.t_labels_hhmm[idx]}", **style)
                ax.grid(True, alpha=0.25); ax.legend()
                ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:.0f}"))
                _tw = "bold" if self.font_bold.get() else "normal"
                for lab in (ax.get_xticklabels() + ax.get_yticklabels()):
                    lab.set_fontweight(_tw)
                fp = self._savefig(fig, fp, dpi)
            messagebox.showinfo("Saved", f"Saved ({w:g}×{h:g} in @ {dpi} DPI):\n{fp}")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def save_mpl_set(self, folder=None, size=None, announce=True):
        """Batch-save the standard MPL figure set as separate profile PNGs:
        co-pol raw, cross-pol raw, NRB profile (parallel), NRB profile
        (perpendicular) — for the currently-selected time(s)."""
        if self.r_proto is None or not self._mpl_mats:
            if announce:
                messagebox.showinfo("No data", "Load Prototype + MPL first.")
            return
        sel = self._get_sel()
        if not sel:
            if announce:
                messagebox.showinfo("No selection", "Select at least one time.")
            return
        # MPL figures only for the times the Mini MPL is mapped to (its nearest
        # profile within ±Max Δt): a prototype time with no MPL profile gets none.
        sel = [i for i in sel if self._mpl_time_for(i) is not None]
        if not sel:
            if announce:
                messagebox.showinfo("No Mini MPL profile",
                                    "No Mini MPL profile is mapped to the selected time(s) "
                                    f"(within ±{self.max_dt_min_var.get()} min).")
            return 0
        if folder is None:
            folder = filedialog.askdirectory(title="Folder to save MPL figures")
            if not folder:
                return
        if size is None:
            dlg = FigsizeDialog(self.winfo_toplevel())
            if dlg.result is None:
                return
            size = dlg.result
        w, h, dpi = size
        ext = self._save_ext()
        # (channel key, filename tag, title name)
        channels = [("raw parallel", "copol_raw", "Co-pol raw"),
                    ("raw perpendicular", "crosspol_raw", "Cross-pol raw"),
                    ("NRB parallel", "NRB_parallel", "NRB co-pol"),
                    ("NRB perpendicular", "NRB_perpendicular", "NRB cross-pol")]
        tlabel = (self.t_labels_hhmm[sel[0]].replace(":", "").replace(" ", "_").replace("-", "")
                  if sel and sel[0] < len(self.t_labels_hhmm) else "")
        # date + time for the per-figure titles
        date_str = (self.proto_date.strftime("%Y-%m-%d")
                    if getattr(self, "proto_date", None) is not None else "")
        _times = [self.t_labels_hhmm[i] for i in sel if i < len(self.t_labels_hhmm)]
        tt = _times[0] if len(_times) == 1 else (f"{_times[0]}-{_times[-1]}" if _times else "")
        # the MPL's own time of each mapped profile, shown beside the prototype time
        _mt = [f"{self._mpl_time_for(i):%H:%M}" for i in sel]
        tt += " · MPL " + (_mt[0] if len(_mt) == 1 else f"{_mt[0]}-{_mt[-1]}")
        saved = (self.profile_source.get(), self.profile_channels.get(), self.mpl_rti_source.get())
        r = self.r_proto
        n = 0
        try:
          with plt.rc_context(self._paper_rc()):   # paper style at axes creation
            self.profile_source.set("Mini MPL")
            self.profile_channels.set("Selected channel")
            for ch_key, tag, title_name in channels:
                if ch_key not in self._mpl_mats:
                    self._safe(self._log, f"[skip] MPL has no '{ch_key}' — re-run Step 1?")
                    continue
                self.mpl_rti_source.set(ch_key)
                fig = plt.Figure(figsize=(w, h), facecolor=theme.CARD_BG)
                ax = fig.add_subplot(111)
                for (Z, lbl, nm, dataset, ch) in self._profile_series():
                    if Z is None:
                        continue
                    for idx in sel:
                        if idx >= Z.shape[1]:
                            continue
                        y = Z[:, idx]; m = np.isfinite(y)
                        if m.any():
                            ax.plot(r[m], y[m], lw=1.6,
                                    label=f"{lbl} {self._mpl_time_for(idx):%H:%M}")
                ax.set_xlabel(self.prof_xlabel_var.get())
                # Raw channels are the MPL photon count rate (counts/us); the NRB
                # channels are the normalised 0-1 backscatter.
                ax.set_ylabel("MPL raw signal (counts/µs)" if "raw" in ch_key
                              else self.prof_ylabel_var.get())
                ax.set_title(f"Mini MPL {title_name} · {date_str} ({tt})".strip(), pad=10)
                ax.grid(True, alpha=0.25)
                if ax.has_data():
                    ax.legend()
                ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:.0f}"))
                self._prof_xlim(ax)
                if "raw" not in ch_key:   # NRB is normalised — hard 0-1
                    ax.set_ylim(0, 1)
                self._savefig(fig, Path(folder) / f"MPL_{tag}_{tlabel}{ext}", dpi)
                n += 1
        except Exception as e:
            messagebox.showerror("Error", str(e))
        finally:
            self.profile_source.set(saved[0]); self.profile_channels.set(saved[1])
            self.mpl_rti_source.set(saved[2])
            self.refresh_all()
        self._log(f"Saved {n} MPL figures -> {folder}")
        if announce:
            messagebox.showinfo("Saved", f"Saved {n} MPL figures to:\n{folder}")
        return n

    def save_proto_set(self, folder=None, size=None, announce=True):
        """Batch-save the prototype figure set as separate profile PNGs: for BOTH
        channels (parallel + perpendicular) x Analog raw / Photon raw / Glue
        Overlay / NRB, from the signal sheets Step 3 writes to the workbook."""
        if self.r_proto is None or not self._proto_sig:
            if announce:
                messagebox.showinfo("No data",
                    "Load a Prototype workbook from Step 3 (one that has the signal "
                    "sheets Analog_*/Photon_*/Glued_*). Re-run Step 3 if missing.")
            return
        sel = self._get_sel()
        if not sel:
            if announce:
                messagebox.showinfo("No selection", "Select at least one time.")
            return
        if folder is None:
            folder = filedialog.askdirectory(title="Folder to save prototype figures")
            if not folder:
                return
        if size is None:
            dlg = FigsizeDialog(self.winfo_toplevel())
            if dlg.result is None:
                return
            size = dlg.result
        w, h, dpi = size
        ext = self._save_ext()
        r = self.r_proto
        date_str = (self.proto_date.strftime("%Y-%m-%d")
                    if getattr(self, "proto_date", None) is not None else "")
        _times = [self.t_labels_hhmm[i] for i in sel if i < len(self.t_labels_hhmm)]
        tt = _times[0] if len(_times) == 1 else (f"{_times[0]}-{_times[-1]}" if _times else "")
        tlabel = (self.t_labels_hhmm[sel[0]].replace(":", "").replace(" ", "_").replace("-", "")
                  if sel and sel[0] < len(self.t_labels_hhmm) else "")
        n = [0]

        def _save(curves, ylabel, mode, chan, fname, norm=False):
          with plt.rc_context(self._paper_rc()):   # paper style at axes creation
            fig = plt.Figure(figsize=(w, h), facecolor=theme.CARD_BG)
            ax = fig.add_subplot(111)
            for Z, lab in curves:
                if Z is None:
                    continue
                for idx in sel:
                    if idx >= Z.shape[1]:
                        continue
                    y = Z[:, idx]; m = np.isfinite(y)
                    if m.any():
                        ax.plot(r[m], y[m], lw=1.5, label=f"{lab} {self.t_labels_hhmm[idx]}")
            ax.set_xlabel(self.prof_xlabel_var.get()); ax.set_ylabel(ylabel)
            ax.set_title(f"Prototype {mode} {chan} · {date_str} ({tt})".strip(), pad=10)
            ax.grid(True, alpha=0.25)
            if ax.has_data():
                ax.legend()
            ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:.0f}"))
            self._prof_xlim(ax)
            if norm:   # normalised NRB — hard 0-1
                ax.set_ylim(0, 1)
            self._savefig(fig, Path(folder) / fname, dpi)
            n[0] += 1

        try:
            sig = self._proto_sig
            for sfx, chan, nrb_key in [("_par", "parallel", "NRB parallel"),
                                       ("_perp", "perpendicular", "NRB perpendicular")]:
                _save([(sig.get("Analog" + sfx), "Analog")], "Analog raw (mV)",
                      "Analog raw", chan, f"prototype_{chan}_AnalogRaw_{tlabel}{ext}")
                _save([(sig.get("Photon" + sfx), "Photon")], "Photon raw (MHz)",
                      "Photon raw", chan, f"prototype_{chan}_PhotonRaw_{tlabel}{ext}")
                _save([(sig.get("PhotonDT" + sfx), "Photon DT"),
                       (sig.get("AnalogScaled" + sfx), "Scaled Analog"),
                       (sig.get("Glued" + sfx), "Glued")], "Signal (MHz)",
                      "Glue Overlay", chan, f"prototype_{chan}_GlueOverlay_{tlabel}{ext}")
                # Honour the Raw/Denoised radio so the saved NRB matches the screen
                den = self._denoised_active() and nrb_key == "NRB parallel"
                _save([(self._proto_mat_for(nrb_key), "NRB (Denoised)" if den else "NRB")],
                      self.prof_ylabel_var.get(),
                      "NRB (Denoised)" if den else "NRB", chan,
                      f"prototype_{chan}_NRB{'_Denoised' if den else ''}_{tlabel}{ext}",
                      norm=True)
        except Exception as e:
            messagebox.showerror("Error", str(e))
        self._log(f"Saved {n[0]} prototype figures -> {folder}")
        if announce:
            messagebox.showinfo("Saved", f"Saved {n[0]} prototype figures to:\n{folder}")
        return n[0]

    def save_nrb_compare_set(self, folder=None, size=None, announce=True):
        """For EACH selected time, save TWO NRB comparison figures (Prototype vs
        Mini MPL overlaid) — one for the parallel channel, one for perpendicular."""
        if self.r_proto is None or not self._proto_mats:
            if announce:
                messagebox.showinfo("No data", "Load Prototype + MPL first.")
            return
        sel = self._get_sel()
        if not sel:
            if announce:
                messagebox.showinfo("No selection", "Select at least one time.")
            return
        if folder is None:
            folder = filedialog.askdirectory(title="Folder to save NRB comparison figures")
            if not folder:
                return
        if size is None:
            dlg = FigsizeDialog(self.winfo_toplevel())
            if dlg.result is None:
                return
            size = dlg.result
        w, h, dpi = size
        ext = self._save_ext()
        r = self.r_proto
        date_str = (self.proto_date.strftime("%Y-%m-%d")
                    if getattr(self, "proto_date", None) is not None else "")
        n = 0
        try:
          with plt.rc_context(self._paper_rc()):
            for ch, chan in [("NRB parallel", "parallel"), ("NRB perpendicular", "perpendicular")]:
                # Honour the Raw/Denoised radio (denoise exists for parallel only)
                proto_Z = self._proto_mat_for(ch)
                den = self._denoised_active() and ch == "NRB parallel"
                den_tag = " (Denoised)" if den else ""
                mpl_Z = self._mpl_channel_on_proto(ch)
                for idx in sel:
                    if idx >= len(self.t_labels_hhmm):
                        continue
                    # a comparison needs the Mini MPL profile mapped to this time
                    mt = self._mpl_time_for(idx)
                    if mt is None:
                        continue
                    thm = self.t_labels_hhmm[idx]
                    fig = plt.Figure(figsize=(w, h), facecolor=theme.CARD_BG)
                    ax = fig.add_subplot(111)
                    if proto_Z is not None and idx < proto_Z.shape[1]:
                        y = proto_Z[:, idx]; m = np.isfinite(y)
                        if m.any():
                            ax.plot(r[m], y[m], label=f"Prototype{den_tag} {thm}",
                                    **self._line_style("proto"))
                    if mpl_Z is not None and idx < mpl_Z.shape[1]:
                        y = mpl_Z[:, idx]; m = np.isfinite(y)
                        if m.any():
                            ax.plot(r[m], y[m], label=f"Mini MPL {mt:%H:%M}", **self._line_style("mpl"))
                    ax.set_xlabel(self.prof_xlabel_var.get())
                    ax.set_ylabel(self.prof_ylabel_var.get())
                    ax.set_title(
                        f"Prototype{den_tag} vs Mini MPL · NRB {chan} · {date_str} "
                        f"({thm} · MPL {mt:%H:%M})".strip(),
                        pad=10)
                    ax.grid(True, alpha=0.25)
                    if ax.has_data():
                        ax.legend()
                    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:.0f}"))
                    self._prof_xlim(ax)
                    ax.set_ylim(0, 1)   # NRB is normalised — hard 0-1 (far-range
                    #                     R^2 background would otherwise exceed 1)
                    tl = thm.replace(":", "").replace(" ", "_").replace("-", "")
                    self._savefig(
                        fig,
                        Path(folder) / f"compare_NRB_{chan}{'_Denoised' if den else ''}_{tl}{ext}",
                        dpi)
                    n += 1
        except Exception as e:
            messagebox.showerror("Error", str(e))
        self._log(f"Saved {n} NRB comparison figures -> {folder}")
        if announce:
            messagebox.showinfo("Saved", f"Saved {n} NRB comparison figures to:\n{folder}")
        return n

    def save_all_organized(self):
        """One button → a full dated picture archive on disk:

            picture-<date>/
              result summary <date>/   whole-day figures, parallel + perpendicular (Save all 4)
              prototype set/           per-profile-time prototype signals
              MPL set/                 per-profile-time MPL figures (times the MPL is mapped to)
              NRB compare/             per-profile-time Prototype vs MPL (same times)

        Asks ONCE for a parent folder + size/DPI. The result-summary set is the
        whole-day overview (selection-independent → saved once). The three profile
        sets are saved ONE FIGURE PER PROFILE TIME — exactly as if you selected
        each time on its own and clicked the button — by looping the time list and
        selecting a single time at a time. Sub-sets whose data is not loaded
        (MPL / prototype signals) are simply skipped."""
        if self.Z_proto is None:
            messagebox.showinfo("No data", "Load Prototype first."); return
        date_tag = self._date_tag_for_filename() or "unknown-date"
        parent = filedialog.askdirectory(
            title=f"Parent folder — will create picture-{date_tag} inside it")
        if not parent:
            return
        dlg = FigsizeDialog(self.winfo_toplevel())
        if dlg.result is None:
            return
        root = Path(parent) / f"picture-{date_tag}"
        counts = self.save_archive(root, dlg.result)
        n_unmatched = counts.pop("times without MPL", 0)
        lines = [f"{name}: {c} figures"
                 + ("  (skipped — data not loaded)" if not c and name != "result summary" else "")
                 for name, c in counts.items()]
        if n_unmatched:
            lines.append(f"{n_unmatched} prototype time(s) have no Mini MPL profile within "
                         f"±{self.max_dt_min_var.get()} min — no MPL / compare figure for them")
        self._log(f"Saved full picture archive -> {root}")
        messagebox.showinfo("Saved all", f"Saved to:\n{root}\n\n" + "\n".join(lines))

    def save_archive(self, root, size) -> Dict[str, int]:
        """What Save ALL writes, without its dialogs: the result summary and the three
        per-time sets into *root*, at size = (w, h, dpi). Returns figures per set."""
        root = Path(root)
        date_tag = self._date_tag_for_filename() or "unknown-date"
        summary  = root / f"result summary {date_tag}"
        proto_dir = root / "prototype set"
        mpl_dir   = root / "MPL set"
        nrb_dir   = root / "NRB compare"
        for d in (summary, proto_dir, mpl_dir, nrb_dir):
            d.mkdir(parents=True, exist_ok=True)
        saved_sel = list(self.time_list.curselection())
        counts = {"result summary": 0, "MPL set": 0, "prototype set": 0, "NRB compare": 0}
        try:
            # 1) Whole-day overview — does not depend on the time selection → once.
            w = self.save_all_figures(folder=summary, size=size, announce=False)
            counts["result summary"] = len(w) if w else 0
            # 2) The 3 sets: one figure per profile time (select a single time,
            #    save, repeat) so each time gets its own image, not an overlay.
            for i in range(len(self.t_labels_hhmm)):
                self.time_list.selection_clear(0, "end")
                self.time_list.selection_set(i)
                m  = self.save_mpl_set(folder=mpl_dir, size=size, announce=False)
                p  = self.save_proto_set(folder=proto_dir, size=size, announce=False)
                nb = self.save_nrb_compare_set(folder=nrb_dir, size=size, announce=False)
                counts["MPL set"]       += (m or 0)
                counts["prototype set"] += (p or 0)
                counts["NRB compare"]   += (nb or 0)
        except Exception as e:
            messagebox.showerror("Error", str(e))
        finally:
            self.time_list.selection_clear(0, "end")
            for i in saved_sel:
                self.time_list.selection_set(i)
            self.refresh_all()
        # prototype times no Mini MPL profile is mapped to: no MPL / compare figure for them
        counts["times without MPL"] = sum(self._mpl_time_for(i) is None
                                          for i in range(len(self.t_labels_hhmm)))
        return counts


# ═════════════════════════════════════════════════════════════════════════════
# Step 5 Page  –  Fernald / Klett Aerosol Inversion
# ═════════════════════════════════════════════════════════════════════════════
FERNALD_PLOT_MODES = [
    "beta_aer profile",
    "alpha_aer profile",
    "AOD time series",
    "mass_aer profile",
    "AERONET vs Fernald AOD",
]


class Step5Page(ctk.CTkFrame):
    def __init__(self, master, app_state: AppState):
        super().__init__(master, fg_color="transparent")
        self.app_state = app_state

        # ── State ───────────────────────────────────────────────────────────
        self.nrb_path   = tk.StringVar()
        self.nrb_sheet  = tk.StringVar(value="NRB profile")
        self.out_path   = tk.StringVar()
        self.method     = tk.StringVar(value="Fernald 1984")
        self.r_ref_m    = tk.DoubleVar(value=5000.0)
        # measured on the Mini-MPL + AERONET (fernald_engine.SA_MEASURED_BY_MONTH); set from the NRB
        # file's month when an NRB workbook is chosen
        self.sa_sr      = tk.DoubleVar(value=_SA_DEFAULT)
        # δ-driven lidar ratio: use depol δ_v to pick a height-resolved S_a(R)
        # instead of the single constant above (sa_sr becomes the fallback). Off by default:
        # its bands read the uncalibrated δ_v and give 50-55 sr against 77-82 sr measured.
        self.use_delta_sa = tk.BooleanVar(value=False)
        self.delta_file   = tk.StringVar(value="")
        self.atm_mode   = tk.StringVar(value="US Standard Atm")
        self.t_k        = tk.DoubleVar(value=288.15)
        self.p_pa       = tk.DoubleVar(value=101325.0)
        # Mass concentration (Track 1, item 5)
        _preset_names = list(_SIGMA_PRESETS.keys()) or ["Mixed continental (default)"]
        self.mass_enable    = tk.BooleanVar(value=True)
        self.mass_preset    = tk.StringVar(value=_preset_names[0])
        _default_sig = float(_SIGMA_PRESETS.get(_preset_names[0], 3.5))
        self.sigma_ext      = tk.DoubleVar(value=_default_sig)
        # AERONET validation (Track 1, item 4)
        self.aeronet_enable = tk.BooleanVar(value=False)
        self.aeronet_path   = tk.StringVar(value="")
        self.aeronet_tol_min = tk.DoubleVar(value=15.0)

        self.progress   = tk.DoubleVar(value=0.0)
        self.plot_mode  = tk.StringVar(value="beta_aer profile")
        self.chart_title_var = tk.StringVar()

        # Results kept in memory for plotting
        self._res: Optional[Dict[str, pd.DataFrame]] = None
        self._ts_labels: List[str] = []

        if not _HAS_FERNALD:
            self._build_missing_view()
            return

        self._build_ui()
        self.app_state.register_cb(self._sync_from_state)
        self._sync_from_state()
        self._update_atm_ui()

    # ── Backend missing fallback ───────────────────────────────────────────
    def _build_missing_view(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)
        card = Card(self, title="Backend missing", icon="⚠️")
        card.grid(row=0, column=0, sticky="nsew")
        ctk.CTkLabel(
            card.body,
            text="fernald_engine.py was not found alongside this script.\n"
                 "Step 5 needs that module to run the aerosol inversion.",
            font=theme.F_BODY, text_color=theme.TEXT_SECONDARY, justify="left",
        ).pack(pady=20)

    # ── Layout ─────────────────────────────────────────────────────────────
    def _build_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        header = PageHeader(
            self,
            title="Step 5 · Fernald / Klett Inversion",
            subtitle="Retrieve aerosol backscatter, extinction and AOD from the NRB profile",
            badge=("v1.0", "navy"),
        )
        header.grid(row=0, column=0, sticky="ew", pady=(0, 16))

        self.paned = tk.PanedWindow(
            self, orient="horizontal", bg=theme.APP_BG,
            sashrelief="flat", sashwidth=8, sashpad=0, bd=0, showhandle=False,
        )
        self.paned.grid(row=1, column=0, sticky="nsew")

        left_pane = tk.Frame(self.paned, bg=theme.APP_BG, bd=0, highlightthickness=0)
        left_pane.grid_columnconfigure(0, weight=1)
        left_pane.grid_rowconfigure(0, weight=1)
        self.paned.add(left_pane, minsize=380, width=560, stretch="always")

        left = ctk.CTkScrollableFrame(left_pane, fg_color="transparent")
        left.grid(row=0, column=0, sticky="nsew")
        left.grid_columnconfigure(0, weight=1)
        self._build_io_card(left).grid(row=0, column=0, sticky="ew", pady=(0, 12), padx=(0, 10))
        self._build_params_card(left).grid(row=1, column=0, sticky="ew", pady=(0, 12), padx=(0, 10))
        self._build_mass_aeronet_card(left).grid(row=2, column=0, sticky="ew", pady=(0, 12), padx=(0, 10))
        self._build_run_card(left).grid(row=3, column=0, sticky="ew", pady=(0, 12), padx=(0, 10))
        self._build_console_card(left).grid(row=4, column=0, sticky="nsew", padx=(0, 10))

        right_pane = tk.Frame(self.paned, bg=theme.APP_BG, bd=0, highlightthickness=0)
        right_pane.grid_columnconfigure(0, weight=1)
        right_pane.grid_rowconfigure(0, weight=1)
        self.paned.add(right_pane, minsize=380, stretch="always")

        right = ctk.CTkFrame(right_pane, fg_color="transparent")
        right.grid(row=0, column=0, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(0, weight=1)
        self._build_plot_card(right).grid(row=0, column=0, sticky="nsew")

    # ── Card: I/O ──────────────────────────────────────────────────────────
    def _build_io_card(self, parent) -> "Card":
        card = Card(parent, title="Input / Output", icon="📁")
        body = card.body
        body.grid_columnconfigure(0, weight=1)

        # NRB workbook
        ctk.CTkLabel(body, text="NRB workbook (from Step 2)", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY, anchor="w").grid(row=0, column=0, sticky="w")
        row1 = ctk.CTkFrame(body, fg_color="transparent")
        row1.grid(row=1, column=0, sticky="ew", pady=(2, 8))
        row1.grid_columnconfigure(0, weight=1)
        ctk.CTkEntry(row1, textvariable=self.nrb_path, **theme.input_style()).grid(
            row=0, column=0, sticky="ew", padx=(0, 8))
        ctk.CTkButton(row1, text="Browse…", command=self._pick_nrb, width=100,
                      **theme.secondary_button_style()).grid(row=0, column=1)

        # Sheet
        sh_row = ctk.CTkFrame(body, fg_color="transparent")
        sh_row.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        sh_row.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(sh_row, text="NRB sheet:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=0, padx=(0, 8))
        self.sheet_box = ctk.CTkOptionMenu(
            sh_row, variable=self.nrb_sheet, values=["NRB profile"],
            fg_color=theme.CARD_BG, button_color=theme.CARD_BG, button_hover_color=theme.CREAM_SOFT,
            text_color=theme.TEXT_PRIMARY, dropdown_fg_color=theme.CARD_BG,
            dropdown_text_color=theme.TEXT_PRIMARY, dropdown_hover_color=theme.CREAM,
            corner_radius=theme.RADIUS_INPUT, height=32, font=theme.F_BODY, width=240,
        )
        self.sheet_box.grid(row=0, column=1, sticky="w")

        # Output
        ctk.CTkLabel(body, text="Output workbook", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY, anchor="w").grid(row=3, column=0, sticky="w")
        row3 = ctk.CTkFrame(body, fg_color="transparent")
        row3.grid(row=4, column=0, sticky="ew", pady=(2, 0))
        row3.grid_columnconfigure(0, weight=1)
        ctk.CTkEntry(row3, textvariable=self.out_path, **theme.input_style()).grid(
            row=0, column=0, sticky="ew", padx=(0, 8))
        ctk.CTkButton(row3, text="Save As…", command=self._pick_output, width=100,
                      **theme.secondary_button_style()).grid(row=0, column=1)

        ctk.CTkLabel(
            body,
            text="Reads the NRB profile (range-corrected signal) and writes a separate "
                 "Fernald-<date>.xlsx with sheets: Fernald_beta_aer, Fernald_alpha_aer, Fernald_AOD.",
            font=(theme.FONT_FAMILY, 10), text_color=theme.TEXT_MUTED, anchor="w",
            wraplength=480, justify="left",
        ).grid(row=5, column=0, sticky="w", pady=(8, 0))

        return card

    # ── Card: Parameters ───────────────────────────────────────────────────
    def _build_params_card(self, parent) -> "Card":
        card = Card(parent, title="Inversion Parameters", icon="⚙️")
        body = card.body
        body.grid_columnconfigure(0, weight=1)

        # Method & reference range
        self._subsection(body, "Method & reference range").grid(row=0, column=0, sticky="ew")
        meth_row = ctk.CTkFrame(body, fg_color="transparent")
        meth_row.grid(row=1, column=0, sticky="ew", pady=(2, 6))
        meth_row.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(meth_row, text="Method:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=0, padx=(0, 8))
        ctk.CTkOptionMenu(
            meth_row, variable=self.method, values=["Fernald 1984", "Klett 1981"],
            fg_color=theme.CARD_BG, button_color=theme.CARD_BG, button_hover_color=theme.CREAM_SOFT,
            text_color=theme.TEXT_PRIMARY, dropdown_fg_color=theme.CARD_BG,
            dropdown_text_color=theme.TEXT_PRIMARY, dropdown_hover_color=theme.CREAM,
            corner_radius=theme.RADIUS_INPUT, height=32, font=theme.F_BODY, width=180,
        ).grid(row=0, column=1, sticky="w")

        pr = ctk.CTkFrame(body, fg_color="transparent")
        pr.grid(row=2, column=0, sticky="ew", pady=(0, 4))
        for i in range(2):
            pr.grid_columnconfigure(i, weight=1)
        FieldRow(pr, "R_ref (m) — clean-air range", self.r_ref_m).grid(
            row=0, column=0, sticky="ew", padx=(0, 6))
        FieldRow(pr, "S_a (sr) — aerosol lidar ratio", self.sa_sr).grid(
            row=0, column=1, sticky="ew", padx=(6, 0))

        ctk.CTkLabel(
            body,
            text="R_ref: altitude where aerosol ≈ 0 (typically 4000–8000 m for nighttime TR40).  "
                 "S_a [sr] @ 532 nm measured at Chiang Mai (Mini-MPL + AERONET, well-mixed 13-17 h): "
                 "Jan 65, Feb 71, Mar 61, Nov 62; other months 66 (set from the NRB file's month). Profiles with a cloud "
                 "below R_ref or a long signal gap are left out (sheet Fernald_status).",
            font=theme.F_TINY, text_color=theme.TEXT_MUTED, anchor="w",
            wraplength=480, justify="left",
        ).grid(row=3, column=0, sticky="w", pady=(0, 8))

        # δ-driven height-resolved S_a (from Step 3 depol workbook)
        dsa = ctk.CTkFrame(body, fg_color="transparent")
        dsa.grid(row=4, column=0, sticky="ew", pady=(0, 6))
        dsa.grid_columnconfigure(1, weight=1)
        ctk.CTkCheckBox(
            dsa, text="Use δ for S_a (height-resolved; S_a above = fallback)",
            variable=self.use_delta_sa,
            font=theme.F_SMALL, text_color=theme.TEXT_PRIMARY,
            fg_color=theme.ORANGE, hover_color=theme.ORANGE_HOVER,
            border_color=theme.BORDER, checkmark_color="#fff",
            corner_radius=4, border_width=2,
        ).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 2))
        ctk.CTkLabel(dsa, text="Depol workbook:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=1, column=0, padx=(0, 8))
        ctk.CTkEntry(dsa, textvariable=self.delta_file, **theme.input_style()).grid(
            row=1, column=1, sticky="ew", padx=(0, 8))
        ctk.CTkButton(dsa, text="…", width=36,
                      command=self._pick_delta_file,
                      **theme.secondary_button_style(height=34, font=theme.F_SMALL)).grid(
            row=1, column=2)

        # Atmosphere
        self._subsection(body, "Atmospheric profile").grid(row=5, column=0, sticky="ew")
        atm_row = ctk.CTkFrame(body, fg_color="transparent")
        atm_row.grid(row=6, column=0, sticky="ew", pady=(2, 4))
        atm_row.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(atm_row, text="T / P source:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=0, padx=(0, 8))
        ctk.CTkOptionMenu(
            atm_row, variable=self.atm_mode,
            values=["US Standard Atm", "Manual (uniform)"],
            command=lambda _v: self._update_atm_ui(),
            fg_color=theme.CARD_BG, button_color=theme.CARD_BG, button_hover_color=theme.CREAM_SOFT,
            text_color=theme.TEXT_PRIMARY, dropdown_fg_color=theme.CARD_BG,
            dropdown_text_color=theme.TEXT_PRIMARY, dropdown_hover_color=theme.CREAM,
            corner_radius=theme.RADIUS_INPUT, height=32, font=theme.F_BODY, width=220,
        ).grid(row=0, column=1, sticky="w")

        man = ctk.CTkFrame(body, fg_color="transparent")
        man.grid(row=7, column=0, sticky="ew", pady=(0, 4))
        for i in range(2):
            man.grid_columnconfigure(i, weight=1)
        self._t_field = FieldRow(man, "T (K)", self.t_k)
        self._t_field.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self._p_field = FieldRow(man, "P (Pa)", self.p_pa)
        self._p_field.grid(row=0, column=1, sticky="ew", padx=(6, 0))

        ctk.CTkLabel(
            body,
            text="US Standard Atm (ISO 2533): T(h)=288.15−0.0065h K, P from the barometric "
                 "formula. Manual: one uniform T/P for the whole column.",
            font=theme.F_TINY, text_color=theme.TEXT_MUTED, anchor="w",
            wraplength=480, justify="left",
        ).grid(row=8, column=0, sticky="w", pady=(0, 0))

        return card

    @staticmethod
    def _subsection(parent, text: str) -> ctk.CTkLabel:
        return ctk.CTkLabel(
            parent, text=text.upper(), font=(theme.FONT_FAMILY, 10, "bold"),
            text_color=theme.TEXT_MUTED, anchor="w",
        )

    # ── Card: Mass concentration & AERONET validation ──────────────────────
    def _build_mass_aeronet_card(self, parent) -> "Card":
        card = Card(parent, title="Mass concentration & AERONET", icon="📡")
        body = card.body
        body.grid_columnconfigure(0, weight=1)

        check_kw = dict(
            font=theme.F_SMALL, text_color=theme.TEXT_PRIMARY,
            fg_color=theme.ORANGE, hover_color=theme.ORANGE_HOVER,
            border_color=theme.BORDER, checkmark_color="#fff",
            corner_radius=4, border_width=2,
            onvalue=True, offvalue=False,
        )

        # ── Mass concentration ─────────────────────────────────────────────
        self._subsection(body, "Mass concentration  (M = α_aer / σ_ext)").grid(
            row=0, column=0, sticky="ew", pady=(0, 4))
        mr0 = ctk.CTkFrame(body, fg_color="transparent")
        mr0.grid(row=1, column=0, sticky="ew", pady=(0, 4))
        cb = ctk.CTkCheckBox(mr0, text="Compute mass profile [µg/m³]",
                             variable=self.mass_enable,
                             command=self._update_mass_aeronet_ui, **check_kw)
        cb.pack(side="left")
        if bool(self.mass_enable.get()):
            cb.select()
        else:
            cb.deselect()

        mr1 = ctk.CTkFrame(body, fg_color="transparent")
        mr1.grid(row=2, column=0, sticky="ew", pady=(0, 4))
        mr1.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(mr1, text="Particle type:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=0, padx=(0, 8))
        preset_vals = list(_SIGMA_PRESETS.keys()) or ["Mixed continental (default)"]
        self._mass_preset_box = ctk.CTkOptionMenu(
            mr1, variable=self.mass_preset, values=preset_vals,
            command=lambda v: self._on_mass_preset(v),
            fg_color=theme.CARD_BG, button_color=theme.CARD_BG,
            button_hover_color=theme.CREAM_SOFT,
            text_color=theme.TEXT_PRIMARY, dropdown_fg_color=theme.CARD_BG,
            dropdown_text_color=theme.TEXT_PRIMARY,
            dropdown_hover_color=theme.CREAM,
            corner_radius=theme.RADIUS_INPUT, height=32,
            font=theme.F_BODY, width=320,
        )
        self._mass_preset_box.grid(row=0, column=1, sticky="w")

        mr2 = ctk.CTkFrame(body, fg_color="transparent")
        mr2.grid(row=3, column=0, sticky="ew", pady=(0, 4))
        mr2.grid_columnconfigure(1, weight=0)
        ctk.CTkLabel(mr2, text="σ_ext (m²/g):", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=0, padx=(0, 8))
        self._sigma_entry = ctk.CTkEntry(
            mr2, textvariable=self.sigma_ext, width=80, **theme.input_style())
        self._sigma_entry.grid(row=0, column=1, sticky="w")
        ctk.CTkLabel(
            mr2,
            text="(preset auto-fills; you can override)",
            font=theme.F_TINY, text_color=theme.TEXT_MUTED,
        ).grid(row=0, column=2, sticky="w", padx=(8, 0))

        # ── AERONET validation ─────────────────────────────────────────────
        self._subsection(body, "AERONET AOD validation").grid(
            row=4, column=0, sticky="ew", pady=(8, 4))

        if not _HAS_AERONET:
            ctk.CTkLabel(body, text="aeronet_loader.py not found — validation disabled.",
                         font=theme.F_TINY, text_color=theme.RED,
                         anchor="w").grid(row=5, column=0, sticky="w")
            return card

        ar0 = ctk.CTkFrame(body, fg_color="transparent")
        ar0.grid(row=5, column=0, sticky="ew", pady=(0, 4))
        self._aer_cb = ctk.CTkCheckBox(
            ar0, text="Compare Fernald AOD vs AERONET",
            variable=self.aeronet_enable,
            command=self._update_mass_aeronet_ui, **check_kw)
        self._aer_cb.pack(side="left")
        if bool(self.aeronet_enable.get()):
            self._aer_cb.select()
        else:
            self._aer_cb.deselect()

        ar1 = ctk.CTkFrame(body, fg_color="transparent")
        ar1.grid(row=6, column=0, sticky="ew", pady=(0, 4))
        ar1.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(ar1, text="AERONET file:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=0, padx=(0, 8))
        self._aer_entry = ctk.CTkEntry(
            ar1, textvariable=self.aeronet_path, **theme.input_style())
        self._aer_entry.grid(row=0, column=1, sticky="ew", padx=(0, 8))
        self._aer_btn = ctk.CTkButton(
            ar1, text="Browse…", command=self._pick_aeronet, width=90,
            **theme.secondary_button_style(height=34, font=theme.F_SMALL))
        self._aer_btn.grid(row=0, column=2)

        ar2 = ctk.CTkFrame(body, fg_color="transparent")
        ar2.grid(row=7, column=0, sticky="ew", pady=(0, 4))
        ctk.CTkLabel(ar2, text="Time-match tolerance (min):", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=0, padx=(0, 8))
        self._aer_tol_entry = ctk.CTkEntry(
            ar2, textvariable=self.aeronet_tol_min, width=70, **theme.input_style())
        self._aer_tol_entry.grid(row=0, column=1, sticky="w")

        ctk.CTkLabel(
            body,
            text="Accepts AERONET V3 Level 1.0/1.5/2.0 .lev* files. AOD_532nm used directly "
                 "if present, otherwise Ångström-interpolated from 500 + 440 nm.",
            font=theme.F_TINY, text_color=theme.TEXT_MUTED, anchor="w",
            wraplength=480, justify="left",
        ).grid(row=8, column=0, sticky="w", pady=(0, 0))

        self._update_mass_aeronet_ui()
        return card

    def _on_mass_preset(self, name: str):
        if name in _SIGMA_PRESETS:
            self.sigma_ext.set(float(_SIGMA_PRESETS[name]))

    def _pick_aeronet(self):
        p = filedialog.askopenfilename(
            title="AERONET AOD file",
            filetypes=[("AERONET", "*.lev10 *.lev15 *.lev20 *.txt *.csv"),
                       ("All files", "*.*")],
        )
        if p:
            self.aeronet_path.set(p)

    def _update_mass_aeronet_ui(self):
        if not hasattr(self, "_sigma_entry"):
            return
        mst = "normal" if bool(self.mass_enable.get()) else "disabled"
        for w in (self._mass_preset_box, self._sigma_entry):
            try: w.configure(state=mst)
            except Exception: pass
        if hasattr(self, "_aer_entry"):
            ast_ = "normal" if (bool(self.aeronet_enable.get()) and _HAS_AERONET) else "disabled"
            for w in (self._aer_entry, self._aer_btn, self._aer_tol_entry):
                try: w.configure(state=ast_)
                except Exception: pass

    # ── Card: Run ──────────────────────────────────────────────────────────
    def _build_run_card(self, parent) -> "Card":
        card = Card(parent)
        body = card.body
        body.grid_columnconfigure(1, weight=1)

        self.run_btn = ctk.CTkButton(
            body, text="▶  Run Fernald Inversion", command=self.run,
            **theme.primary_button_style(width=240),
        )
        self.run_btn.grid(row=0, column=0, sticky="w")

        self.pb = ctk.CTkProgressBar(
            body, variable=self.progress, progress_color=theme.ORANGE,
            fg_color=theme.LIGHT_GRAY, height=8, corner_radius=4,
        )
        self.pb.set(0)
        self.pb.grid(row=0, column=1, sticky="ew", padx=(16, 0))

        self.status = StatusBar(body)
        self.status.grid(row=1, column=0, columnspan=2, sticky="w", pady=(10, 0))
        return card

    def _build_console_card(self, parent) -> "ConsoleLog":
        self.console = ConsoleLog(parent, title="Console Log")
        return self.console

    # ── Card: Plot ─────────────────────────────────────────────────────────
    def _build_plot_card(self, parent) -> "Card":
        card = Card(parent, title="Aerosol Plot", icon="🔬")
        body = card.body
        body.grid_columnconfigure(0, weight=1)
        body.grid_rowconfigure(3, weight=1)

        ctrl = ctk.CTkFrame(body, fg_color="transparent")
        ctrl.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        ctk.CTkLabel(ctrl, text="Plot:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).pack(side="left")
        ctk.CTkOptionMenu(
            ctrl, variable=self.plot_mode, values=FERNALD_PLOT_MODES,
            command=lambda _v: self.refresh_plot(),
            fg_color=theme.CARD_BG, button_color=theme.CARD_BG, button_hover_color=theme.CREAM_SOFT,
            text_color=theme.TEXT_PRIMARY, dropdown_fg_color=theme.CARD_BG,
            dropdown_text_color=theme.TEXT_PRIMARY, dropdown_hover_color=theme.CREAM,
            corner_radius=theme.RADIUS_INPUT, height=32, font=theme.F_BODY, width=180,
        ).pack(side="left", padx=(6, 12))
        ctk.CTkButton(ctrl, text="Refresh", command=self.refresh_plot,
                      **theme.primary_button_style(width=90, height=32)).pack(side="left", padx=(0, 6))
        ctk.CTkButton(ctrl, text="PNG", command=self.save_png,
                      **theme.ghost_button_style(width=60, height=32)).pack(side="left")

        ctk.CTkLabel(body, text="Chart title", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=1, column=0, sticky="w")
        ctk.CTkEntry(body, textvariable=self.chart_title_var, **theme.input_style()).grid(
            row=1, column=0, sticky="e")

        # Times list (for profile modes)
        sel_row = ctk.CTkFrame(body, fg_color="transparent")
        sel_row.grid(row=2, column=0, sticky="ew", pady=(6, 6))
        sel_row.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(sel_row, text="Profiles (multi-select)", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY, anchor="w").grid(row=0, column=0, sticky="w")
        list_wrap = ctk.CTkFrame(sel_row, fg_color=theme.CREAM_SOFT,
                                 corner_radius=theme.RADIUS_INPUT, border_width=1,
                                 border_color=theme.BORDER, height=110)
        list_wrap.grid(row=1, column=0, sticky="ew", pady=(2, 0))
        list_wrap.grid_columnconfigure(0, weight=1)
        list_wrap.grid_rowconfigure(0, weight=1)
        list_wrap.grid_propagate(False)
        self.time_list = tk.Listbox(
            list_wrap, selectmode="extended", exportselection=False, height=5,
            bg=theme.CREAM_SOFT, fg=theme.TEXT_PRIMARY,
            selectbackground=theme.ORANGE_SOFT, selectforeground=theme.ORANGE,
            relief="flat", borderwidth=0, highlightthickness=0, font=(theme.FONT_FAMILY, 11),
        )
        self.time_list.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        btns = ctk.CTkFrame(list_wrap, fg_color="transparent")
        btns.grid(row=0, column=1, sticky="ns", padx=(0, 8), pady=8)
        ctk.CTkButton(btns, text="Select All",
                      command=lambda: self.time_list.selection_set(0, "end"),
                      **theme.ghost_button_style(width=90, height=28)).pack(pady=(0, 4))
        ctk.CTkButton(btns, text="Clear",
                      command=lambda: self.time_list.selection_clear(0, "end"),
                      **theme.ghost_button_style(width=90, height=28)).pack()

        canvas_wrap = ctk.CTkFrame(body, fg_color=theme.CARD_BG, corner_radius=theme.RADIUS_INPUT,
                                   border_width=1, border_color=theme.BORDER)
        canvas_wrap.grid(row=3, column=0, sticky="nsew", pady=(6, 0))
        canvas_wrap.grid_columnconfigure(0, weight=1)
        canvas_wrap.grid_rowconfigure(0, weight=1)
        self.fig = plt.Figure(figsize=(7, 5.0), dpi=100, facecolor=theme.CARD_BG)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_title("No data — run the inversion first")
        self.ax.grid(True, alpha=0.3)
        self.canvas = FigureCanvasTkAgg(self.fig, master=canvas_wrap)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew", padx=4, pady=4)
        return card

    # ── Helpers ────────────────────────────────────────────────────────────
    def _log(self, msg): self.console.log(msg)

    def _safe(self, fn, *a, **kw):
        self.after(0, lambda: fn(*a, **kw))

    def _safe_log(self, msg): self._safe(self._log, msg)

    def _update_atm_ui(self):
        if not hasattr(self, "_t_field"):
            return
        manual = self.atm_mode.get() == "Manual (uniform)"
        st = "normal" if manual else "disabled"
        for fld in (self._t_field, self._p_field):
            try:
                fld.entry.configure(state=st)
            except Exception:
                pass

    def _sync_from_state(self):
        """Auto-fill the NRB path from Step 2's output if still empty."""
        if not self.nrb_path.get().strip() and self.app_state.step2_output:
            self.nrb_path.set(self.app_state.step2_output)
            self._refresh_sheets()
            self._sa_from_name(self.app_state.step2_output)
            if not self.out_path.get().strip():
                self.out_path.set(self._suggest_out_path(self.app_state.step2_output))
        # Auto-chain: Depolarization (Step 3) workbook → δ source for S_a. The δ-driven S_a stays
        # off unless ticked (its bands disagree with the measured lidar ratio).
        dep = getattr(self.app_state, "depol_output", None)
        if dep and not self.delta_file.get().strip():
            self.delta_file.set(dep)

    def _sa_from_name(self, path: str):
        """Set S_a to the measured value for the month in an NRB-<YYYY-MM-DD> file name."""
        m = re.search(r"(\d{4})-(\d{2})-\d{2}", Path(path).name)
        if m:
            self.sa_sr.set(_sa_for_month(int(m.group(2))))

    @staticmethod
    def _suggest_out_path(nrb_path: str) -> str:
        p = Path(nrb_path)
        stem = p.stem
        if stem.upper().startswith("NRB"):
            new = "Fernald" + stem[3:]
        else:
            new = "Fernald-" + stem
        return str(p.with_name(new + ".xlsx"))

    def _pick_nrb(self):
        p = filedialog.askopenfilename(
            title="NRB workbook", filetypes=[("Excel", "*.xlsx *.xls")])
        if p:
            self.nrb_path.set(p)
            self._refresh_sheets()
            self._sa_from_name(p)
            if not self.out_path.get().strip():
                self.out_path.set(self._suggest_out_path(p))

    def _pick_delta_file(self):
        p = filedialog.askopenfilename(
            title="Depol workbook (Step 3 output) for δ-driven S_a",
            filetypes=[("Excel", "*.xlsx *.xls")])
        if p:
            self.delta_file.set(p)
            self.use_delta_sa.set(True)

    def _pick_output(self):
        p = filedialog.asksaveasfilename(
            defaultextension=".xlsx", filetypes=[("Excel", "*.xlsx")])
        if p:
            self.out_path.set(p)

    def _refresh_sheets(self):
        path = self.nrb_path.get().strip()
        if not path or not os.path.isfile(path):
            return
        try:
            names = pd.ExcelFile(path).sheet_names
        except Exception as e:
            self._log(f"[WARN] could not read sheets: {e}")
            return
        self.sheet_box.configure(values=names)
        if self.nrb_sheet.get() not in names:
            preferred = next((s for s in names if "nrb" in s.lower()), names[0])
            self.nrb_sheet.set(preferred)

    # ── Run ────────────────────────────────────────────────────────────────
    def run(self):
        if not _HAS_FERNALD:
            messagebox.showerror("Missing", "fernald_engine.py not found.")
            return
        nrb = self.nrb_path.get().strip()
        out = self.out_path.get().strip()
        sheet = self.nrb_sheet.get().strip()
        if not nrb or not os.path.isfile(nrb):
            messagebox.showerror("Error", "Choose a valid NRB workbook.")
            return
        if not out:
            messagebox.showerror("Error", "Choose an output path.")
            return
        try:
            r_ref = float(self.r_ref_m.get())
            sa = float(self.sa_sr.get())
        except Exception:
            messagebox.showerror("Error", "R_ref and S_a must be numbers.")
            return
        if sa <= 0:
            messagebox.showerror("Error", "S_a must be > 0 sr.")
            return

        self.run_btn.configure(state="disabled")
        self.progress.set(0.0); self.pb.set(0.0)
        self.status.set("Running…", "running")
        self._log("=== START Fernald inversion ===")

        method = "fernald" if "Fernald" in self.method.get() else "klett"
        manual = self.atm_mode.get() == "Manual (uniform)"
        T_sc = float(self.t_k.get()) if manual else None
        P_sc = float(self.p_pa.get()) if manual else None

        # Mass + AERONET options
        sig_ext = None
        if bool(self.mass_enable.get()):
            try:
                v = float(self.sigma_ext.get())
                if v > 0:
                    sig_ext = v
            except Exception:
                sig_ext = None

        aer_path = self.aeronet_path.get().strip()
        do_aer = (_HAS_AERONET and bool(self.aeronet_enable.get())
                  and aer_path and os.path.isfile(aer_path))
        try:
            aer_tol = float(self.aeronet_tol_min.get())
        except Exception:
            aer_tol = 15.0

        # δ-driven S_a: read the depol workbook's Depol_delta_v sheet if enabled.
        delta_path = self.delta_file.get().strip()
        do_delta = (bool(self.use_delta_sa.get())
                    and delta_path and os.path.isfile(delta_path))

        def worker():
            try:
                df_delta = None
                if do_delta:
                    try:
                        df_delta = pd.read_excel(delta_path, sheet_name="Depol_delta_v")
                        df_delta = df_delta.rename(columns={df_delta.columns[0]: "Range(m)"})
                        self._safe(self._log,
                                   f"δ-driven S_a ON — read δ_v from {Path(delta_path).name}")
                    except Exception as de:
                        df_delta = None
                        self._safe(self._log,
                                   f"[WARN] δ workbook unreadable ({de}) — using constant S_a")
                df = pd.read_excel(nrb, sheet_name=sheet)
                if df.shape[1] < 2:
                    raise ValueError(
                        f"Sheet '{sheet}' has fewer than 2 columns — "
                        "expected range + at least one profile.")
                df = df.rename(columns={df.columns[0]: "Range(m)"})
                n_prof = df.shape[1] - 1
                self._safe(self._log,
                           f"Loaded '{sheet}': {df.shape[0]} range bins · {n_prof} profiles")
                self._safe(self.progress.set, 20.0); self._safe(self.pb.set, 0.20)

                res = _fernald_run(
                    df, R_ref_m=r_ref, lidar_ratio_aer=sa,
                    method=method, T_K_scalar=T_sc, P_Pa_scalar=P_sc,
                    sigma_ext_m2_per_g=sig_ext,
                    df_delta=df_delta,
                )
                self._safe(self.progress.set, 55.0); self._safe(self.pb.set, 0.55)

                # ── AERONET comparison (optional) ──────────────────────────
                df_aer_cmp = None
                if do_aer:
                    try:
                        self._safe(self._log, f"Loading AERONET: {Path(aer_path).name}")
                        aer_df = _aeronet_load(aer_path)
                        df_aer_cmp = _aeronet_match(aer_df, res["AOD"], tol_min=aer_tol)
                        stats = _aeronet_stats(df_aer_cmp)
                        self._safe(self._log,
                                   f"AERONET match: N={stats['n']} · MAE={stats['MAE']:.3f} "
                                   f"· bias={stats['bias']:+.3f} · RMSE={stats['RMSE']:.3f}"
                                   + (f" · R²={stats['R2']:.2f}" if np.isfinite(stats['R2']) else ""))
                        res["AERONET_comparison"] = df_aer_cmp
                    except Exception as ae:
                        self._safe(self._log, f"[WARN] AERONET: {ae}")

                self._safe(self.progress.set, 80.0); self._safe(self.pb.set, 0.80)

                # ── Write Excel ────────────────────────────────────────────
                with pd.ExcelWriter(out, engine="openpyxl") as xw:
                    res["beta_aer"].to_excel(xw, index=False, sheet_name="Fernald_beta_aer")
                    res["alpha_aer"].to_excel(xw, index=False, sheet_name="Fernald_alpha_aer")
                    res["AOD"].to_excel(xw, index=False, sheet_name="Fernald_AOD")
                    if "lidar_ratio" in res:
                        res["lidar_ratio"].to_excel(xw, index=False, sheet_name="Fernald_lidar_ratio")
                    if "mass_aer" in res:
                        res["mass_aer"].to_excel(xw, index=False, sheet_name="Fernald_mass_aer")
                    if "status" in res:
                        res["status"].to_excel(xw, index=False, sheet_name="Fernald_status")
                    if df_aer_cmp is not None:
                        df_aer_cmp.to_excel(xw, index=False, sheet_name="AERONET_comparison")

                aod_df = res["AOD"]
                aod_vals = aod_df[[c for c in aod_df.columns
                                   if c not in _AOD_META]].to_numpy(float).flatten()
                aod_mean = float(np.nanmean(aod_vals)) if aod_vals.size else float("nan")

                self._res = res
                self._safe(self._populate_times)
                msg = (f"Fernald ({method}): R_ref={r_ref:.0f} m · S_a={sa:.0f} sr · "
                       f"mean AOD = {aod_mean:.3f}")
                if sig_ext:
                    mass_peak = float(np.nanmax(res["mass_aer"].iloc[:, 1:].to_numpy(float)))
                    msg += f" · σ_ext={sig_ext:.1f} m²/g · peak mass={mass_peak:.1f} µg/m³"
                self._safe(self._log, msg)
                st = res.get("status")
                if st is not None and len(st):
                    c = st["status"].value_counts()
                    self._safe(self._log, f"Profiles: {int(c.get('ok', 0))} used · {int(c.get('cloud', 0))} cloud "
                               f"below R_ref · {int(c.get('low_signal', 0)) + int(c.get('no_signal', 0))} low signal "
                               f"(left out, sheet Fernald_status) · {int((st['gap_filled_bins'] > 0).sum())} with short gaps filled")
                self._safe(self._log, f"[OK] Saved: {Path(out).resolve()}")
                self._safe(self.progress.set, 100.0); self._safe(self.pb.set, 1.0)
                self._safe(self.status.set, "Done", "ok")
                self._safe(self.refresh_plot)
                self._safe(messagebox.showinfo, "Step 5 Complete", f"Saved:\n{out}")
            except Exception as e:
                self._safe(self._log, f"[FAILED] {e}")
                self._safe(self.status.set, "Failed", "error")
                self._safe(messagebox.showerror, "Failed", str(e))
            finally:
                self._safe(self.run_btn.configure, state="normal")
                self._safe(self._log, "=== END ===")

        threading.Thread(target=worker, daemon=True).start()

    # ── Plotting ───────────────────────────────────────────────────────────
    @staticmethod
    def _col_label(c) -> str:
        ts = pd.to_datetime(c, errors="coerce")
        if pd.notna(ts):
            return ts.strftime("%H:%M")
        return str(c)

    def _populate_times(self):
        self.time_list.delete(0, "end")
        self._ts_labels = []
        if self._res is None:
            return
        cols = [c for c in self._res["beta_aer"].columns if c != "Range(m)"]
        for c in cols:
            lbl = self._col_label(c)
            self._ts_labels.append(lbl)
            self.time_list.insert("end", lbl)
        if self._ts_labels:
            self.time_list.selection_set(0)

    def _selected_indices(self) -> List[int]:
        sel = list(self.time_list.curselection())
        if sel:
            return sel
        return [0] if self._ts_labels else []

    def refresh_plot(self):
        self.ax.clear()
        if self._res is None:
            self.ax.set_title("No data — run the inversion first")
            self.ax.grid(True, alpha=0.3)
            self.canvas.draw_idle()
            return

        mode = self.plot_mode.get()
        try:
            if mode == "AOD time series":
                self._plot_aod()
            elif mode == "mass_aer profile":
                self._plot_mass()
            elif mode == "AERONET vs Fernald AOD":
                self._plot_aeronet()
            elif mode.startswith("alpha"):
                self._plot_profiles("alpha_aer")
            else:
                self._plot_profiles("beta_aer")
        except Exception as e:
            self.ax.set_title(f"Plot error: {e}")

        self.ax.grid(True, alpha=0.3)
        self.fig.tight_layout()
        self.canvas.draw_idle()

    def _plot_profiles(self, key: str):
        df = self._res[key]
        R = df["Range(m)"].to_numpy(float)
        cols = [c for c in df.columns if c != "Range(m)"]
        unit = "m⁻¹ sr⁻¹" if key == "beta_aer" else "m⁻¹"
        label = "β_aer" if key == "beta_aer" else "α_aer"
        for i in self._selected_indices():
            if i >= len(cols):
                continue
            y = df[cols[i]].to_numpy(float)
            m = np.isfinite(R) & np.isfinite(y)
            if m.any():
                self.ax.plot(R[m], y[m], linewidth=1.4, label=self._ts_labels[i])
        self.ax.set_xlabel("Range (m)")
        self.ax.set_ylabel(f"{label} ({unit})")
        self.ax.set_title(self.chart_title_var.get() or f"{label} profile · Fernald inversion")
        if self.ax.get_legend_handles_labels()[0]:
            self.ax.legend(fontsize=8, loc="best")

    def _plot_aod(self):
        aod_df = self._res["AOD"]
        cols = [c for c in aod_df.columns if c not in _AOD_META]
        labels = [self._col_label(c) for c in cols]
        vals = aod_df[cols].to_numpy(float).flatten()
        x = np.arange(len(vals))
        self.ax.plot(x, vals, color=theme.ORANGE, marker="o", markersize=4, linewidth=1.4)
        self.ax.set_xticks(x)
        step = max(1, len(labels) // 12)
        self.ax.set_xticklabels(
            [labels[i] if i % step == 0 else "" for i in range(len(labels))],
            rotation=45, ha="right", fontsize=8)
        self.ax.set_xlabel("Time")
        self.ax.set_ylabel("AOD (532 nm)")
        self.ax.set_title(self.chart_title_var.get() or "Aerosol Optical Depth · time series")

    def _plot_mass(self):
        if "mass_aer" not in self._res:
            self.ax.set_title("Mass profile not computed — tick 'Compute mass' and rerun")
            return
        df = self._res["mass_aer"]
        R = df["Range(m)"].to_numpy(float)
        cols = [c for c in df.columns if c != "Range(m)"]
        for i in self._selected_indices():
            if i >= len(cols):
                continue
            y = df[cols[i]].to_numpy(float)
            m = np.isfinite(R) & np.isfinite(y)
            if m.any():
                self.ax.plot(R[m], y[m], linewidth=1.4, label=self._ts_labels[i])
        try:
            sig = float(self.sigma_ext.get())
            title_extra = f" · σ_ext = {sig:.1f} m²/g"
        except Exception:
            title_extra = ""
        self.ax.set_xlabel("Range (m)")
        self.ax.set_ylabel("Mass concentration (µg / m³)")
        self.ax.set_title(self.chart_title_var.get()
                          or f"Aerosol mass profile{title_extra}")
        if self.ax.get_legend_handles_labels()[0]:
            self.ax.legend(fontsize=8, loc="best")

    def _plot_aeronet(self):
        if "AERONET_comparison" not in self._res:
            self.ax.set_title("AERONET comparison not loaded — tick the box, pick the file, rerun")
            return
        df = self._res["AERONET_comparison"]
        t = pd.to_datetime(df["Time"], errors="coerce")
        f_aod = pd.to_numeric(df["AOD_Fernald_532"], errors="coerce")
        a_aod = pd.to_numeric(df["AOD_AERONET_532"], errors="coerce")
        self.ax.plot(t, f_aod, color=theme.ORANGE, lw=1.7, marker="o", markersize=4,
                     label="Fernald AOD (532 nm)", zorder=2)
        self.ax.plot(t, a_aod, color=theme.NAVY, lw=1.6, ls="--", marker="s", markersize=4,
                     label="AERONET AOD (532 nm)", zorder=3)
        self.ax.set_xlabel("Time")
        self.ax.set_ylabel("AOD (532 nm)")
        try:
            stats = _aeronet_stats(df) if _HAS_AERONET else {"n": 0}
            sub = (f"N={stats['n']}  MAE={stats['MAE']:.3f}  "
                   f"bias={stats['bias']:+.3f}  RMSE={stats['RMSE']:.3f}")
            if np.isfinite(stats.get("R2", np.nan)):
                sub += f"  R²={stats['R2']:.2f}"
        except Exception:
            sub = ""
        self.ax.set_title(self.chart_title_var.get()
                          or f"Fernald vs AERONET AOD  ·  {sub}")
        self.ax.legend(fontsize=9, loc="best")
        self.fig.autofmt_xdate()

    def save_png(self):
        out = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")])
        if out:
            self.fig.savefig(out, dpi=150, bbox_inches="tight")
            self._log(f"Saved PNG: {out}")


# ═════════════════════════════════════════════════════════════════════════════
# Step 6 Page  –  Depolarization (cross-pol, Track 2)
# ═════════════════════════════════════════════════════════════════════════════
DEPOL_PLOT_MODES = [
    "delta_v", "NRB parallel", "NRB perpendicular", "NRB parallel + perpendicular", "SNR parallel + perpendicular",
]
# Signal-inspection sources for Step 3 (mirror Step 2). "Depolarization" = the
# depol products above; "Processed"/"Raw .dat" show the per-channel signals
# (analog / glue / NRB) for the chosen channel, reusing Step 2's mode lists.
DEPOL_SOURCES = ["Depolarization", "Processed", "Raw .dat"]


class Step6Page(ctk.CTkFrame):
    def __init__(self, master, app_state: AppState):
        super().__init__(master, fg_color="transparent")
        self.app_state = app_state

        # ── State ───────────────────────────────────────────────────────────
        self.co_folder    = tk.StringVar()
        self.cross_folder = tk.StringVar()
        # Channel mode: "Pair (co + cross)" needs both; the single-channel modes
        # process one polarisation alone (separate-day experiment → no δ).
        self.channel_mode = tk.StringVar(value="Pair (co + cross)")
        self.out_path     = tk.StringVar()
        self.pattern      = tk.StringVar(value="*.dat")
        # Measurement date (YYYY-MM-DD). .dat filenames like "21.21co.dat" carry
        # no date → times default to 1900-01-01; set this so the workbook lines up
        # with Step 2 / ALT / Display (leave blank to keep the filename date).
        self.date_str     = tk.StringVar(value="")
        self.pretrigger_bins = tk.IntVar(value=1024)
        # Glue mode — kept in sync with Step 2 (default "auto"). photon_only=True
        # skips the analog+photon glue, matching Step 2's "Skip glue" checkbox.
        self.photon_only  = tk.BooleanVar(value=False)
        # Per-profile glue choice from the pretrigger BG (day → photon only,
        # night → glue). Overrides Skip glue when ticked. Default ON (safe in every
        # case; the prototype folders mix day+night).
        self.glue_auto_daynight = tk.BooleanVar(value=True)
        # ── Full raw-processing parameters (mirror Step 2) so Step 3 can be run
        #    STANDALONE for a single-channel experiment without touching Step 2.
        #    All of these are forwarded to build_single_profile via nrb_kwargs.
        self.bin_spacing_m        = tk.DoubleVar(value=3.75)
        self.dead_time_ns         = tk.DoubleVar(value=4.9)   # measured, see nrb_engine.DEFAULT_DEAD_TIME_NS
        # Per-channel dead time (blank = use the shared value above).
        self.dead_time_par        = tk.StringVar(value="4.9")   # nrb_engine.DEAD_TIME_NS_PAR
        self.dead_time_perp       = tk.StringVar(value="4.9")   # nrb_engine.DEAD_TIME_NS_PERP
        self.bg_mode              = tk.StringVar(value="pretrigger")
        self.first_signal_bin     = tk.IntVar(value=1025)
        self.first_signal_range_m = tk.DoubleVar(value=3.75)
        self.pretrigger_trim_bins = tk.IntVar(value=24)
        self.bg_start_m           = tk.DoubleVar(value=0.0)
        self.bg_end_m             = tk.DoubleVar(value=3750.0)
        # Night toggle window 10-40 MHz: where analog and photon are both linear
        # (flat glue gain, measured 2026-09-15; see nrb_engine.NIGHT_MIN/MAX_TOGGLE_MHZ).
        self.min_toggle_rate      = tk.DoubleVar(value=10.0)
        self.max_toggle_rate      = tk.DoubleVar(value=40.0)
        self.auto_toggle_selector = tk.BooleanVar(value=True)
        self.day_min_toggle_rate  = tk.DoubleVar(value=75.0)
        self.day_max_toggle_rate  = tk.DoubleVar(value=130.0)
        self.toggle_bg_switch_threshold_mhz = tk.DoubleVar(value=10.0)
        self.blend_r1_m           = tk.DoubleVar(value=1200.0)
        self.blend_r2_m           = tk.DoubleVar(value=1800.0)
        self.auto_blend           = tk.BooleanVar(value=True)
        self.sig_start_m          = tk.DoubleVar(value=0.0)
        self.sig_end_m            = tk.DoubleVar(value=15000.0)
        self.preset_name          = tk.StringVar(value="Custom")
        # delta_mol follows the RECEIVER FILTER WIDTH: the first rotational-Raman
        # lines sit only 0.338 nm (N2) / 0.407 nm (O2) from 532 nm and are 75 %
        # depolarized, so a wider filter raises delta_mol from 0.0036 (Cabannes
        # only) to 0.0144 (all Raman). Our receiver had a 1 nm filter (0.0042) and since 2026-12-01 18:30
        # a 0.2 nm one (0.0036): "Auto by date" picks per run from the file times
        # (depol_engine.receiver_filter_at).
        self.delta_mol_mode = tk.StringVar(value="Auto by date (0.0042 / 0.0036)")
        self.delta_mol    = tk.DoubleVar(value=0.0042)
        # Cross-calibration of delta on the co-located Mini-MPL (aerosol_typing.K_DEFAULT) -> the
        # Depol_delta_v_cal / R_att / Depol_delta_p / Aerosol_class sheets; empty or 0 = off
        try:
            import aerosol_typing as _at_mod
            _k_default = _at_mod.K_DEFAULT
        except Exception:
            _k_default = 0.0
        self.delta_cal_K  = tk.StringVar(value=f"{_k_default:g}")
        self.cal_rmin_m   = tk.DoubleVar(value=4500.0)
        self.cal_rmax_m   = tk.DoubleVar(value=5500.0)
        self.snr_min      = tk.DoubleVar(value=3.0)   # mask δ where cross SNR below this
        # Files with fewer shots are aborted acquisitions and are not processed.
        self.min_shots    = tk.DoubleVar(value=1500.0)
        # Glue gain for a night with < 2 clean fits (cloudy); blank disables.
        self.fallback_gain_par  = tk.StringVar(value="87")
        self.fallback_gain_perp = tk.StringVar(value="96")
        # Analog clip flag / overload recovery: use photon there (default ON);
        # blank bins with no valid estimate (default OFF: Step 3 clouds need the peak).
        self.sat_handling = tk.BooleanVar(value=True)
        self.sat_mask_invalid = tk.BooleanVar(value=False)
        # PMT anode current (Licel PMT manual §5.1): pretrigger analog − dark offset
        # must stay below 5 mV (100 µA); over it the analog is dropped (photon only).
        self.pmt_check = tk.BooleanVar(value=True)
        # Daytime: scale the analog with the night's gain instead of a daytime fit
        # (Licel 9.7.5). Only where the PMT current says the analog is still good.
        self.day_night_gain = tk.BooleanVar(value=True)
        self.pmt_max_dc_mv = tk.StringVar(value="5.0")
        self.dark_offset_par = tk.StringVar(value="")    # blank = night pretrigger median
        self.dark_offset_perp = tk.StringVar(value="")
        self.snr_gate     = tk.BooleanVar(value=True)   # gate NRB co/cross by SNR (default ON)
        # Repair the photon StErr when the recorder's squared data is corrupt
        # (32-bit overflow at high shots x high count rates — the 30 m / 300 s
        # case). Default ON: it is a no-op on files whose hardware StErr is
        # valid, and the only way to get a usable SNR on the affected ones.
        # Untick to see exactly what the Advanced Viewer shows, corruption included.
        self.poisson_stderr = tk.BooleanVar(value=True)
        # Robust glue gain: median per-bin analog->photon gain over clean bins
        # instead of a least-squares line that cloud and noise-level bins drag
        # down. Default ON; untick for the legacy fit.
        self.robust_glue = tk.BooleanVar(value=True)
        # Attach the Raw QC per-file verdicts to the QC sheet (reuses the Raw QC step's
        # result for the same folder, otherwise measures the raw files here).
        self.attach_rawqc = tk.BooleanVar(value=True)
        # Corrections (so per-channel NRB is fully comparable to MPL / Step 2)
        self.energy_mj    = tk.DoubleVar(value=25.0)
        # Overlap ON by default (analytical NARIT geometry), matching the NRB page.
        # O_min=0.99 → only the near field with essentially complete overlap
        # (R≳150 m) is kept; below that O(R)<0.99 → NaN.
        self.overlap_mode = tk.StringVar(value="Analytical (NARIT)")
        self.overlap_o_min = tk.DoubleVar(value=0.99)
        # Where the profile starts. Below full overlap the telescope sees only
        # part of the beam, so those bins are not a measurement of the sky.
        # 150 m is where the geometric O(R) reaches 0.99 for this telescope/laser
        # (overlap.py hardware + Kumar & Rocadenbosch 2013), confirmed against the
        # Mini-MPL. See overlap_function.py.
        self.min_range_m = tk.DoubleVar(value=NRB_MIN_RANGE_M)
        self.overlap_file = tk.StringVar(value="")
        self.afterpulse_co_file = tk.StringVar(value="")
        self.afterpulse_cross_file = tk.StringVar(value="")
        # Afterpulse .dat recorded WITHOUT a pretrigger block → read with
        # pretrigger_bins=0 and take the BG from the far range instead.
        self.ap_no_pretrigger = tk.BooleanVar(value=False)
        self.progress     = tk.DoubleVar(value=0.0)
        self.plot_mode    = tk.StringVar(value="delta_v")
        self.data_source  = tk.StringVar(value="Depolarization")
        self.signal_channel = tk.StringVar(value="Parallel")
        self.chart_title_var = tk.StringVar()
        self.x_title_var  = tk.StringVar()
        self.y_title_var  = tk.StringVar()
        self.xmin_var = tk.StringVar(); self.xmax_var = tk.StringVar()
        self.ymin_var = tk.StringVar(); self.ymax_var = tk.StringVar()

        # Results held in memory
        self._dv_df: Optional[pd.DataFrame] = None
        self._qc_df: Optional[pd.DataFrame] = None
        self._nrb_co_df: Optional[pd.DataFrame] = None
        self._nrb_cross_df: Optional[pd.DataFrame] = None
        self._snr_co_df: Optional[pd.DataFrame] = None
        self._snr_cross_df: Optional[pd.DataFrame] = None
        self._profiles_diag: List[dict] = []   # per-profile signal diagnostics
        self._ts_labels: List[str] = []

        if not _HAS_DEPOL:
            self._build_missing_view()
            return

        self._build_ui()
        self._update_delta_mol_ui()
        self.app_state.register_cb(self._on_rawqc_state)

    def _on_rawqc_state(self):
        """Raw QC just ran on a folder: offer it as the input if nothing is chosen yet."""
        folder = getattr(self.app_state, "rawqc_folder", None)
        if folder and not self.co_folder.get().strip():
            self.co_folder.set(folder)
            self.channel_mode.set("2-PMT file (par+perp)")
            self._on_channel_mode_change()
            if not self.out_path.get().strip():
                self.out_path.set(str(_dayf.default_output(folder, "NRB", "Depol-output.xlsx")
                                      if _HAS_DAYF else Path(folder) / "Depol-output.xlsx"))

    # ── Backend missing fallback ───────────────────────────────────────────
    def _build_missing_view(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)
        card = Card(self, title="Backend missing", icon="⚠️")
        card.grid(row=0, column=0, sticky="nsew")
        ctk.CTkLabel(
            card.body,
            text="depol_engine.py was not found alongside this script.\n"
                 "Step 6 needs that module for the depolarization (parallel / perpendicular) analysis.",
            font=theme.F_BODY, text_color=theme.TEXT_SECONDARY, justify="left",
        ).pack(pady=20)

    # ── Layout ─────────────────────────────────────────────────────────────
    def _build_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        header = PageHeader(
            self,
            title="Step 3 · Depolarization (parallel / perpendicular)",
            subtitle="Volume depolarization ratio δ + aerosol typing from paired parallel/perpendicular .dat files",
            badge=("v1.0", "navy"),
        )
        header.grid(row=0, column=0, sticky="ew", pady=(0, 16))

        self.paned = tk.PanedWindow(
            self, orient="horizontal", bg=theme.APP_BG,
            sashrelief="flat", sashwidth=8, sashpad=0, bd=0, showhandle=False,
        )
        self.paned.grid(row=1, column=0, sticky="nsew")

        left_pane = tk.Frame(self.paned, bg=theme.APP_BG, bd=0, highlightthickness=0)
        left_pane.grid_columnconfigure(0, weight=1)
        left_pane.grid_rowconfigure(0, weight=1)
        self.paned.add(left_pane, minsize=380, width=560, stretch="always")

        left = ctk.CTkScrollableFrame(left_pane, fg_color="transparent")
        left.grid(row=0, column=0, sticky="nsew")
        left.grid_columnconfigure(0, weight=1)
        self._build_io_card(left).grid(row=0, column=0, sticky="ew", pady=(0, 12), padx=(0, 10))
        self._build_params_card(left).grid(row=1, column=0, sticky="ew", pady=(0, 12), padx=(0, 10))
        self._build_run_card(left).grid(row=2, column=0, sticky="ew", pady=(0, 12), padx=(0, 10))
        self._build_console_card(left).grid(row=3, column=0, sticky="nsew", padx=(0, 10))

        right_pane = tk.Frame(self.paned, bg=theme.APP_BG, bd=0, highlightthickness=0)
        right_pane.grid_columnconfigure(0, weight=1)
        right_pane.grid_rowconfigure(0, weight=1)
        self.paned.add(right_pane, minsize=380, stretch="always")

        right = ctk.CTkFrame(right_pane, fg_color="transparent")
        right.grid(row=0, column=0, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(0, weight=1)
        self._build_plot_card(right).grid(row=0, column=0, sticky="nsew")

    # ── Card: I/O ──────────────────────────────────────────────────────────
    def _build_io_card(self, parent) -> "Card":
        card = Card(parent, title="Input / Output", icon="📁")
        body = card.body
        body.grid_columnconfigure(0, weight=1)

        def _input_row(r, label, var, sync_out=False):
            lbl = ctk.CTkLabel(body, text=label, font=theme.F_SMALL,
                               text_color=theme.TEXT_SECONDARY, anchor="w")
            lbl.grid(row=r, column=0, sticky="w")
            row = ctk.CTkFrame(body, fg_color="transparent")
            row.grid(row=r+1, column=0, sticky="ew", pady=(2, 8))
            row.grid_columnconfigure(0, weight=1)
            ent = ctk.CTkEntry(row, textvariable=var, **theme.input_style())
            ent.grid(row=0, column=0, sticky="ew", padx=(0, 8))
            bf = ctk.CTkButton(row, text="File…", width=64,
                               command=lambda: self._pick_file(var, sync_out=sync_out),
                               **theme.secondary_button_style(font=theme.F_SMALL))
            bf.grid(row=0, column=1, padx=(0, 4))
            bd = ctk.CTkButton(row, text="Folder…", width=72,
                               command=lambda: self._pick_folder(var, sync_out=sync_out),
                               **theme.secondary_button_style(font=theme.F_SMALL))
            bd.grid(row=0, column=2)
            return lbl, [ent, bf, bd]

        self._par_label_default = "Parallel  —  file or folder (co_pol_*.dat)"
        self._perp_label_default = "Perpendicular  —  file or folder (cross_pol_*.dat)"
        self._par_label, _ = _input_row(0, self._par_label_default, self.co_folder, sync_out=True)
        self._perp_label, self._perp_widgets = _input_row(2, self._perp_label_default, self.cross_folder)

        ctk.CTkLabel(body, text="Output workbook", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY, anchor="w").grid(row=4, column=0, sticky="w")
        row3 = ctk.CTkFrame(body, fg_color="transparent")
        row3.grid(row=5, column=0, sticky="ew", pady=(2, 0))
        row3.grid_columnconfigure(0, weight=1)
        ctk.CTkEntry(row3, textvariable=self.out_path, **theme.input_style()).grid(
            row=0, column=0, sticky="ew", padx=(0, 8))
        ctk.CTkButton(row3, text="Save As…", command=self._pick_output, width=100,
                      **theme.secondary_button_style()).grid(row=0, column=1)

        # Measurement date — stamps dateless (HH.MM) filenames so the workbook
        # lines up with Step 2 / ALT / Display (blank = keep the filename date).
        ctk.CTkLabel(body, text="Measurement date (YYYY-MM-DD) — blank = from filename",
                     font=theme.F_SMALL, text_color=theme.TEXT_SECONDARY, anchor="w").grid(
            row=6, column=0, sticky="w", pady=(8, 0))
        drow = ctk.CTkFrame(body, fg_color="transparent")
        drow.grid(row=7, column=0, sticky="ew", pady=(2, 0))
        ctk.CTkEntry(drow, textvariable=self.date_str, width=160,
                     **theme.input_style()).grid(row=0, column=0, sticky="w")

        ctk.CTkLabel(
            body,
            text="Parallel and perpendicular may live in the same folder (matched by prefix) or two folders. "
                 "Files pair by their shared suffix, e.g. co_pol_23-06-2026-21.37.dat ↔ "
                 "cross_pol_23-06-2026-21.37.dat.",
            font=(theme.FONT_FAMILY, 10), text_color=theme.TEXT_MUTED, anchor="w",
            wraplength=480, justify="left",
        ).grid(row=8, column=0, sticky="w", pady=(8, 0))

        # Channel mode — pair (needs both) vs a single-channel run (one folder).
        mrow = ctk.CTkFrame(body, fg_color="transparent")
        mrow.grid(row=9, column=0, sticky="ew", pady=(8, 0))
        ctk.CTkLabel(mrow, text="Channel mode:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=0, padx=(0, 8))
        ctk.CTkOptionMenu(
            mrow, variable=self.channel_mode,
            values=["Pair (co + cross)", "2-PMT file (par+perp)",
                    "Parallel only", "Perpendicular only"],
            command=self._on_channel_mode_change,
            fg_color=theme.CARD_BG, button_color=theme.CARD_BG, button_hover_color=theme.CREAM_SOFT,
            text_color=theme.TEXT_PRIMARY, dropdown_fg_color=theme.CARD_BG,
            dropdown_text_color=theme.TEXT_PRIMARY, dropdown_hover_color=theme.CREAM,
            corner_radius=theme.RADIUS_INPUT, height=30, font=theme.F_SMALL, width=200,
        ).grid(row=0, column=1, sticky="w")
        ctk.CTkLabel(
            body,
            text="2-PMT file = one folder where each .dat holds BOTH channels "
                 "(parallel cols A-D, perpendicular E-H) → uses the Parallel input only. "
                 "Single-channel = process parallel OR perpendicular alone (one folder, "
                 "no δ) — for separate-day experiments (uses the matching input).",
            font=(theme.FONT_FAMILY, 10), text_color=theme.TEXT_MUTED, anchor="w",
            wraplength=480, justify="left",
        ).grid(row=10, column=0, sticky="w", pady=(4, 0))
        self._on_channel_mode_change()   # set initial enable/label state
        ctk.CTkCheckBox(
            body, text="Attach Raw QC verdicts to the QC sheet", variable=self.attach_rawqc,
            font=theme.F_SMALL,
        ).grid(row=11, column=0, sticky="w", pady=(10, 0))
        ctk.CTkLabel(
            body,
            text="Adds rawqc_* columns (PASS/WARN/FAIL per criterion + the failed items) to "
                 "QC_calibration, so Validation can drop profiles whose raw data failed. Uses the "
                 "Raw QC step's result when it was run on this folder; otherwise measures the raw "
                 "files first (~1 min per day).",
            font=(theme.FONT_FAMILY, 10), text_color=theme.TEXT_MUTED, anchor="w",
            wraplength=480, justify="left",
        ).grid(row=12, column=0, sticky="w", pady=(2, 0))
        return card

    def _on_channel_mode_change(self, *_):
        """Grey out the (unused) Perpendicular input in 2-PMT mode and retitle the
        Parallel input, so it's obvious only one input is needed."""
        dual = self.channel_mode.get().startswith("2-PMT")
        for w in getattr(self, "_perp_widgets", []):
            try:
                w.configure(state="disabled" if dual else "normal")
            except Exception:
                pass
        if getattr(self, "_par_label", None) is not None:
            self._par_label.configure(
                text="2-PMT file  —  file or folder (par cols A-D + perp E-H)"
                if dual else self._par_label_default)
        if getattr(self, "_perp_label", None) is not None:
            self._perp_label.configure(
                text="Perpendicular  —  (not used in 2-PMT mode)"
                if dual else self._perp_label_default,
                text_color=theme.TEXT_MUTED if dual else theme.TEXT_SECONDARY)

    # ── Card: Parameters ───────────────────────────────────────────────────
    def _build_params_card(self, parent) -> "Card":
        """Parameters laid out in PIPELINE ORDER — the same order the engine
        applies them:
            read .dat -> dead-time -> BG -> glue -> afterpulse -> overlap
            -> xR^2 -> /energy -> SNR gate -> depolarization calibration
        """
        card = Card(parent, title="Parameters (pipeline order)", icon="⚙️")
        body = card.body
        body.grid_columnconfigure(0, weight=1)
        r = 0

        def sub(text):
            nonlocal r
            self._subsection(body, text).grid(row=r, column=0, sticky="ew", pady=(10, 4))
            r += 1

        def frame(pady=(0, 4), cols=1):
            nonlocal r
            f = ctk.CTkFrame(body, fg_color="transparent")
            f.grid(row=r, column=0, sticky="ew", pady=pady)
            for i in range(cols):
                f.grid_columnconfigure(i, weight=1)
            r += 1
            return f

        def note(text, pady=(0, 6)):
            nonlocal r
            ctk.CTkLabel(body, text=text, font=theme.F_TINY, text_color=theme.TEXT_MUTED,
                         anchor="w", wraplength=480, justify="left").grid(
                row=r, column=0, sticky="w", pady=pady)
            r += 1

        def cb(parent_, text, var, **grid):
            return ctk.CTkCheckBox(
                parent_, text=text, variable=var,
                font=theme.F_SMALL, text_color=theme.TEXT_PRIMARY,
                fg_color=theme.ORANGE, hover_color=theme.ORANGE_HOVER,
                border_color=theme.BORDER, checkmark_color="#fff",
                corner_radius=4, border_width=2).grid(**grid)

        def menu(parent_, var, values, command=None, width=None, **grid):
            kw = dict(variable=var, values=values,
                      fg_color=theme.CARD_BG, button_color=theme.CARD_BG,
                      button_hover_color=theme.CREAM_SOFT, text_color=theme.TEXT_PRIMARY,
                      dropdown_fg_color=theme.CARD_BG, dropdown_text_color=theme.TEXT_PRIMARY,
                      dropdown_hover_color=theme.CREAM, corner_radius=theme.RADIUS_INPUT,
                      height=32, font=theme.F_BODY)
            if command:
                kw["command"] = command
            if width:
                kw["width"] = width
            m = ctk.CTkOptionMenu(parent_, **kw)
            m.grid(**grid)
            return m

        # ── 1. Read the .dat: raw layout & dead time ───────────────────────
        sub("1 · Raw layout & dead time")
        pr = frame(pady=(0, 2), cols=3)
        for i, (short, full) in enumerate([("Pre-trigger", "Licel pretrigger 1024"),
                                           ("No-pretrigger", "Legacy no pretrigger"),
                                           ("Auto-detect", "Auto detect")]):
            cmd = (self.auto_detect_bins if full == "Auto detect"
                   else (lambda n=full: self.apply_preset(n)))
            ctk.CTkButton(pr, text=short, command=cmd,
                          fg_color=theme.CREAM, hover_color=theme.ORANGE_SOFT,
                          text_color=theme.TEXT_PRIMARY, corner_radius=theme.RADIUS_BUTTON,
                          height=32, font=theme.F_SMALL,
                          ).grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 4, 0))
        ps = frame()
        ps.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(ps, text="Active preset:", font=(theme.FONT_FAMILY, 10),
                     text_color=theme.TEXT_MUTED, anchor="e").grid(row=0, column=0, sticky="e", padx=(0, 6))
        ctk.CTkLabel(ps, textvariable=self.preset_name, font=theme.F_SMALL,
                     text_color=theme.ORANGE, anchor="e").grid(row=0, column=1, sticky="e")

        f = frame(cols=3)
        FieldRow(f, "bin_spacing_m", self.bin_spacing_m).grid(row=0, column=0, sticky="ew", padx=(0, 6))
        FieldRow(f, "dead_time_ns", self.dead_time_ns).grid(row=0, column=1, sticky="ew", padx=3)
        FieldRow(f, "Pattern", self.pattern).grid(row=0, column=2, sticky="ew", padx=(6, 0))
        f = frame(cols=3)
        FieldRow(f, "pretrigger_bins", self.pretrigger_bins).grid(row=0, column=0, sticky="ew", padx=(0, 6))
        FieldRow(f, "first_signal_bin", self.first_signal_bin).grid(row=0, column=1, sticky="ew", padx=3)
        FieldRow(f, "first_signal_range_m", self.first_signal_range_m).grid(row=0, column=2, sticky="ew", padx=(6, 0))
        note("All three describe the SAME raw layout: the file starts with "
             "pretrigger_bins baseline bins, real signal begins at first_signal_bin "
             "(= pretrigger_bins + 1) at range first_signal_range_m. Use the presets above.")

        # ── 2. Background subtraction ──────────────────────────────────────
        sub("2 · Background (BG) subtraction")
        f = frame(cols=3)
        bgm = ctk.CTkFrame(f, fg_color="transparent")
        bgm.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        bgm.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(bgm, text="BG mode", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY, anchor="w").grid(row=0, column=0, sticky="w")
        menu(bgm, self.bg_mode, ["pretrigger", "fixed", "far_range"],
             row=1, column=0, sticky="ew", pady=(2, 0))
        FieldRow(f, "pretrigger trim bins", self.pretrigger_trim_bins).grid(row=0, column=1, sticky="ew", padx=3)
        f2 = frame(cols=2)
        FieldRow(f2, "bg_start_m (fixed mode)", self.bg_start_m).grid(row=0, column=0, sticky="ew", padx=(0, 6))
        FieldRow(f2, "bg_end_m (fixed mode)", self.bg_end_m).grid(row=0, column=1, sticky="ew", padx=(6, 0))

        # ── 3. Glue: analog <-> photon ─────────────────────────────────────
        sub("3 · Glue (analog ↔ photon)")
        f = frame(cols=4)
        FieldRow(f, "min_toggle_rate", self.min_toggle_rate).grid(row=0, column=0, sticky="ew", padx=(0, 6))
        FieldRow(f, "max_toggle_rate", self.max_toggle_rate).grid(row=0, column=1, sticky="ew", padx=3)
        FieldRow(f, "day_min_toggle", self.day_min_toggle_rate).grid(row=0, column=2, sticky="ew", padx=3)
        FieldRow(f, "day_max_toggle", self.day_max_toggle_rate).grid(row=0, column=3, sticky="ew", padx=(6, 0))
        f = frame(cols=2)
        FieldRow(f, "BG switch threshold (MHz)", self.toggle_bg_switch_threshold_mhz).grid(
            row=0, column=0, sticky="ew", padx=(0, 6))
        cb(f, "Auto day/night toggle rates", self.auto_toggle_selector,
           row=0, column=1, sticky="sw", padx=(6, 0), pady=(18, 0))
        f = frame(cols=3)
        FieldRow(f, "blend_r1_m", self.blend_r1_m).grid(row=0, column=0, sticky="ew", padx=(0, 6))
        FieldRow(f, "blend_r2_m", self.blend_r2_m).grid(row=0, column=1, sticky="ew", padx=3)
        cb(f, "Auto blend r1/r2", self.auto_blend,
           row=0, column=2, sticky="sw", padx=(6, 0), pady=(18, 0))
        f = frame(cols=1)
        cb(f, "Skip glue (photon only)", self.photon_only,
           row=0, column=0, sticky="w")
        cb(f, "Auto day/night glue: day → photon only, night → glue (overrides Skip glue)",
           self.glue_auto_daynight, row=1, column=0, sticky="w", pady=(6, 0))
        dt = ctk.CTkFrame(f, fg_color="transparent")
        dt.grid(row=2, column=0, columnspan=3, sticky="w", pady=(6, 0))
        ctk.CTkLabel(dt, text="Dead time per channel  ∥:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).pack(side="left", padx=(0, 6))
        ctk.CTkEntry(dt, textvariable=self.dead_time_par, width=55, **theme.input_style()).pack(side="left")
        ctk.CTkLabel(dt, text="⊥:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).pack(side="left", padx=(10, 6))
        ctk.CTkEntry(dt, textvariable=self.dead_time_perp, width=55, **theme.input_style()).pack(side="left")
        ctk.CTkLabel(dt, text="ns (blank = use dead_time_ns for both). Measured 2026-09-16: the two PMTs "
                             "differ, and each channel's own τ keeps its glue gain flat across rate "
                             "(spread 3.7–5.5 % → 1.0–2.3 %).",
                     font=theme.F_TINY, text_color=theme.TEXT_MUTED, wraplength=520,
                     justify="left").pack(side="left", padx=(8, 0))
        note("Toggle window = where analog and photon are BOTH linear, i.e. the glue gain "
             "photon/analog is flat. Measured 2026-09-15 (τ = 4.8 ns): flat within ±1 % from "
             "10 to 40 MHz. Below ~10 MHz the analog baseline error bends the gain; above "
             "~40 MHz the dead-time residual does. Licel's glue VI defaults to 1–10 MHz with "
             "an uncalibrated 3.0 ns. Re-measure after changing PMT, HV, discriminator or τ.")

        # ── 4. Corrections: afterpulse -> overlap -> energy ────────────────
        sub("4 · Corrections (afterpulse → overlap → R² → energy)")
        f = frame()
        f.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(f, text="Afterpulse parallel:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=0, padx=(0, 8))
        ctk.CTkEntry(f, textvariable=self.afterpulse_co_file, **theme.input_style()).grid(
            row=0, column=1, sticky="ew", padx=(0, 8))
        ctk.CTkButton(f, text="…", width=36,
                      command=lambda: self._pick_into(self.afterpulse_co_file, "Afterpulse parallel",
                                                      [("Cal", "*.dat *.csv *.xlsx *.xls")]),
                      **theme.secondary_button_style(height=34, font=theme.F_SMALL)).grid(row=0, column=2)
        f = frame()
        f.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(f, text="Afterpulse perpendicular:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=0, padx=(0, 8))
        ctk.CTkEntry(f, textvariable=self.afterpulse_cross_file, **theme.input_style()).grid(
            row=0, column=1, sticky="ew", padx=(0, 8))
        ctk.CTkButton(f, text="…", width=36,
                      command=lambda: self._pick_into(self.afterpulse_cross_file, "Afterpulse perpendicular",
                                                      [("Cal", "*.dat *.csv *.xlsx *.xls")]),
                      **theme.secondary_button_style(height=34, font=theme.F_SMALL)).grid(row=0, column=2)
        cb(f, "Calibration .dat has NO pretrigger (BG from far range)", self.ap_no_pretrigger,
           row=1, column=0, columnspan=3, sticky="w", pady=(6, 0))

        f = frame(cols=2)
        ov = ctk.CTkFrame(f, fg_color="transparent")
        ov.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        ov.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(ov, text="Overlap O(R)", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY, anchor="w").grid(row=0, column=0, sticky="w")
        menu(ov, self.overlap_mode, ["Disabled", "Analytical (NARIT)", "Load file"],
             command=lambda _v: self._update_corr_ui(), row=1, column=0, sticky="ew", pady=(2, 0))
        FieldRow(f, "O_min", self.overlap_o_min).grid(row=0, column=1, sticky="ew", padx=(6, 0))
        FieldRow(f, "start at (m)", self.min_range_m).grid(row=1, column=1, sticky="ew", padx=(6, 0), pady=(4, 0))

        self._ov_file_row = ctk.CTkFrame(body, fg_color="transparent")
        self._ov_file_row.grid(row=r, column=0, sticky="ew", pady=(0, 4))
        r += 1
        self._ov_file_row.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(self._ov_file_row, text="O(R) file:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=0, padx=(0, 8))
        self._ov_entry = ctk.CTkEntry(self._ov_file_row, textvariable=self.overlap_file,
                                      **theme.input_style())
        self._ov_entry.grid(row=0, column=1, sticky="ew", padx=(0, 8))
        ctk.CTkButton(self._ov_file_row, text="…", width=36,
                      command=lambda: self._pick_into(self.overlap_file, "Overlap O(R)",
                                                      [("Tabular", "*.csv *.xlsx *.xls")]),
                      **theme.secondary_button_style(height=34, font=theme.F_SMALL)).grid(row=0, column=2)

        f = frame(cols=3)
        FieldRow(f, "Energy (mJ)", self.energy_mj).grid(row=0, column=0, sticky="ew", padx=(0, 6))
        FieldRow(f, "sig_start_m", self.sig_start_m).grid(row=0, column=1, sticky="ew", padx=3)
        FieldRow(f, "sig_end_m", self.sig_end_m).grid(row=0, column=2, sticky="ew", padx=(6, 0))
        note("Overlap & energy cancel in δ (same telescope/shot) but are applied so the "
             "NRB parallel/perpendicular plots are fully corrected — comparable to MPL. "
             "Afterpulse is per-PMT (does NOT cancel) → give a separate cal file per channel.")

        # ── 5. Signal quality (SNR gate) ───────────────────────────────────
        sub("5 · Signal quality (SNR)")
        f = frame()
        f.grid_columnconfigure(2, weight=1)
        ctk.CTkLabel(f, text="Min perpendicular SNR (mask δ):", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=0, padx=(0, 8))
        ctk.CTkEntry(f, textvariable=self.snr_min, width=70,
                     **theme.input_style()).grid(row=0, column=1, sticky="w")
        ctk.CTkLabel(f, text="(δ set NaN where perpendicular SNR < this)",
                     font=theme.F_TINY, text_color=theme.TEXT_MUTED).grid(
            row=0, column=2, sticky="w", padx=(8, 0))
        ms = ctk.CTkFrame(f, fg_color="transparent")
        ms.grid(row=6, column=0, columnspan=3, sticky="w", pady=(6, 0))
        ctk.CTkLabel(ms, text="Skip files with fewer shots than:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).pack(side="left", padx=(0, 8))
        ctk.CTkEntry(ms, textvariable=self.min_shots, width=80, **theme.input_style()).pack(side="left")
        ctk.CTkLabel(ms, text="(aborted acquisitions: duplicate HH:MM columns, bias the night glue gain; 0 = keep all)",
                     font=theme.F_TINY, text_color=theme.TEXT_MUTED).pack(side="left", padx=(8, 0))
        fg = ctk.CTkFrame(f, fg_color="transparent")
        fg.grid(row=7, column=0, columnspan=3, sticky="w", pady=(6, 0))
        ctk.CTkLabel(fg, text="Fallback glue gain  ∥:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).pack(side="left", padx=(0, 6))
        ctk.CTkEntry(fg, textvariable=self.fallback_gain_par, width=60, **theme.input_style()).pack(side="left")
        ctk.CTkLabel(fg, text="⊥:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).pack(side="left", padx=(10, 6))
        ctk.CTkEntry(fg, textvariable=self.fallback_gain_perp, width=60, **theme.input_style()).pack(side="left")
        ctk.CTkLabel(fg, text="MHz/mV (used only when a night has < 2 clean glue fits, e.g. a cloudy night; "
                              "blank = off. 3.75 m at HV 750 V: 87 / 96; 30 m: 90 / 97 — Auto detect "
                              "picks the pair for the bin width)",
                     font=theme.F_TINY, text_color=theme.TEXT_MUTED).pack(side="left", padx=(8, 0))
        cb(f, "Analog saturation: use photon where the analog clipped (Licel overflow flag) "
              "or is recovering behind an overloading cloud",
           self.sat_handling, row=8, column=0, columnspan=3, sticky="w", pady=(6, 0))
        cb(f, "   … and blank (NaN) bins where the photon counter is saturated too (no valid estimate)",
           self.sat_mask_invalid, row=9, column=0, columnspan=3, sticky="w", pady=(2, 0))
        ctk.CTkLabel(
            f,
            text="The recorder flags a bin when the ADC hit its limit on any shot; that mean is not "
                 "the physical signal (Licel TR manual). Behind a cloud that drove the analog past "
                 "~100 mV the analog also reads high, then undershoots. Photon (≤ 30 MHz raw) replaces "
                 "those bins. Bins where both channels are saturated are marked 2 in the "
                 "Saturation_par/perp sheets; blanking them hides cloud peaks from Step 3, so it is off.",
            font=theme.F_TINY, text_color=theme.TEXT_MUTED,
            justify="left", wraplength=760,
        ).grid(row=10, column=0, columnspan=3, sticky="w", pady=(2, 0))
        cb(f, "PMT current check: drop the analog (photon only) when the pretrigger level exceeds "
              "the dark offset by more than the limit",
           self.pmt_check, row=11, column=0, columnspan=3, sticky="w", pady=(6, 0))
        cb(f, "Daytime: scale the analog with the night's glue gain instead of a daytime fit "
              "(only where the PMT current is within the limit)",
           self.day_night_gain, row=14, column=0, columnspan=3, sticky="w", pady=(6, 0))
        ctk.CTkLabel(
            f,
            text="Licel §9.7.5: once the background is above the min toggle there is nothing to fit — "
                 "use the scaled analog, the gain being constant at the same HV. The daytime fit gave "
                 "slopes of 0–92 MHz/mV on 2026-09-15, so most profiles fell back to photon only and "
                 "lost the near field to pile-up. Measured: above 1 km the two are the same (CV 7.5 vs "
                 "7.6 and 5.5 vs 4.8), while the profile now starts at ~50 m instead of ~0.9–1.4 km, "
                 "and that recovered near field agrees with the Mini-MPL to CV 16–18 %.",
            font=theme.F_TINY, text_color=theme.TEXT_MUTED,
            justify="left", wraplength=760,
        ).grid(row=15, column=0, columnspan=3, sticky="w", pady=(2, 0))
        pm = ctk.CTkFrame(f, fg_color="transparent")
        pm.grid(row=12, column=0, columnspan=3, sticky="w", pady=(2, 0))
        ctk.CTkLabel(pm, text="Limit (mV):", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).pack(side="left", padx=(0, 6))
        ctk.CTkEntry(pm, textvariable=self.pmt_max_dc_mv, width=55, **theme.input_style()).pack(side="left")
        ctk.CTkLabel(pm, text="Dark offset ∥:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).pack(side="left", padx=(12, 6))
        ctk.CTkEntry(pm, textvariable=self.dark_offset_par, width=60, **theme.input_style()).pack(side="left")
        ctk.CTkLabel(pm, text="⊥:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).pack(side="left", padx=(10, 6))
        ctk.CTkEntry(pm, textvariable=self.dark_offset_perp, width=60, **theme.input_style()).pack(side="left")
        ctk.CTkLabel(pm, text="mV (blank = median pretrigger of the run's night profiles)",
                     font=theme.F_TINY, text_color=theme.TEXT_MUTED).pack(side="left", padx=(8, 0))
        ctk.CTkLabel(
            f,
            text="Licel PMT manual §5.1: the average anode current must never exceed 100 µA = 5 mV analog; "
                 "above it the tube's protection clamps and the data are not meaningful. The pretrigger "
                 "analog = electronics dark offset (~5.6–6.0 mV here) + DC from sky light. At midday on "
                 "2026-09-08/14/15 the sky DC was 6.5–9.7 mV and the analog gain fell to 0.1–0.3 of the "
                 "night's. QC_calibration: par/perp_bg_analog_mv, _solar_dc_mv, _pmt_overcurrent, and "
                 "_analog_peak_over_half_range (§5.2: keep the peak below half the input range).",
            font=theme.F_TINY, text_color=theme.TEXT_MUTED,
            justify="left", wraplength=760,
        ).grid(row=13, column=0, columnspan=3, sticky="w", pady=(2, 0))
        cb(f, "Normalise NRB co/cross in the lower troposphere (BL → 1.0, full curve, no cut)",
           self.snr_gate, row=1, column=0, columnspan=3, sticky="w", pady=(6, 0))
        cb(f, "Repair corrupt photon StErr with the Poisson shot-noise estimate "
              "(raw binary; needed at 30 m)",
           self.poisson_stderr, row=2, column=0, columnspan=3, sticky="w", pady=(2, 0))
        ctk.CTkLabel(
            f,
            text="At high shots × high count rates the recorder's squared sum overflows 32-bit, "
                 "so the photon StErr it writes is garbage (≈36 618 MHz at 30 m / 300 s) and the "
                 "SNR gate then throws away good profiles. Ticked, the StErr is rebuilt from "
                 "√counts⁄shots — only on files where it is detectably broken, so 3.75 m files are "
                 "untouched. Untick to reproduce the Advanced Viewer exactly. "
                 "See docs/licel_stderr_limitation.md.",
            font=theme.F_TINY, text_color=theme.TEXT_MUTED,
            justify="left", wraplength=760,
        ).grid(row=3, column=0, columnspan=3, sticky="w", pady=(2, 0))
        cb(f, "Robust glue gain (median analog→photon gain; ignores cloud and noise-level bins)",
           self.robust_glue, row=4, column=0, columnspan=3, sticky="w", pady=(6, 0))
        ctk.CTkLabel(
            f,
            text="The analog→photon gain is a constant of the instrument (~86 MHz/mV ∥, ~95 MHz/mV ⊥ "
                 "on 2026-09-08). A least-squares line over every bin in the toggle window was pulled "
                 "down by bins inside clouds (photon pile-up) and far bins where the analog is near its "
                 "noise, giving ⊥ gains of 30-73 on some profiles and a δ 1.3-3× too low. Ticked, the "
                 "gain is the median of clean per-bin gains. Untick for the legacy least-squares fit. "
                 "QC_calibration shows which fit each profile used (par/perp_glue_fit_mode).",
            font=theme.F_TINY, text_color=theme.TEXT_MUTED,
            justify="left", wraplength=760,
        ).grid(row=5, column=0, columnspan=3, sticky="w", pady=(2, 0))

        # ── 6. Depolarization calibration (last: needs the finished NRB) ───
        sub("6 · Depolarization calibration")
        f = frame(pady=(2, 6))
        f.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(f, text="δ_mol (532 nm):", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=0, padx=(0, 8))
        menu(f, self.delta_mol_mode,
             ["Auto by date (0.0042 / 0.0036)", "Filter 1 nm (0.0042)", "Filter ≤0.5 nm (0.0036)",
              "Filter 2 nm (0.0058)", "Broadband (0.0144)", "Custom"],
             command=lambda _v: self._update_delta_mol_ui(), width=200,
             row=0, column=1, sticky="w")
        f = frame()
        ctk.CTkLabel(f, text="δ_mol value:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=0, padx=(0, 8))
        self._dm_entry = ctk.CTkEntry(f, textvariable=self.delta_mol, width=90,
                                      **theme.input_style())
        self._dm_entry.grid(row=0, column=1, sticky="w")
        f = frame(cols=2)
        FieldRow(f, "cal R_min (m)", self.cal_rmin_m).grid(row=0, column=0, sticky="ew", padx=(0, 6))
        FieldRow(f, "cal R_max (m)", self.cal_rmax_m).grid(row=0, column=1, sticky="ew", padx=(6, 0))
        f = frame()
        ctk.CTkLabel(f, text="δ cross-cal K far field (× δ, vs Mini-MPL):", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=0, padx=(0, 8))
        ctk.CTkEntry(f, textvariable=self.delta_cal_K, width=90, **theme.input_style()).grid(row=0, column=1, sticky="w")
        note("K = δ_MPL / δ_TR40 measured on the co-located Mini-MPL (far field 3.36, Nov 2026 nights). Below "
             "900 m a K(z) table applies (1.41 at 180 m): the near-field pulse makes the raw δ read high there "
             "(tools/alt_lab/nearfield_check.py). It adds the sheets Depol_delta_v_cal, R_att, Depol_delta_p and "
             "Aerosol_class (two-axis typing: δp × R_att, see the Particle type page). Existing sheets are "
             "unchanged. Empty or 0 = off. Re-measure K after any receiver change (e.g. the 0.2 nm filter).",
             pady=(0, 8))
        note("δ_mol is set by the receiver's interference filter, not by the laser: the first "
             "rotational-Raman lines lie 0.338 nm (N₂) / 0.407 nm (O₂) from 532 nm and are 75 % "
             "depolarized, so a wider filter raises δ_mol. Computed here and checked against "
             "Behrendt & Nakamura 2002 (0.2–0.5 nm → 0.0036–0.0038; all Raman → 0.0144): "
             "0.5 nm → 0.0036, 1 nm → 0.0042, 2 nm → 0.0058, 3 nm → 0.0080. This receiver uses a "
             "1 nm filter (both channels share it, before the polarizing beamsplitter). δ scales "
             "with this value. The cal window is assumed aerosol-free: C = ⟨δ*⟩_clean / δ_mol.",
             pady=(0, 8))

        self._update_corr_ui()
        return card

    def _delta_cal_k_value(self) -> float:
        """The K field as a number; empty / invalid / <= 0 -> 0.0 (typing sheets off)."""
        try:
            k = float(str(self.delta_cal_K.get()).strip() or 0)
        except (ValueError, tk.TclError):
            return 0.0
        return k if k > 0 else 0.0

    def _pick_into(self, var, title, filetypes):
        p = filedialog.askopenfilename(title=title, filetypes=filetypes + [("All", "*.*")])
        if p:
            var.set(p)

    def apply_preset(self, name: str):
        """Raw-layout presets — mirrors Step 2 so a no-pretrigger acquisition can
        be tried without hand-editing every field. The Licel pretrigger length is
        computed from the CURRENT bin width (1/16 of the trace = ~3840 m fixed),
        so it adapts to any range resolution (1024 bins @3.75 m, 128 @30 m)."""
        bw = float(self.bin_spacing_m.get()) or 3.75
        if name == "Licel pretrigger 1024":
            pre = int(round(3840.0 / bw))
            self.bg_mode.set("pretrigger"); self.pretrigger_bins.set(pre)
            self.first_signal_bin.set(pre + 1); self.first_signal_range_m.set(bw)
            self.pretrigger_trim_bins.set(max(1, int(round(24 * 3.75 / bw))))
            self.bg_start_m.set(0.0); self.bg_end_m.set(pre * bw)
        elif name == "Legacy no pretrigger":
            self.bg_mode.set("fixed"); self.pretrigger_bins.set(0)
            self.first_signal_bin.set(1); self.first_signal_range_m.set(bw)
            self.pretrigger_trim_bins.set(0)
            self.bg_start_m.set(13000.0); self.bg_end_m.set(14500.0)
        else:
            return
        self.blend_r1_m.set(1200.0); self.blend_r2_m.set(1800.0)
        self.min_toggle_rate.set(10.0); self.max_toggle_rate.set(40.0)
        self.day_min_toggle_rate.set(75.0); self.day_max_toggle_rate.set(130.0)
        self.toggle_bg_switch_threshold_mhz.set(10.0)
        self.sig_start_m.set(0.0); self.sig_end_m.set(15000.0)
        self.dead_time_ns.set(4.9)
        self.preset_name.set(name)
        self._log(f"Preset applied: {name} (bin={bw:g} m, pretrigger="
                  f"{int(self.pretrigger_bins.get())} bins)")

    def auto_detect_bins(self):
        """Auto-detect the raw layout from the first input file: reads the bin
        width (any range resolution), computes the Licel pretrigger length
        (1/16 of the trace = 1024 bins @3.75 m, 128 @30 m), and detects whether a
        pretrigger was used from the near-field peak position."""
        src = (self.co_folder.get().strip() or self.cross_folder.get().strip())
        if not src or not os.path.exists(src):
            messagebox.showerror("Error", "Choose a parallel/perpendicular input first.")
            return
        p = Path(src)
        files = [p] if p.is_file() else _depol_glob(p, self.pattern.get().strip() or "*.dat")
        if not files:
            messagebox.showerror("Error", "No .dat or raw files found in the input.")
            return
        try:
            # Vote over up to 5 files so a single anomalous acquisition (e.g. a
            # near-field electronic spike) does not flip the pretrigger decision.
            sample = files[: min(5, len(files))]
            infos = []
            for f in sample:
                try:
                    infos.append(nrb_detect_acquisition_layout(f))
                except Exception:
                    continue
            if not infos:
                raise ValueError("could not read any input file for layout detection.")
            bws = [i["bin_width_m"] for i in infos]
            bw = float(sorted(bws)[len(bws) // 2])          # median bin width
            votes = sum(1 for i in infos if i["has_pretrigger"])
            has_pre = votes >= (len(infos) - votes)          # majority (ties → yes)
            total = int(sorted(i["total_bins"] for i in infos)[len(infos) // 2])
            self.bin_spacing_m.set(bw)   # so apply_preset computes the right count
            self._log(f"Auto detect ({len(infos)} files): {total} bins, bin={bw:g} m, "
                      f"pretrigger={'yes' if has_pre else 'no'} "
                      f"[{votes}/{len(infos)} votes] -> {int(round(3840.0/bw)) if has_pre else 0} bins")
            self.apply_preset("Licel pretrigger 1024" if has_pre
                              else "Legacy no pretrigger")
            self._fallback_gain_for_bin(bw)
        except Exception as e:
            messagebox.showerror("Auto detect failed", str(e))

    def _fallback_gain_for_bin(self, bw: float):
        """The glue gain a cloudy night falls back to is measured per bin width (Raw QC's
        REF_GAIN: 87 / 96 at 3.75 m, 90 / 97 at 30 m). Switch to the detected width's pair
        unless the operator typed their own numbers."""
        if not _HAS_RAWQC:
            return
        refs = _rq.REF_GAIN
        pair = (self.fallback_gain_par.get().strip(), self.fallback_gain_perp.get().strip())
        known = {(f"{g['par']:g}", f"{g['perp']:g}") for g in refs.values()}
        width = min(refs, key=lambda w: abs(w - bw))
        if pair not in known or abs(width - bw) > 0.5:
            return
        g = refs[width]
        if pair != (f"{g['par']:g}", f"{g['perp']:g}"):
            self.fallback_gain_par.set(f"{g['par']:g}")
            self.fallback_gain_perp.set(f"{g['perp']:g}")
            self._log(f"Fallback glue gain set for {width:g} m bins: ∥ {g['par']:g} / ⊥ {g['perp']:g} MHz/mV")

    @staticmethod
    def _range_axis_for(path: Path, pretrigger_bins: int, dr_m: float = 3.75,
                        first_signal_range_m: float = 3.75,
                        first_signal_bin: Optional[int] = None) -> np.ndarray:
        """Range axis a .dat file yields after the first-signal cut — to build
        O(R)/A(R) on the same grid the engine will use. dr_m / first_signal_*
        must match the values handed to the engine or the arrays land on a
        different grid."""
        arr = _read_tr40_dat_ascii_array(Path(path))
        total = int(arr.shape[0])
        fsb = int(first_signal_bin) if first_signal_bin else int(pretrigger_bins) + 1
        n = total - (fsb - 1)
        return float(first_signal_range_m) + np.arange(n, dtype=float) * float(dr_m)

    def _update_corr_ui(self):
        if not hasattr(self, "_ov_entry"):
            return
        st = "normal" if self.overlap_mode.get().startswith("Load") else "disabled"
        try:
            self._ov_entry.configure(state=st)
        except Exception:
            pass

    @staticmethod
    def _subsection(parent, text: str) -> ctk.CTkLabel:
        return ctk.CTkLabel(
            parent, text=text.upper(), font=(theme.FONT_FAMILY, 10, "bold"),
            text_color=theme.TEXT_MUTED, anchor="w",
        )

    # ── Card: Run ──────────────────────────────────────────────────────────
    def _build_run_card(self, parent) -> "Card":
        card = Card(parent)
        body = card.body
        body.grid_columnconfigure(1, weight=1)
        self.run_btn = ctk.CTkButton(
            body, text="▶  Run Depolarization", command=self.run,
            **theme.primary_button_style(width=240),
        )
        self.run_btn.grid(row=0, column=0, sticky="w")
        self.pb = ctk.CTkProgressBar(
            body, variable=self.progress, progress_color=theme.ORANGE,
            fg_color=theme.LIGHT_GRAY, height=8, corner_radius=4,
        )
        self.pb.set(0)
        self.pb.grid(row=0, column=1, sticky="ew", padx=(16, 0))
        self.status = StatusBar(body)
        self.status.grid(row=1, column=0, columnspan=2, sticky="w", pady=(10, 0))
        return card

    def _build_console_card(self, parent) -> "ConsoleLog":
        self.console = ConsoleLog(parent, title="Console Log")
        return self.console

    # ── Card: Plot ─────────────────────────────────────────────────────────
    def _build_plot_card(self, parent) -> "Card":
        card = Card(parent, title="Depolarization Plot", icon="🧭")
        body = card.body
        body.grid_columnconfigure(0, weight=1)
        body.grid_rowconfigure(4, weight=1)

        # Controls row 1: mode + actions
        ctrl = ctk.CTkFrame(body, fg_color="transparent")
        ctrl.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        _menu_kw = dict(
            fg_color=theme.CARD_BG, button_color=theme.CARD_BG, button_hover_color=theme.CREAM_SOFT,
            text_color=theme.TEXT_PRIMARY, dropdown_fg_color=theme.CARD_BG,
            dropdown_text_color=theme.TEXT_PRIMARY, dropdown_hover_color=theme.CREAM,
            corner_radius=theme.RADIUS_INPUT, height=32, font=theme.F_BODY,
        )
        ctk.CTkLabel(ctrl, text="Source:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).pack(side="left")
        ctk.CTkOptionMenu(ctrl, variable=self.data_source, values=DEPOL_SOURCES,
                          command=lambda _v: self._update_plot_mode_options(),
                          width=140, **_menu_kw).pack(side="left", padx=(6, 10))
        ctk.CTkLabel(ctrl, text="Ch:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).pack(side="left")
        ctk.CTkOptionMenu(ctrl, variable=self.signal_channel,
                          values=["Parallel", "Perpendicular"],
                          command=lambda _v: self.refresh_plot(),
                          width=130, **_menu_kw).pack(side="left", padx=(6, 10))
        ctk.CTkLabel(ctrl, text="Plot:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).pack(side="left")
        self._plot_mode_menu = ctk.CTkOptionMenu(
            ctrl, variable=self.plot_mode, values=DEPOL_PLOT_MODES,
            command=lambda _v: self.refresh_plot(), width=200, **_menu_kw)
        self._plot_mode_menu.pack(side="left", padx=(6, 12))
        ctk.CTkButton(ctrl, text="Refresh", command=self.refresh_plot,
                      **theme.primary_button_style(width=90, height=32)).pack(side="left", padx=(0, 6))
        ctk.CTkButton(ctrl, text="Auto Scale", command=self.auto_scale,
                      **theme.secondary_button_style(width=90, height=32)).pack(side="left", padx=(0, 6))
        ctk.CTkButton(ctrl, text="PNG", command=self.save_png,
                      **theme.ghost_button_style(width=60, height=32)).pack(side="left", padx=(8, 0))
        ctk.CTkButton(ctrl, text="CSV", command=self.save_csv,
                      **theme.ghost_button_style(width=60, height=32)).pack(side="left")
        ctk.CTkButton(ctrl, text="Save set", command=self.save_signal_set,
                      **theme.secondary_button_style(width=90, height=32)).pack(side="left", padx=(8, 0))

        # Controls row 2: axis limits
        ctrl2 = ctk.CTkFrame(body, fg_color="transparent")
        ctrl2.grid(row=1, column=0, sticky="ew", pady=(0, 6))
        for lbl, var in [("x min", self.xmin_var), ("x max", self.xmax_var),
                         ("y min", self.ymin_var), ("y max", self.ymax_var)]:
            ctk.CTkLabel(ctrl2, text=lbl, font=theme.F_SMALL,
                         text_color=theme.TEXT_SECONDARY).pack(side="left")
            ctk.CTkEntry(ctrl2, textvariable=var, width=80,
                         **theme.input_style()).pack(side="left", padx=(4, 8))
        ctk.CTkButton(ctrl2, text="Apply Axis", command=self.apply_axes,
                      **theme.secondary_button_style(width=100, height=32)).pack(side="left")

        # Controls row 3: titles
        ctrl3 = ctk.CTkFrame(body, fg_color="transparent")
        ctrl3.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        for lbl, var, w in [("Chart title", self.chart_title_var, 200),
                            ("X title", self.x_title_var, 140),
                            ("Y title", self.y_title_var, 140)]:
            ctk.CTkLabel(ctrl3, text=lbl, font=theme.F_SMALL,
                         text_color=theme.TEXT_SECONDARY).pack(side="left")
            ctk.CTkEntry(ctrl3, textvariable=var, width=w,
                         **theme.input_style()).pack(side="left", padx=(4, 10))

        sel_row = ctk.CTkFrame(body, fg_color="transparent")
        sel_row.grid(row=3, column=0, sticky="ew", pady=(6, 6))
        sel_row.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(sel_row, text="Profiles (multi-select, for profile mode)", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY, anchor="w").grid(row=0, column=0, sticky="w")
        list_wrap = ctk.CTkFrame(sel_row, fg_color=theme.CREAM_SOFT,
                                 corner_radius=theme.RADIUS_INPUT, border_width=1,
                                 border_color=theme.BORDER, height=110)
        list_wrap.grid(row=1, column=0, sticky="ew", pady=(2, 0))
        list_wrap.grid_columnconfigure(0, weight=1)
        list_wrap.grid_rowconfigure(0, weight=1)
        list_wrap.grid_propagate(False)
        self.time_list = tk.Listbox(
            list_wrap, selectmode="extended", exportselection=False, height=5,
            bg=theme.CREAM_SOFT, fg=theme.TEXT_PRIMARY,
            selectbackground=theme.ORANGE_SOFT, selectforeground=theme.ORANGE,
            relief="flat", borderwidth=0, highlightthickness=0, font=(theme.FONT_FAMILY, 11),
        )
        self.time_list.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        btns = ctk.CTkFrame(list_wrap, fg_color="transparent")
        btns.grid(row=0, column=1, sticky="ns", padx=(0, 8), pady=8)
        ctk.CTkButton(btns, text="Select All",
                      command=lambda: self.time_list.selection_set(0, "end"),
                      **theme.ghost_button_style(width=90, height=28)).pack(pady=(0, 4))
        ctk.CTkButton(btns, text="Clear",
                      command=lambda: self.time_list.selection_clear(0, "end"),
                      **theme.ghost_button_style(width=90, height=28)).pack()

        canvas_wrap = ctk.CTkFrame(body, fg_color=theme.CARD_BG, corner_radius=theme.RADIUS_INPUT,
                                   border_width=1, border_color=theme.BORDER)
        canvas_wrap.grid(row=4, column=0, sticky="nsew", pady=(6, 0))
        canvas_wrap.grid_columnconfigure(0, weight=1)
        canvas_wrap.grid_rowconfigure(0, weight=1)
        self.fig = plt.Figure(figsize=(7, 5.0), dpi=100, facecolor=theme.CARD_BG)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_title("No data — run the depolarization first")
        self.ax.grid(True, alpha=0.3)
        self.canvas = FigureCanvasTkAgg(self.fig, master=canvas_wrap)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew", padx=4, pady=4)
        return card

    # ── Helpers ────────────────────────────────────────────────────────────
    def _log(self, msg): self.console.log(msg)
    def _safe(self, fn, *a, **kw): self.after(0, lambda: fn(*a, **kw))
    def _safe_log(self, msg): self._safe(self._log, msg)

    def _update_delta_mol_ui(self):
        mode = self.delta_mol_mode.get()
        if mode.startswith("Auto"):
            self._dm_entry.configure(state="disabled")   # the run picks 0.0042 / 0.0036 from the file times
        elif mode.startswith("Filter 1 nm"):
            self.delta_mol.set(0.0042)
            self._dm_entry.configure(state="disabled")
        elif mode.startswith("Filter ≤0.5"):
            self.delta_mol.set(0.0036)
            self._dm_entry.configure(state="disabled")
        elif mode.startswith("Filter 2 nm"):
            self.delta_mol.set(0.0058)
            self._dm_entry.configure(state="disabled")
        elif mode.startswith("Broadband"):
            self.delta_mol.set(0.0144)
            self._dm_entry.configure(state="disabled")
        else:
            self._dm_entry.configure(state="normal")

    def _autofill_after_pick(self, picked: str, sync_out: bool):
        """Mirror co-pol selection to cross + suggest an output path."""
        base = Path(picked)
        out_dir = base if base.is_dir() else base.parent
        if sync_out and not self.cross_folder.get().strip():
            self.cross_folder.set(picked)
        if sync_out and not self.out_path.get().strip():
            # inside a day folder: <day>/out/NRB-<date>.xlsx, the name the other steps expect
            self.out_path.set(str(_dayf.default_output(picked, "NRB", "Depol-output.xlsx")
                                  if _HAS_DAYF else out_dir / "Depol-output.xlsx"))

    def _pick_folder(self, var, sync_out=False):
        p = filedialog.askdirectory(title="Select folder")
        if p:
            var.set(p)
            self._autofill_after_pick(p, sync_out)

    def _pick_file(self, var, sync_out=False):
        p = filedialog.askopenfilename(
            title="Select .dat file",
            filetypes=[("TR40 data", "*.dat"), ("All files", "*.*")])
        if p:
            var.set(p)
            self._autofill_after_pick(p, sync_out)

    def _pick_output(self):
        p = filedialog.asksaveasfilename(
            defaultextension=".xlsx", filetypes=[("Excel", "*.xlsx")])
        if p:
            self.out_path.set(p)

    # ── Run ────────────────────────────────────────────────────────────────
    def run(self):
        if not _HAS_DEPOL:
            messagebox.showerror("Missing", "depol_engine.py not found.")
            return
        co = self.co_folder.get().strip()
        cross = self.cross_folder.get().strip() or co
        out = self.out_path.get().strip()
        mode = self.channel_mode.get()
        dual = mode.startswith("2-PMT")
        single = None if dual else ("par" if mode.startswith("Parallel")
                  else "perp" if mode.startswith("Perpendicular") else None)
        if dual:
            # 2-PMT: one folder/file, each .dat holds both channels (uses Parallel input).
            if not co or not os.path.exists(co):
                messagebox.showerror(
                    "Error", "Choose a valid 2-PMT file or folder in the Parallel input.")
                return
        elif single is not None:
            # Single-channel: only the chosen channel's input must exist.
            src = (self.cross_folder.get().strip() or co) if single == "perp" else co
            if not src or not os.path.exists(src):
                messagebox.showerror(
                    "Error", f"Choose a valid {'parallel' if single == 'par' else 'perpendicular'} "
                             "file or folder for the single-channel run.")
                return
        else:
            if not co or not os.path.exists(co):
                messagebox.showerror("Error", "Choose a valid parallel file or folder.")
                return
            if not os.path.exists(cross):
                messagebox.showerror("Error", "Choose a valid perpendicular file or folder.")
                return
        if not out:
            messagebox.showerror("Error", "Choose an output path.")
            return
        try:
            dmol_auto = self.delta_mol_mode.get().startswith("Auto")
            dmol = 1.0 if dmol_auto else float(self.delta_mol.get())   # 1.0 = placeholder for the check below
            cmin = float(self.cal_rmin_m.get())
            cmax = float(self.cal_rmax_m.get())
            pbins = int(self.pretrigger_bins.get())
            energy = float(self.energy_mj.get())
            o_min = float(self.overlap_o_min.get())
            snr_min_val = float(self.snr_min.get())
            min_shots_val = float(self.min_shots.get())
            fb_par = float(self.fallback_gain_par.get()) if self.fallback_gain_par.get().strip() else None
            fb_perp = float(self.fallback_gain_perp.get()) if self.fallback_gain_perp.get().strip() else None
            pmt_lim = float(self.pmt_max_dc_mv.get())
            off_par = float(self.dark_offset_par.get()) if self.dark_offset_par.get().strip() else None
            off_perp = float(self.dark_offset_perp.get()) if self.dark_offset_perp.get().strip() else None
            dt_par = float(self.dead_time_par.get()) if self.dead_time_par.get().strip() else None
            dt_perp = float(self.dead_time_perp.get()) if self.dead_time_perp.get().strip() else None
        except Exception:
            messagebox.showerror("Error", "Invalid numeric parameter.")
            return
        if not (dmol > 0 and cmax > cmin):
            messagebox.showerror("Error", "Need δ_mol > 0 and cal R_max > R_min.")
            return

        ov_mode = self.overlap_mode.get()
        ov_file = self.overlap_file.get().strip()
        ap_co_file = self.afterpulse_co_file.get().strip()
        ap_cr_file = self.afterpulse_cross_file.get().strip()
        glue_mode = ("auto_day_night" if bool(self.glue_auto_daynight.get())
                     else "photon_only" if bool(self.photon_only.get()) else "auto")
        # Read the raw-processing params on the UI thread (tk vars are not
        # thread-safe) and hand the worker a plain dict.
        try:
            raw_p = {
                "dr_m": float(self.bin_spacing_m.get()),
                "dead_time_ns": float(self.dead_time_ns.get()),
                "bg_mode": self.bg_mode.get().strip().lower(),
                "bg_start_m": float(self.bg_start_m.get()),
                "bg_end_m": float(self.bg_end_m.get()),
                "first_signal_bin": int(self.first_signal_bin.get()),
                "first_signal_range_m": float(self.first_signal_range_m.get()),
                "pretrigger_trim_bins": int(self.pretrigger_trim_bins.get()),
                "min_toggle_rate": float(self.min_toggle_rate.get()),
                "max_toggle_rate": float(self.max_toggle_rate.get()),
                "auto_toggle_selector": bool(self.auto_toggle_selector.get()),
                "day_min_toggle_rate": float(self.day_min_toggle_rate.get()),
                "day_max_toggle_rate": float(self.day_max_toggle_rate.get()),
                "toggle_bg_switch_threshold_mhz": float(self.toggle_bg_switch_threshold_mhz.get()),
                "blend_r1_m": float(self.blend_r1_m.get()),
                "blend_r2_m": float(self.blend_r2_m.get()),
                "auto_blend": bool(self.auto_blend.get()),
                "sig_start_m": float(self.sig_start_m.get()),
                "sig_end_m": float(self.sig_end_m.get()),
                "min_range_m": float(self.min_range_m.get()),
                "glue_fit": "robust" if bool(self.robust_glue.get()) else "ols",
            }
        except Exception as e:
            messagebox.showerror("Invalid parameter", str(e)); return

        attach_rawqc = bool(self.attach_rawqc.get()) and _HAS_RAWQC
        # Raw-binary photon-StErr policy (tk var read on the UI thread).
        poisson_mode = "auto" if bool(self.poisson_stderr.get()) else "off"

        self.run_btn.configure(state="disabled")
        self.progress.set(0.0); self.pb.set(0.0)
        self.status.set("Running…", "running")
        self._log("=== START Depolarization ===")
        pat = self.pattern.get().strip() or "*.dat"
        date_str_val = self.date_str.get().strip()

        def progress_cb(v):
            self._safe(self.progress.set, v)
            self._safe(self.pb.set, max(0.0, min(1.0, v / 100.0)))

        def worker():
            try:
                # Photon-StErr policy for every raw binary read in this run.
                try:
                    _nrb_set_poisson_stderr_mode(poisson_mode)
                    self._safe(self._log,
                               "Photon StErr: Poisson repair "
                               + ("ON (applied only where the hardware value is corrupt)"
                                  if poisson_mode == "auto"
                                  else "OFF (raw hardware value as-is)"))
                except Exception as pe:
                    self._safe(self._log, f"[WARN] photon StErr mode: {pe}")

                # Build O(R) + A(R) once from the first pair's range axis
                # (same instrument → same grid for every profile).
                ov_arr = ap_co_arr = ap_cr_arr = None
                try:
                    pairs0 = _depol_resolve(Path(co), Path(cross), pattern=pat)
                    first_co = pairs0[0][1] if pairs0 else None
                    if first_co is None and (dual or single is not None):
                        # 2-PMT / single-channel input has no co/cross pairs to resolve (one
                        # folder of raw files), so O(R) and A(R) were silently never built. The
                        # range axis only needs one file of the instrument: same grid for all.
                        src = Path(cross if single == "perp" else co)
                        cand = [src] if src.is_file() else _depol_glob(src, pat)
                        first_co = cand[0] if cand else None
                    if first_co is not None:
                        r_axis = self._range_axis_for(
                            first_co, pbins, dr_m=raw_p["dr_m"],
                            first_signal_range_m=raw_p["first_signal_range_m"],
                            first_signal_bin=raw_p["first_signal_bin"])
                        if not ov_mode.startswith("Disabled") and _HAS_OVERLAP:
                            mk = "load" if ov_mode.startswith("Load") else "analytical"
                            ov_arr = _get_overlap_array(mode=mk, r_m_target=r_axis,
                                                        file_path=ov_file or None, hardware=None)
                            self._safe(self._log, f"Overlap O(R): {mk} mode applied")
                        # Calibration .dat may have no pretrigger block (laser
                        # firing, telescope covered) → 0 pretrigger bins + far-range BG.
                        no_pre = bool(self.ap_no_pretrigger.get())
                        ap_kw = dict(
                            pretrigger_bins=0 if no_pre else pbins,
                            first_signal_bin=1 if no_pre else None,
                            pretrigger_trim_bins=0 if no_pre else 24,
                            bg_mode="far_range" if no_pre else "pretrigger",
                        )
                        if ap_co_file and _HAS_AFTERPULSE:
                            ap_co_arr = _get_afterpulse_array(
                                mode="load", r_m_target=r_axis, file_path=ap_co_file, **ap_kw)
                            self._safe(self._log, "Afterpulse parallel applied"
                                       + (" (no-pretrigger cal)" if no_pre else ""))
                        if ap_cr_file and _HAS_AFTERPULSE:
                            ap_cr_arr = _get_afterpulse_array(
                                mode="load", r_m_target=r_axis, file_path=ap_cr_file, **ap_kw)
                            self._safe(self._log, "Afterpulse perpendicular applied"
                                       + (" (no-pretrigger cal)" if no_pre else ""))
                except Exception as ce:
                    self._safe(self._log, f"[WARN] correction setup: {ce}")

                raw_qc_flags = None
                if attach_rawqc:
                    try:
                        qfolder = Path(co) if Path(co).is_dir() else Path(co).parent
                        st = self.app_state
                        if (st.rawqc_df is not None and st.rawqc_folder
                                and Path(st.rawqc_folder).resolve() == qfolder.resolve()):
                            qdf = st.rawqc_df
                            self._safe_log("Raw QC: using the Raw QC step's result for this folder")
                        else:
                            self._safe_log("Raw QC: measuring the raw files (no Raw QC result for this folder)…")
                            qdf = _rq.check_folder(qfolder)
                        if qdf is not None and len(qdf):
                            raw_qc_flags = _rq.profile_flags(qdf)
                            sc = _rq.score(_rq.summarize(qdf))
                            self._safe_log(f"Raw QC: {sc['passed']} / {sc['total']} criteria passed "
                                           f"({sc['partial']} partial, {sc['failed']} failed)")
                        else:
                            self._safe_log("[WARN] Raw QC: no Licel raw files found — not attached")
                    except Exception as qe:
                        self._safe_log(f"[WARN] Raw QC not attached: {qe}")

                res = _depol_run(
                    Path(co), Path(cross), Path(out),
                    raw_qc=raw_qc_flags,
                    delta_mol=("auto" if dmol_auto else dmol), cal_rmin_m=cmin, cal_rmax_m=cmax,
                    pattern=pat, pretrigger_bins=pbins,
                    date_str=date_str_val,
                    gluing_mode=glue_mode,
                    energy_mj=energy,
                    overlap_O_R=ov_arr, overlap_O_min=o_min,
                    afterpulse_co=ap_co_arr, afterpulse_cross=ap_cr_arr,
                    snr_min=snr_min_val, snr_gate=bool(self.snr_gate.get()),
                    min_shots=min_shots_val,
                    fallback_glue_gain_par=fb_par,
                    fallback_glue_gain_perp=fb_perp,
                    saturation_handling=bool(self.sat_handling.get()),
                    mask_saturated_invalid=bool(self.sat_mask_invalid.get()),
                    pmt_current_check=bool(self.pmt_check.get()),
                    pmt_max_dc_mv=pmt_lim,
                    dark_offset_par_mv=off_par, dark_offset_perp_mv=off_perp,
                    dead_time_ns_par=dt_par, dead_time_ns_perp=dt_perp,
                    day_glue_from_night_gain=bool(self.day_night_gain.get()),
                    single_channel=single,
                    dual_channel_file=dual,
                    delta_cal_K=self._delta_cal_k_value(),
                    # Full raw-processing parameters (forwarded to build_single_profile
                    # via nrb_kwargs) so Step 3 runs standalone without Step 2.
                    dr_m=raw_p["dr_m"],
                    dead_time_ns=raw_p["dead_time_ns"],
                    bg_mode=raw_p["bg_mode"],
                    bg_start_m=raw_p["bg_start_m"], bg_end_m=raw_p["bg_end_m"],
                    first_signal_bin=raw_p["first_signal_bin"],
                    first_signal_range_m=raw_p["first_signal_range_m"],
                    pretrigger_trim_bins=raw_p["pretrigger_trim_bins"],
                    min_toggle_rate=raw_p["min_toggle_rate"],
                    max_toggle_rate=raw_p["max_toggle_rate"],
                    auto_toggle_selector=raw_p["auto_toggle_selector"],
                    day_min_toggle_rate=raw_p["day_min_toggle_rate"],
                    day_max_toggle_rate=raw_p["day_max_toggle_rate"],
                    toggle_bg_switch_threshold_mhz=raw_p["toggle_bg_switch_threshold_mhz"],
                    blend_r1_m=raw_p["blend_r1_m"], blend_r2_m=raw_p["blend_r2_m"],
                    auto_blend=raw_p["auto_blend"],
                    sig_start_m=raw_p["sig_start_m"], sig_end_m=raw_p["sig_end_m"],
                    min_range_m=raw_p["min_range_m"],
                    glue_fit=raw_p["glue_fit"],
                    strict=False, logger=self._safe_log, progress_cb=progress_cb,
                )
                dv = res["delta_v"]
                qc = res["qc"]
                self._dv_df = dv
                self._qc_df = qc
                self._nrb_co_df = res["nrb_co"]
                self._nrb_cross_df = res["nrb_cross"]
                self._snr_co_df = res.get("snr_co")
                self._snr_cross_df = res.get("snr_cross")
                self._profiles_diag = res.get("profiles_diag", []) or []
                n_ok = int((qc["status"] == "ok").sum()) if "status" in qc else len(qc)
                # Report the C actually used (own window or the night's), not the
                # mean of every raw C -- a cloud-blocked window produces values
                # like -5928 that made the average meaningless.
                _cu = pd.to_numeric(qc.get("C_used"), errors="coerce") if "C_used" in qc else pd.Series(dtype=float)
                cmean = float(_cu.median()) if len(_cu.dropna()) else float("nan")
                self._safe(self._populate_times)
                self._safe(self._log,
                           f"Depol done: {n_ok} pair(s) · C used (median) = {cmean:.2f} · "
                           f"δ_mol={'auto (see above)' if dmol_auto else dmol} · cal {cmin:.0f}-{cmax:.0f} m")
                self._safe(self._log, f"[OK] Saved: {Path(out).resolve()}")
                self._safe(self.progress.set, 100.0); self._safe(self.pb.set, 1.0)
                self._safe(self.status.set, "Done", "ok")
                self._safe(self.refresh_plot)
                self._safe(self.app_state.set_depol, str(Path(out).resolve()))
                # This workbook also carries a normalised "NRB profile" + "SNR"
                # sheet, so publish it as the NRB source — ALT/Fernald can read it
                # directly (auto-fills their NRB field only when still empty, so a
                # dedicated Step-2 run is never clobbered).
                self._safe(self.app_state.set_step2, str(Path(out).resolve()))
                self._safe(self._log,
                           "Depol workbook also provides 'NRB profile' + 'SNR' "
                           "→ usable directly in ALT / Fernald.")
                self._safe(messagebox.showinfo, "Step 3 Complete", f"Saved:\n{out}")
            except Exception as e:
                self._safe(self._log, f"[FAILED] {e}")
                self._safe(self.status.set, "Failed", "error")
                self._safe(messagebox.showerror, "Failed", str(e))
            finally:
                self._safe(self.run_btn.configure, state="normal")
                self._safe(self._log, "=== END ===")

        threading.Thread(target=worker, daemon=True).start()

    # ── Plotting ───────────────────────────────────────────────────────────
    @staticmethod
    def _col_label(c) -> str:
        ts = pd.to_datetime(c, errors="coerce")
        return ts.strftime("%m-%d %H:%M") if pd.notna(ts) else str(c)

    def _populate_times(self):
        self.time_list.delete(0, "end")
        self._ts_labels = []
        if self._dv_df is None:
            return
        for c in [c for c in self._dv_df.columns if c != "Range(m)"]:
            lbl = self._col_label(c)
            self._ts_labels.append(lbl)
            self.time_list.insert("end", lbl)
        if self._ts_labels:
            self.time_list.selection_set(0)

    def _selected_indices(self) -> List[int]:
        sel = list(self.time_list.curselection())
        return sel if sel else ([0] if self._ts_labels else [])

    @staticmethod
    def _parse_lim(s):
        s = str(s).strip()
        return None if s == "" else float(s)

    def apply_axes(self, redraw: bool = True):
        try:
            xmin = self._parse_lim(self.xmin_var.get())
            xmax = self._parse_lim(self.xmax_var.get())
            ymin = self._parse_lim(self.ymin_var.get())
            ymax = self._parse_lim(self.ymax_var.get())
            if xmin is not None or xmax is not None:
                self.ax.set_xlim(left=xmin, right=xmax)
            if ymin is not None or ymax is not None:
                self.ax.set_ylim(bottom=ymin, top=ymax)
            if redraw:
                self.canvas.draw_idle()
        except Exception:
            pass

    def auto_scale(self):
        for v in [self.xmin_var, self.xmax_var, self.ymin_var, self.ymax_var]:
            v.set("")
        self.ax.relim()
        self.ax.autoscale_view()
        self.canvas.draw_idle()

    def _current_plot_df(self):
        """The DataFrame behind the current plot mode (for CSV export)."""
        mode = self.plot_mode.get()
        if mode == "delta_v":
            return self._dv_df
        if mode == "NRB parallel":
            return self._nrb_co_df
        if mode == "NRB perpendicular":
            return self._nrb_cross_df
        # both-channel modes -> merge parallel + perpendicular on Range(m)
        if mode == "SNR parallel + perpendicular":
            a, b = self._snr_co_df, self._snr_cross_df
        else:
            a, b = self._nrb_co_df, self._nrb_cross_df
        if a is None:
            return b
        if b is None:
            return a
        try:
            aa = a.add_suffix(" [parallel]").rename(columns={"Range(m) [parallel]": "Range(m)"})
            bb = b.add_suffix(" [perpendicular]").rename(columns={"Range(m) [perpendicular]": "Range(m)"})
            return aa.merge(bb, on="Range(m)", how="outer")
        except Exception:
            return a

    def save_csv(self):
        df = self._current_plot_df()
        if df is None:
            messagebox.showinfo("No data", "Run the depolarization first.")
            return
        out = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not out:
            return
        try:
            df.to_csv(out, index=False)
            self._log(f"Saved CSV: {out}")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def _update_plot_mode_options(self):
        """Switch the Plot dropdown modes when Source changes (mirror Step 2)."""
        src = self.data_source.get()
        if src == "Raw .dat":
            vals = RAW_PLOT_MODES
        elif src == "Processed":
            vals = PROCESSED_PLOT_MODES
        else:
            vals = DEPOL_PLOT_MODES
        if getattr(self, "_plot_mode_menu", None) is not None:
            self._plot_mode_menu.configure(values=vals)
        if self.plot_mode.get() not in vals:
            self.plot_mode.set(vals[0])
        self.refresh_plot()

    def _chan_key(self) -> str:
        return "par" if self.signal_channel.get().startswith("Parallel") else "perp"

    def refresh_plot(self):
        self.ax.clear()
        src = self.data_source.get()
        try:
            if src == "Depolarization":
                if self._dv_df is None:
                    self.ax.set_title("No data — run the depolarization first")
                    self.ax.grid(True, alpha=0.3); self.canvas.draw_idle()
                    return
                mode = self.plot_mode.get()
                if mode == "delta_v":
                    self._plot_delta_v()
                elif mode == "NRB parallel":
                    self._plot_nrb(self._nrb_co_df, "NRB parallel", theme.NAVY)
                elif mode == "NRB perpendicular":
                    self._plot_nrb(self._nrb_cross_df, "NRB perpendicular", theme.ORANGE)
                elif mode == "SNR parallel + perpendicular":
                    self._plot_snr_both()
                else:  # NRB parallel + perpendicular
                    self._plot_nrb_both()
            else:
                self._plot_signal(src)
            # user-typed axis titles override the per-mode defaults
            if self.x_title_var.get().strip():
                self.ax.set_xlabel(self.x_title_var.get())
            if self.y_title_var.get().strip():
                self.ax.set_ylabel(self.y_title_var.get())
            self.apply_axes(redraw=False)
        except Exception as e:
            self.ax.set_title(f"Plot error: {e}")
        self.fig.tight_layout(); self.canvas.draw_idle()

    # ── Per-channel signal views (analog / glue / NRB), like Step 2 ──────────
    def _plot_signal(self, src):
        if not self._profiles_diag:
            self.ax.set_title("No data — run the depolarization first")
            self.ax.grid(True, alpha=0.3); return
        chan = self._chan_key()
        ch_label = self.signal_channel.get()
        mode = self.plot_mode.get()
        sel = self._selected_indices()
        if not sel:
            self.ax.set_title("Select a profile (time) on the left")
            self.ax.grid(True, alpha=0.3); return
        if mode == "Glue Overlay":
            self._plot_signal_glue_overlay(sel[0], chan, ch_label)
        else:
            col = {"Analog Raw": "analog_mV", "Photon Raw": "photon_MHz",
                   "Photon DT": "photon_deadtime_corr_MHz",
                   "Analog Scaled": "analog_scaled_MHz",
                   "Glue": "glued_profile_MHz", "NRB": "nrb"}.get(mode)
            for i in sel:
                if i >= len(self._profiles_diag):
                    continue
                d = self._profiles_diag[i].get(chan)
                if not d or col not in d:
                    continue
                R = np.asarray(d["range_m"], float); y = np.asarray(d[col], float)
                m = np.isfinite(R) & np.isfinite(y)
                if m.any():
                    self.ax.plot(R[m], y[m], lw=1.3,
                                 label=f"{ch_label} {self._ts_labels[i]}")
            self.ax.set_title(self.chart_title_var.get() or f"{ch_label} · {src} · {mode}")
        self.ax.set_xlabel("Range (m)")
        ylab = {"Analog Raw": "Analog (mV)", "Photon Raw": "Photon (MHz)",
                "Photon DT": "Photon DT (MHz)", "Analog Scaled": "Analog scaled (MHz)",
                "Glue": "Glued (MHz)", "NRB": "NRB (norm.)",
                "Glue Overlay": "Signal (MHz)"}.get(mode, "Signal")
        self.ax.set_ylabel(ylab)
        self.ax.grid(True, alpha=0.3)
        if self.ax.get_legend_handles_labels()[0]:
            self.ax.legend(fontsize=8, loc="best")

    def _plot_signal_glue_overlay(self, i, chan, ch_label):
        d = self._profiles_diag[i].get(chan) if i < len(self._profiles_diag) else None
        if not d:
            self.ax.set_title("No data for this profile"); return
        R = np.asarray(d["range_m"], float)

        def _pf(y, **kw):
            y = np.asarray(y, float); m = np.isfinite(R) & np.isfinite(y)
            if m.any():
                self.ax.plot(R[m], y[m], **kw)

        _pf(d["photon_deadtime_corr_MHz"], color=theme.NAVY, lw=1.0, alpha=0.85, label="Photon DT")
        _pf(d["analog_scaled_MHz"], color=theme.GREEN, lw=1.0, ls="--", alpha=0.85, label="Scaled Analog")
        _pf(d["glued_profile_MHz"], color=theme.ORANGE, lw=1.8, label="Glued")
        mt = d.get("meta", {}) or {}
        for key in ("min_toggle_rate", "max_toggle_rate"):
            v = mt.get(key)
            if v is not None and np.isfinite(v):
                self.ax.axhline(float(v), color=theme.TEXT_MUTED, ls=":", lw=0.9, alpha=0.7,
                                label=f"{key.replace('_rate','')} = {float(v):g}")
        for key, color in [("blend_r1_used_m", theme.BROWN), ("blend_r2_used_m", theme.RED)]:
            v = mt.get(key)
            if v is not None and np.isfinite(v):
                self.ax.axvline(float(v), color=color, ls="--", lw=0.9, alpha=0.85,
                                label=f"{key[6:8]} = {float(v):.0f} m")
        self.ax.set_title(self.chart_title_var.get()
                          or f"Glue Overlay · {ch_label} · {self._ts_labels[i]}")

    # All Step-6 plots use X = Range (m), Y = value (like Step 4 profile view).
    def _plot_delta_v(self):
        df = self._dv_df
        R = df["Range(m)"].to_numpy(float)
        cols = [c for c in df.columns if c != "Range(m)"]
        # aerosol-type bands as horizontal spans (δ_v is on the Y axis now)
        band_colors = ["#D9E9F4", "#E5F4EA", "#FFE9DD", "#FFD3B9", "#F3D0D7"]
        for (lo, hi, _lab), col in zip(AEROSOL_TYPE_BANDS or [], band_colors):
            self.ax.axhspan(lo, min(hi, 0.4), color=col, alpha=0.40, zorder=0)
        for i in self._selected_indices():
            if i >= len(cols):
                continue
            y = df[cols[i]].to_numpy(float)
            m = np.isfinite(R) & np.isfinite(y)
            if m.any():
                self.ax.plot(R[m], y[m], lw=1.5, label=self._ts_labels[i])
        self.ax.set_xlabel("Range (m)")
        self.ax.set_ylabel("Volume depolarization ratio  δ_v")
        self.ax.set_xlim(0, 5000)
        self.ax.set_ylim(0, 0.4)
        self.ax.set_title(self.chart_title_var.get() or "Depolarization δ_v")
        self.ax.grid(True, alpha=0.3)
        # Only legend when something was actually drawn — a single-channel run has
        # no delta (all-NaN), so nothing is plotted and legend() would warn.
        if self.ax.get_legend_handles_labels()[0]:
            self.ax.legend(fontsize=8, loc="best")

    def _plot_nrb(self, df, label, color):
        if df is None:
            self.ax.set_title(f"{label}: no data"); return
        R = df["Range(m)"].to_numpy(float)
        cols = [c for c in df.columns if c != "Range(m)"]
        for k, i in enumerate(self._selected_indices()):
            if i >= len(cols):
                continue
            y = df[cols[i]].to_numpy(float)
            m = np.isfinite(R) & np.isfinite(y)
            if m.any():
                self.ax.plot(R[m], y[m], lw=1.4,
                             color=(color if len(self._selected_indices()) == 1 else None),
                             label=self._ts_labels[i])
        self.ax.set_xlabel("Range (m)")
        self.ax.set_ylabel(f"{label}  (MHz·m²·J⁻¹, physical)")
        self.ax.set_xlim(0, 6000)
        self.ax.set_title(self.chart_title_var.get() or f"{label} profile")
        self.ax.grid(True, alpha=0.3)
        if self.ax.get_legend_handles_labels()[0]:
            self.ax.legend(fontsize=8, loc="best")

    def _plot_nrb_both(self):
        if self._nrb_co_df is None or self._nrb_cross_df is None:
            self.ax.set_title("No data"); return
        Rco = self._nrb_co_df["Range(m)"].to_numpy(float)
        Rcr = self._nrb_cross_df["Range(m)"].to_numpy(float)
        co_cols = [c for c in self._nrb_co_df.columns if c != "Range(m)"]
        cr_cols = [c for c in self._nrb_cross_df.columns if c != "Range(m)"]
        for i in self._selected_indices():
            if i < len(co_cols):
                y = self._nrb_co_df[co_cols[i]].to_numpy(float)
                m = np.isfinite(Rco) & np.isfinite(y)
                if m.any():
                    self.ax.plot(Rco[m], y[m], lw=1.5, color=theme.NAVY,
                                 label=f"parallel {self._ts_labels[i]}")
            if i < len(cr_cols):
                y = self._nrb_cross_df[cr_cols[i]].to_numpy(float)
                m = np.isfinite(Rcr) & np.isfinite(y)
                if m.any():
                    self.ax.plot(Rcr[m], y[m], lw=1.5, color=theme.ORANGE, ls="--",
                                 label=f"perpendicular {self._ts_labels[i]}")
        self.ax.set_xlabel("Range (m)")
        self.ax.set_ylabel("NRB  (MHz·m²·J⁻¹, physical)")
        self.ax.set_xlim(0, 6000)
        self.ax.set_title(self.chart_title_var.get() or "NRB parallel (navy) vs perpendicular (orange)")
        self.ax.grid(True, alpha=0.3)
        if self.ax.get_legend_handles_labels()[0]:
            self.ax.legend(fontsize=8, loc="best")

    def _plot_snr_both(self):
        if self._snr_co_df is None or self._snr_cross_df is None:
            self.ax.set_title("No SNR data — re-run Step 6"); return
        Rco = self._snr_co_df["Range(m)"].to_numpy(float)
        Rcr = self._snr_cross_df["Range(m)"].to_numpy(float)
        co_cols = [c for c in self._snr_co_df.columns if c != "Range(m)"]
        cr_cols = [c for c in self._snr_cross_df.columns if c != "Range(m)"]
        for i in self._selected_indices():
            if i < len(co_cols):
                y = self._snr_co_df[co_cols[i]].to_numpy(float)
                m = np.isfinite(Rco) & np.isfinite(y) & (y > 0)
                if m.any():
                    self.ax.plot(Rco[m], y[m], lw=1.5, color=theme.NAVY,
                                 label=f"parallel {self._ts_labels[i]}")
            if i < len(cr_cols):
                y = self._snr_cross_df[cr_cols[i]].to_numpy(float)
                m = np.isfinite(Rcr) & np.isfinite(y) & (y > 0)
                if m.any():
                    self.ax.plot(Rcr[m], y[m], lw=1.5, color=theme.ORANGE, ls="--",
                                 label=f"perpendicular {self._ts_labels[i]}")
        # δ-mask threshold line (cross SNR below this → δ masked)
        try:
            thr = float(self.snr_min.get())
        except Exception:
            thr = 3.0
        self.ax.axhline(thr, color=theme.RED, lw=1.0, ls=":",
                        label=f"δ mask (SNR={thr:g})")
        self.ax.set_xlabel("Range (m)")
        self.ax.set_ylabel("SNR")
        self.ax.set_yscale("log")
        self.ax.set_xlim(0, 6000)
        self.ax.set_title(self.chart_title_var.get() or "SNR parallel (navy) vs perpendicular (orange)")
        self.ax.grid(True, alpha=0.3, which="both")
        if self.ax.get_legend_handles_labels()[0]:
            self.ax.legend(fontsize=8, loc="best")

    def save_png(self):
        out = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")])
        if out:
            self.fig.savefig(out, dpi=150, bbox_inches="tight")
            self._log(f"Saved PNG: {out}")

    def save_signal_set(self):
        """Batch-save the standard prototype figure set: for BOTH channels
        (parallel + perpendicular) x Analog raw / Photon raw / Gluing / NRB, as
        separate PNGs, for the currently-selected profile time(s)."""
        if not self._profiles_diag:
            messagebox.showinfo("No data", "Run the depolarization first."); return
        sel = self._selected_indices()
        if not sel:
            messagebox.showinfo("No selection", "Select a profile (time) on the left."); return
        folder = filedialog.askdirectory(title="Folder to save prototype figures")
        if not folder:
            return
        combos = [("Raw .dat", "Analog Raw"), ("Raw .dat", "Photon Raw"),
                  ("Processed", "Glue Overlay"), ("Processed", "NRB")]
        tlabel = self._ts_labels[sel[0]].replace(":", "").replace(" ", "_").replace("-", "") if sel else ""
        saved = (self.data_source.get(), self.signal_channel.get(), self.plot_mode.get())
        n = 0
        try:
            for ch in ("Parallel", "Perpendicular"):
                self.signal_channel.set(ch)
                for src, mode in combos:
                    self.data_source.set(src)
                    self._update_plot_mode_options()   # repoint the Plot menu for this source
                    self.plot_mode.set(mode)
                    self.refresh_plot()
                    tag = mode.replace(" ", "")
                    fp = Path(folder) / f"prototype_{ch}_{tag}_{tlabel}.png"
                    self.fig.savefig(fp, dpi=150, bbox_inches="tight")
                    n += 1
        except Exception as e:
            messagebox.showerror("Error", str(e))
        finally:
            self.data_source.set(saved[0]); self.signal_channel.set(saved[1])
            self._update_plot_mode_options(); self.plot_mode.set(saved[2])
            self.refresh_plot()
        self._log(f"Saved {n} prototype figures -> {folder}")
        messagebox.showinfo("Saved", f"Saved {n} prototype figures to:\n{folder}\n\n"
                            "(Glue Overlay is meaningful only if Step 3 was run with "
                            "'Skip glue' OFF.)")


# ═════════════════════════════════════════════════════════════════════════════
# Placeholder (no longer needed — all 4 steps migrated)
# ═════════════════════════════════════════════════════════════════════════════
# ═════════════════════════════════════════════════════════════════════════════
# Step 6 Page  –  Validation vs Mini-MPL  (case comparison)
# ═════════════════════════════════════════════════════════════════════════════
def _val_metric(result: dict, key: str) -> float:
    """One number out of a validation result's summary row, NaN when absent."""
    try:
        v = float(result["summary"].iloc[0][key])
    except Exception:
        return float("nan")
    return v


VALIDATION_PLOT_MODES = [
    "1 · Profile overlay",
    "2 · Relative difference (EARLINET)",
    "3 · Ratio vs range",
    "4 · Depolarization vs range",
    "5 · Summary table",
    "6 · Per-profile (RTI lines)",
    "7 · Layer height vs time",
]

# What each view shows and how to read it — shown under the view selector.
VALIDATION_VIEW_HELP = {
    "1": ("กราฟ 1 · เอาเส้น NRB ของเรามาวางทับ Mini-MPL ตามระยะ\n"
          "เส้นทึบ = prototype (หารค่าคงที่ k แล้วให้อยู่สเกลเดียวกับ MPL) · เส้นประ = Mini-MPL · "
          "สี = case\nอ่านยังไง: ยิ่งเส้นทึบกับเส้นประทับกันมาก = เครื่องเราเห็นบรรยากาศเหมือน MPL "
          "(ค่ามัธยฐานของทุก profile)"),
    "2": ("กราฟ 2 · ต่างจาก MPL กี่ % ในแต่ละระยะ  = (prototype/k − MPL) / MPL × 100\n"
          "แถบเขียว = ±10 % และ ±20 % (เกณฑ์ EARLINET) · เงาสี = ±1σ ระหว่าง profile\n"
          "อ่านยังไง: เส้นอยู่ในแถบเขียว = ผ่าน · เส้นเบี้ยวไปทางลบ/บวกเป็นช่วง = มีปัญหาเชิงระบบที่ระยะนั้น"),
    "3": ("กราฟ 3 · อัตราส่วน prototype / MPL ตามระยะ (หารด้วยค่ามัธยฐานของตัวเอง)\n"
          "เส้นประที่ 1.0 = รูปทรงเหมือนกันทุกระยะ · เงาสี = ช่วงควอไทล์ 25–75 %\n"
          "อ่านยังไง: เส้นแบนตรงที่ 1.0 = ต่างกันแค่ค่าคงที่ calibration · ลาดขึ้น/ลง = รูปทรงผิดที่ระยะนั้น"),
    "4": ("กราฟ 4 · depolarization ratio ตามระยะ (ค่ามัธยฐานของทุก profile)\n"
          "เส้นทึบ = δ ของเรา (cross/co) · เส้นประ = MPL ที่แปลงนิยามแล้ว δ = d/(1−d)\n"
          "อ่านยังไง: สองเส้นทับกัน = calibration δ ของเราถูก · ต้องผ่านข้อนี้ก่อนจะเชื่อ cloud screen และ S_a"),
    "5": ("กราฟ 5 · ตารางตัวเลขสรุปของแต่ละ case (ไม่มีแกน)\n"
          "Ratio CV / Rel diff RMS: ยิ่งต่ำยิ่งดี · Within 10/20 %: ยิ่งสูงยิ่งดี · "
          "Slope ใกล้ 1 และ r² ใกล้ 1 = ดี"),
    "6": ("กราฟ 6 · เทียบทีละเวลา แบบ RTI-lines ของ Step 5 (หนึ่งแถวต่อ case)\n"
          "แต่ละคอลัมน์ = 1 profile ที่เวลานั้น · เส้นฟ้า = prototype (หาร k แล้ว) · เส้นแดง = Mini-MPL · "
          "เงาเทา = ส่วนต่าง · ตัวเลขด้านบน = % ของ bin ที่อยู่ใน ±20 % (เขียว ≥80 · ส้ม 50–80 · แดง <50)\n"
          "อ่านยังไง: หาคอลัมน์ที่เส้นแยกกันหรือตัวเลขแดง = profile ที่ดึงค่าเฉลี่ยให้แย่ (เช่นมีเมฆหรือเวลาไม่ตรง) · "
          "ช่วงที่เส้นขาด = bin ที่ถูกตัดเพราะ SNR ไม่ผ่าน"),
    "7": ("กราฟ 7 · ความสูงของชั้นตามเวลา\n"
          "จุดทึบ = ของเรา · จุดกลวง = ข้อมูล MPL คำนวณด้วยวิธีเดียวกัน · กากบาทเทา = ค่า PBL ที่ MPL รายงานเอง · เส้นประ = ฐานเมฆที่ใช้ตัด\n"
          "อ่านยังไง: จุดทึบกับจุดกลวงควรอยู่ใกล้กัน (วัดได้ 210 m เมื่อ 15 ก.ย.) เพราะเป็นวิธีเดียวกันบนข้อมูลคนละเครื่อง · กากบาทเทามักอยู่สูงกว่ามาก เพราะ MPL นิยาม PBL คนละแบบ และตอนมีเมฆตัวตรวจของ MPL จะไปเกาะที่ชั้นเมฆ"),
}


# One colour per case slot, reused across every figure so a case keeps its
# identity when the plot mode changes.
_VAL_CASE_COLORS = ("#E8743B", "#1F4E79")
# One colour per individually selected profile (solid = prototype, dashed = MPL).
_VAL_PROFILE_COLORS = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e",
                       "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#7f7f7f")


class Step7Page(ctk.CTkFrame):
    """Compare one or two prototype cases against the Mini-MPL reference.

    The Mini-MPL is a temporary referee: the point of this page is to establish
    that the prototype reproduces a known-good instrument well enough to be
    trusted on its own, and to say which acquisition configuration does it
    better. Everything is computed on real range with the pre-trigger already
    removed, inside the boundary layer (default 150-5000 m: from full overlap up).
    """

    def __init__(self, master, app_state: AppState):
        super().__init__(master, fg_color="transparent")
        self.app_state = app_state

        # ── State: two case slots ───────────────────────────────────────────
        self.case1_label = tk.StringVar(value="Case 01")
        self.case1_proto = tk.StringVar(value="")
        self.case1_mpl = tk.StringVar(value="")
        self.case2_label = tk.StringVar(value="Case 02")
        self.case2_proto = tk.StringVar(value="")
        self.case2_mpl = tk.StringVar(value="")
        self.case2_enable = tk.BooleanVar(value=True)

        self.out_path = tk.StringVar(value="")
        self.rmin_m = tk.DoubleVar(value=NRB_MIN_RANGE_M)   # the profile start (full overlap)
        self.rmax_m = tk.DoubleVar(value=5000.0)
        self.snr_min = tk.DoubleVar(value=3.0)
        self.time_filter = tk.StringVar(value="night")
        self.match_tol_min = tk.DoubleVar(value=5.0)
        self.cloud_screen = tk.BooleanVar(value=True)   # compare below MPL cloud base only
        # Drop profiles whose raw data FAILED these Raw QC items (blank = keep all)
        self.rawqc_exclude = tk.StringVar(value="")
        # Profile filters: drop aborted short files; day/night from the signal.
        self.min_shots = tk.DoubleVar(value=1500.0)
        self.day_bg_mhz = tk.DoubleVar(value=10.0)
        self.day_glue_r2 = tk.DoubleVar(value=0.75)
        self.plot_mode = tk.StringVar(value=VALIDATION_PLOT_MODES[0])
        self.progress = tk.DoubleVar(value=0.0)

        self._results: List[dict] = []

        if not _HAS_VALIDATION:
            self._build_missing_view()
            return
        self._build_ui()

    # ── Backend missing fallback ───────────────────────────────────────────
    def _build_missing_view(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)
        card = Card(self, title="Backend missing", icon="⚠️")
        card.grid(row=0, column=0, sticky="nsew")
        ctk.CTkLabel(
            card.body,
            text="validation_engine.py was not found alongside this script.\n"
                 "Step 6 needs that module to compare a case against the Mini-MPL.",
            font=theme.F_BODY, text_color=theme.TEXT_SECONDARY, justify="left",
        ).pack(pady=20)

    # ── Layout ─────────────────────────────────────────────────────────────
    def _build_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        PageHeader(
            self,
            title="Step 7 · Validation vs Mini-MPL",
            subtitle="Case 01 vs Case 02 · EARLINET-style relative difference, ratio "
                     "constancy and regression · boundary layer only, real range",
            badge=("intercomparison", "navy"),
        ).grid(row=0, column=0, sticky="ew", pady=(0, 16))

        self.paned = tk.PanedWindow(
            self, orient="horizontal", bg=theme.APP_BG, sashrelief="flat",
            sashwidth=8, sashpad=0, bd=0, showhandle=False,
        )
        self.paned.grid(row=1, column=0, sticky="nsew")

        left_pane = tk.Frame(self.paned, bg=theme.APP_BG, bd=0, highlightthickness=0)
        left_pane.grid_columnconfigure(0, weight=1)
        left_pane.grid_rowconfigure(0, weight=1)
        self.paned.add(left_pane, minsize=380, width=620, stretch="always")

        left = ctk.CTkScrollableFrame(left_pane, fg_color="transparent")
        left.grid(row=0, column=0, sticky="nsew")
        left.grid_columnconfigure(0, weight=1)
        self._build_cases_card(left).grid(row=0, column=0, sticky="ew", pady=(0, 12), padx=(0, 10))
        self._build_settings_card(left).grid(row=1, column=0, sticky="ew", pady=(0, 12), padx=(0, 10))
        self._build_run_card(left).grid(row=2, column=0, sticky="ew", pady=(0, 12), padx=(0, 10))
        self._build_console_card(left).grid(row=3, column=0, sticky="nsew", padx=(0, 10))

        right_pane = tk.Frame(self.paned, bg=theme.APP_BG, bd=0, highlightthickness=0)
        right_pane.grid_columnconfigure(0, weight=1)
        right_pane.grid_rowconfigure(0, weight=1)
        self.paned.add(right_pane, minsize=380, stretch="always")

        right = ctk.CTkFrame(right_pane, fg_color="transparent")
        right.grid(row=0, column=0, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(0, weight=1)
        self._build_plot_card(right).grid(row=0, column=0, sticky="nsew")

        self._sync_from_state()

    @staticmethod
    def _subsection(parent, text: str) -> ctk.CTkLabel:
        return ctk.CTkLabel(parent, text=text.upper(), font=(theme.FONT_FAMILY, 10, "bold"),
                            text_color=theme.TEXT_MUTED, anchor="w")

    def _file_row(self, parent, row: int, label: str, var: tk.StringVar,
                  title: str, types, save: bool = False) -> None:
        """One 'label / entry / browse' row. ``save`` picks a Save-As dialog so a
        NEW filename can be typed; an Open dialog cannot create one."""
        f = ctk.CTkFrame(parent, fg_color="transparent")
        f.grid(row=row, column=0, sticky="ew", pady=(0, 4))
        f.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(f, text=label, font=theme.F_SMALL, width=112, anchor="w",
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=0, padx=(0, 8))
        ctk.CTkEntry(f, textvariable=var, **theme.input_style()).grid(
            row=0, column=1, sticky="ew", padx=(0, 8))
        ctk.CTkButton(
            f, text="…", width=36,
            command=lambda: (self._pick_save_into(var, title, types) if save
                             else self._pick_into(var, title, types)),
            **theme.secondary_button_style(height=34, font=theme.F_SMALL),
        ).grid(row=0, column=2)

    def _build_cases_card(self, parent) -> "Card":
        card = Card(parent, title="Cases to validate", icon="🧪")
        body = card.body
        body.grid_columnconfigure(0, weight=1)
        xls = [("Excel", "*.xlsx *.xls")]

        self._subsection(body, "Case 1").grid(row=0, column=0, sticky="ew", pady=(0, 4))
        nr = ctk.CTkFrame(body, fg_color="transparent")
        nr.grid(row=1, column=0, sticky="ew", pady=(0, 4))
        nr.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(nr, text="Label:", font=theme.F_SMALL, width=112, anchor="w",
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=0, padx=(0, 8))
        ctk.CTkEntry(nr, textvariable=self.case1_label, **theme.input_style()).grid(
            row=0, column=1, sticky="ew")
        self._file_row(body, 2, "Prototype:", self.case1_proto,
                       "Prototype NRB / depolarization workbook", xls)
        self._file_row(body, 3, "Mini-MPL:", self.case1_mpl,
                       "Step 1 MPL workbook", xls)

        self._subsection(body, "Case 2 (optional)").grid(row=4, column=0, sticky="ew", pady=(10, 4))
        cb = ctk.CTkFrame(body, fg_color="transparent")
        cb.grid(row=5, column=0, sticky="ew", pady=(0, 4))
        ctk.CTkCheckBox(
            cb, text="Compare a second case", variable=self.case2_enable,
            font=theme.F_SMALL, text_color=theme.TEXT_PRIMARY,
            fg_color=theme.ORANGE, hover_color=theme.ORANGE_HOVER,
            border_color=theme.BORDER, checkmark_color="#fff",
            corner_radius=4, border_width=2,
        ).pack(side="left")
        nr2 = ctk.CTkFrame(body, fg_color="transparent")
        nr2.grid(row=6, column=0, sticky="ew", pady=(0, 4))
        nr2.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(nr2, text="Label:", font=theme.F_SMALL, width=112, anchor="w",
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=0, padx=(0, 8))
        ctk.CTkEntry(nr2, textvariable=self.case2_label, **theme.input_style()).grid(
            row=0, column=1, sticky="ew")
        self._file_row(body, 7, "Prototype:", self.case2_proto,
                       "Prototype NRB / depolarization workbook", xls)
        self._file_row(body, 8, "Mini-MPL:", self.case2_mpl, "Step 1 MPL workbook", xls)

        self._subsection(body, "Output").grid(row=9, column=0, sticky="ew", pady=(10, 4))
        self._file_row(body, 10, "Workbook:", self.out_path,
                       "Save validation workbook", xls, save=True)
        ctk.CTkLabel(
            body,
            text="A prototype workbook needs an NRB_co (or 'NRB profile') sheet; the "
                 "MPL workbook is a Step 1 output. If the MPL workbook was built by "
                 "the extended Step 1 it also carries MPL_copol_snr, and the SNR mask "
                 "is then applied to BOTH instruments instead of ours alone.",
            font=theme.F_TINY, text_color=theme.TEXT_MUTED, anchor="w",
            wraplength=520, justify="left",
        ).grid(row=11, column=0, sticky="w", pady=(4, 0))
        return card

    def _build_settings_card(self, parent) -> "Card":
        card = Card(parent, title="Comparison window", icon="📏")
        body = card.body
        body.grid_columnconfigure(0, weight=1)

        f = ctk.CTkFrame(body, fg_color="transparent")
        f.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        for i in range(3):
            f.grid_columnconfigure(i, weight=1)
        FieldRow(f, "R min (m)", self.rmin_m).grid(row=0, column=0, sticky="ew", padx=(0, 6))
        FieldRow(f, "R max (m)", self.rmax_m).grid(row=0, column=1, sticky="ew", padx=3)
        FieldRow(f, "min SNR", self.snr_min).grid(row=0, column=2, sticky="ew", padx=(6, 0))

        g = ctk.CTkFrame(body, fg_color="transparent")
        g.grid(row=1, column=0, sticky="ew", pady=(4, 4))
        g.grid_columnconfigure(2, weight=1)
        ctk.CTkLabel(g, text="Profiles:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=0, padx=(0, 8))
        ctk.CTkOptionMenu(
            g, variable=self.time_filter, values=["night", "day", "all"],
            fg_color=theme.CARD_BG, button_color=theme.CARD_BG,
            button_hover_color=theme.CREAM_SOFT, text_color=theme.TEXT_PRIMARY,
            dropdown_fg_color=theme.CARD_BG, dropdown_text_color=theme.TEXT_PRIMARY,
            dropdown_hover_color=theme.CREAM, corner_radius=theme.RADIUS_INPUT,
            height=32, font=theme.F_BODY, width=120,
        ).grid(row=0, column=1, sticky="w")
        ctk.CTkLabel(g, text="match tol (min):", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).grid(row=0, column=2, sticky="e", padx=(12, 8))
        ctk.CTkEntry(g, textvariable=self.match_tol_min, width=70,
                     **theme.input_style()).grid(row=0, column=3, sticky="w")

        h = ctk.CTkFrame(body, fg_color="transparent")
        h.grid(row=2, column=0, sticky="ew", pady=(4, 4))
        for i in range(3):
            h.grid_columnconfigure(i, weight=1)
        FieldRow(h, "min shots", self.min_shots).grid(row=0, column=0, sticky="ew", padx=(0, 6))
        FieldRow(h, "day if BG >= (MHz)", self.day_bg_mhz).grid(row=0, column=1, sticky="ew", padx=3)
        FieldRow(h, "or glue r² <", self.day_glue_r2).grid(row=0, column=2, sticky="ew", padx=(6, 0))

        ctk.CTkLabel(
            body,
            text="Range is REAL range with the pre-trigger already removed, so the same "
                 "window means the same altitude at 3.75 m and at 30 m. Profiles with fewer "
                 "than 'min shots' are aborted acquisitions and are dropped. Day/night is "
                 "decided from the signal: DAY when the background is at or above the BG "
                 "threshold, or when the analog/photon glue fit has r² below the limit "
                 "(the clock is used only if the workbook has no QC sheet). Each prototype "
                 "profile is paired with the nearest MPL profile in time. The console lists "
                 "every dropped file and the day/night reason for each profile.",
            font=theme.F_TINY, text_color=theme.TEXT_MUTED, anchor="w",
            wraplength=520, justify="left",
        ).grid(row=3, column=0, sticky="w", pady=(4, 0))
        ctk.CTkCheckBox(
            body, text="Cloud screen: compare only below the lowest MPL cloud base − 150 m",
            variable=self.cloud_screen, font=theme.F_SMALL,
        ).grid(row=4, column=0, sticky="w", pady=(6, 0))
        ctk.CTkLabel(
            body,
            text="Inside a cloud the two receivers are not comparable (analog clipping, photon "
                 "pile-up, field-of-view dependent multiple scattering) and above it the signal "
                 "is attenuated and the analog is still recovering, so those bins would score "
                 "the cloud, not the instrument. MPL clouds within ±5 min of the profile count."
                 "EARLINET intercomparisons likewise exclude thick clouds (Wandinger et al. 2016). "
                 "Untick to score the full window. Needs the MPL_clouds sheet from Step 1.",
            font=theme.F_TINY, text_color=theme.TEXT_MUTED, anchor="w",
            wraplength=520, justify="left",
        ).grid(row=5, column=0, sticky="w", pady=(2, 0))
        rq_row = ctk.CTkFrame(body, fg_color="transparent")
        rq_row.grid(row=6, column=0, sticky="ew", pady=(10, 0))
        ctk.CTkLabel(rq_row, text="Drop profiles failing Raw QC:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).pack(side="left")
        ctk.CTkEntry(rq_row, textvariable=self.rawqc_exclude, width=180,
                     **theme.input_style()).pack(side="left", padx=(8, 0))
        ctk.CTkLabel(
            body,
            text="Raw QC verdict columns, comma separated (p = parallel, s = perpendicular): A1 A2 "
                 "B1p B1s B1cp B1cs B3p B3s C1p C1s C2p C2s D1p D1s D2p D2s E1 E2 F1 G1, or NRB / DELTA = the profiles Raw QC judged unusable "
                 "for that product - e.g. 'DELTA' or 'E2, C2p'. "
                 "A profile is dropped when any listed item is FAIL. Needs a Step 3 workbook made "
                 "with 'Attach Raw QC verdicts'. Blank = keep all.",
            font=theme.F_TINY, text_color=theme.TEXT_MUTED, anchor="w",
            wraplength=520, justify="left",
        ).grid(row=7, column=0, sticky="w", pady=(2, 0))
        return card

    def _build_run_card(self, parent) -> "Card":
        card = Card(parent)
        body = card.body
        body.grid_columnconfigure(1, weight=1)
        self.run_btn = ctk.CTkButton(
            body, text="▶  Run Validation", command=self.run,
            **theme.primary_button_style(), width=200)
        self.run_btn.grid(row=0, column=0, sticky="w")
        self.pb = ctk.CTkProgressBar(
            body, variable=self.progress, progress_color=theme.ORANGE,
            fg_color=theme.LIGHT_GRAY, height=8, corner_radius=4)
        self.pb.set(0)
        self.pb.grid(row=0, column=1, sticky="ew", padx=(16, 12))
        self.status = StatusBar(body)
        self.status.grid(row=1, column=0, columnspan=2, sticky="w", pady=(8, 0))
        return card

    def _build_console_card(self, parent) -> "ConsoleLog":
        self.console = ConsoleLog(parent)
        return self.console

    def _build_plot_card(self, parent) -> "Card":
        card = Card(parent, title="Validation result", icon="📈")
        body = card.body
        body.grid_columnconfigure(0, weight=1)
        body.grid_rowconfigure(1, weight=1)

        ctrl = ctk.CTkFrame(body, fg_color="transparent")
        ctrl.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        ctk.CTkLabel(ctrl, text="View:", font=theme.F_SMALL,
                     text_color=theme.TEXT_SECONDARY).pack(side="left")
        ctk.CTkOptionMenu(
            ctrl, variable=self.plot_mode, values=VALIDATION_PLOT_MODES,
            command=lambda _v: self.refresh_plot(),
            fg_color=theme.CARD_BG, button_color=theme.CARD_BG,
            button_hover_color=theme.CREAM_SOFT, text_color=theme.TEXT_PRIMARY,
            dropdown_fg_color=theme.CARD_BG, dropdown_text_color=theme.TEXT_PRIMARY,
            dropdown_hover_color=theme.CREAM, corner_radius=theme.RADIUS_INPUT,
            height=32, font=theme.F_BODY, width=250,
        ).pack(side="left", padx=(6, 12))
        ctk.CTkButton(ctrl, text="Save PNG", command=self.save_png,
                      **theme.ghost_button_style(width=90, height=32)).pack(side="left")

        self._view_help = ctk.CTkLabel(
            body, text="", font=theme.F_SMALL, text_color=theme.TEXT_SECONDARY,
            anchor="w", justify="left", wraplength=760)
        self._view_help.grid(row=1, column=0, sticky="ew", pady=(0, 6))

        # Profile-time selector, like Step 5: nothing selected = the median of
        # every matched profile; select times to see those profiles one by one.
        sel_row = ctk.CTkFrame(body, fg_color="transparent")
        sel_row.grid(row=2, column=0, sticky="ew", pady=(0, 6))
        sel_row.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(sel_row, text="Profile time (none selected = median of all matched profiles):",
                     font=theme.F_SMALL, text_color=theme.TEXT_SECONDARY,
                     anchor="w").grid(row=0, column=0, sticky="w")
        list_wrap = ctk.CTkFrame(sel_row, fg_color=theme.CREAM_SOFT,
                                 corner_radius=theme.RADIUS_INPUT, border_width=1,
                                 border_color=theme.BORDER, height=110)
        list_wrap.grid(row=1, column=0, sticky="ew", pady=(2, 0))
        list_wrap.grid_columnconfigure(0, weight=1)
        list_wrap.grid_rowconfigure(0, weight=1)
        list_wrap.grid_propagate(False)
        self.time_list = tk.Listbox(
            list_wrap, selectmode="extended", exportselection=False, height=5,
            bg=theme.CREAM_SOFT, fg=theme.TEXT_PRIMARY,
            selectbackground=theme.ORANGE_SOFT, selectforeground=theme.ORANGE,
            relief="flat", borderwidth=0, highlightthickness=0, font=(theme.FONT_FAMILY, 11),
        )
        self.time_list.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        self.time_list.bind("<<ListboxSelect>>", lambda _e: self.refresh_plot())
        btns = ctk.CTkFrame(list_wrap, fg_color="transparent")
        btns.grid(row=0, column=1, sticky="ns", padx=(0, 8), pady=8)
        ctk.CTkButton(btns, text="Select All",
                      command=lambda: (self.time_list.selection_set(0, "end"), self.refresh_plot()),
                      **theme.ghost_button_style(width=90, height=28)).pack(pady=(0, 4))
        ctk.CTkButton(btns, text="Median",
                      command=lambda: (self.time_list.selection_clear(0, "end"), self.refresh_plot()),
                      **theme.ghost_button_style(width=90, height=28)).pack()
        self._time_keys = []

        body.grid_rowconfigure(1, weight=0)
        body.grid_rowconfigure(2, weight=0)
        body.grid_rowconfigure(3, weight=1)

        wrap = ctk.CTkFrame(body, fg_color=theme.CARD_BG, corner_radius=theme.RADIUS_INPUT,
                            border_width=1, border_color=theme.BORDER)
        wrap.grid(row=3, column=0, sticky="nsew")
        wrap.grid_columnconfigure(0, weight=1)
        wrap.grid_rowconfigure(0, weight=1)
        self.fig = plt.Figure(figsize=(7, 5.6), dpi=100, facecolor=theme.CARD_BG)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_title("No data — run the validation first")
        self.ax.grid(True, alpha=0.3)
        self.canvas = FigureCanvasTkAgg(self.fig, master=wrap)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew", padx=4, pady=4)
        self._update_view_help()
        return card

    def _update_view_help(self):
        key = self.plot_mode.get().strip()[:1]
        mode = ("แสดง profile ที่เลือก" if getattr(self, "time_list", None) is not None
                and self.time_list.curselection() else "แสดงค่ามัธยฐานของทุก profile (เลือกเวลาในรายการเพื่อดูแยก)")
        self._view_help.configure(text=VALIDATION_VIEW_HELP.get(key, "") + f"\n▶ {mode}")

    def _populate_times(self):
        """Fill the time list with every matched profile of every case."""
        self._time_keys = []
        self.time_list.delete(0, "end")
        multi = len(self._results) > 1
        for ci, res in enumerate(self._results):
            pp = res["per_profile"]
            for _, row in pp.sort_values("Time").iterrows():
                t = pd.Timestamp(row["Time"])
                name = t.strftime("%H:%M")
                w20 = row.get("within_20pct", np.nan)
                dn = row.get("day_night", "")
                tail = f"  ±20 %: {w20:.0f}" if np.isfinite(w20) else "  (no valid bins)"
                text = (f"{res['label']} · " if multi else "") + f"{name}  {dn}{tail}"
                self._time_keys.append((ci, name, t))
                self.time_list.insert("end", text)

    def _selected(self):
        """[(case index, HH:MM column, Timestamp)] for the selected list rows."""
        if not getattr(self, "_time_keys", None):
            return []
        return [self._time_keys[i] for i in self.time_list.curselection() if i < len(self._time_keys)]

    def _sel_label(self, ci, name):
        return (f"{self._results[ci]['label']} {name}" if len(self._results) > 1 else name)

    # ── Helpers ────────────────────────────────────────────────────────────
    def _log(self, msg):
        self.console.log(msg)

    def _safe(self, fn, *a, **kw):
        self.after(0, lambda: fn(*a, **kw))

    def _safe_log(self, msg):
        self._safe(self._log, msg)

    def _pick_into(self, var, title, filetypes):
        p = filedialog.askopenfilename(title=title, filetypes=filetypes + [("All", "*.*")])
        if p:
            var.set(p)

    def _pick_save_into(self, var, title, filetypes):
        """Save-As dialog, seeded with whatever is already in the field."""
        cur = Path(var.get().strip()) if var.get().strip() else None
        kw = {}
        if cur is not None:
            if cur.parent and str(cur.parent) not in (".", ""):
                kw["initialdir"] = str(cur.parent)
            if cur.name:
                kw["initialfile"] = cur.name
        p = filedialog.asksaveasfilename(
            title=title, defaultextension=".xlsx",
            filetypes=filetypes + [("All", "*.*")], **kw)
        if p:
            var.set(p)

    def _resolve_out_path(self, typed: str, beside: str) -> Path:
        """Turn whatever is in the Workbook field into a usable path.

        A bare name like '2026-09-09-vs-08' is the natural thing to type, so add
        the .xlsx suffix and drop the file next to the Case 1 prototype rather
        than in whatever the process working directory happens to be.
        """
        out = Path(typed.strip())
        if not out.suffix:
            out = out.with_suffix(".xlsx")
        if not out.is_absolute() and str(out.parent) in (".", ""):
            out = Path(beside).parent / out.name
        return out

    def _sync_from_state(self):
        """Pre-fill Case 1 from whatever the session has already produced."""
        if not self.case1_proto.get().strip():
            src = self.app_state.depol_output or self.app_state.step2_output
            if src:
                self.case1_proto.set(src)
        if not self.case1_mpl.get().strip() and getattr(self.app_state, "step1_output", ""):
            self.case1_mpl.set(self.app_state.step1_output)
        if not self.out_path.get().strip() and self.case1_proto.get().strip():
            p = Path(self.case1_proto.get().strip())
            self.out_path.set(str(p.with_name("Validation-" + p.stem + ".xlsx")))

    # ── Run ────────────────────────────────────────────────────────────────
    def run(self):
        slots = [(self.case1_label.get().strip() or "Case 01",
                  self.case1_proto.get().strip(), self.case1_mpl.get().strip())]
        if bool(self.case2_enable.get()) and self.case2_proto.get().strip():
            slots.append((self.case2_label.get().strip() or "Case 02",
                          self.case2_proto.get().strip(), self.case2_mpl.get().strip()))

        for label, proto, mpl in slots:
            if not proto or not Path(proto).exists():
                messagebox.showerror("Missing file",
                                     f"{label}: prototype workbook not found."); return
            if not mpl or not Path(mpl).exists():
                messagebox.showerror("Missing file",
                                     f"{label}: Mini-MPL workbook not found."); return

        typed = self.out_path.get().strip()
        if typed:
            out = str(self._resolve_out_path(typed, slots[0][1]))
        else:
            p = Path(slots[0][1])
            out = str(p.with_name("Validation-" + p.stem + ".xlsx"))
        self.out_path.set(out)

        try:
            params = dict(
                rmin_m=float(self.rmin_m.get()), rmax_m=float(self.rmax_m.get()),
                snr_min=float(self.snr_min.get()),
                time_filter=self.time_filter.get().strip().lower(),
                match_tolerance_min=float(self.match_tol_min.get()),
                min_shots=float(self.min_shots.get()),
                day_bg_threshold_mhz=float(self.day_bg_mhz.get()),
                day_glue_r2_min=float(self.day_glue_r2.get()),
                cloud_screen=bool(self.cloud_screen.get()),
                rawqc_exclude=[x for x in self.rawqc_exclude.get().replace(",", " ").split() if x],
            )
        except Exception as e:
            messagebox.showerror("Invalid parameter", str(e)); return

        self.run_btn.configure(state="disabled")
        self.progress.set(0.0); self.pb.set(0.0)
        self.status.set("Running…", "running")
        self._log("=== START Validation ===")
        self._log(f"window {params['rmin_m']:.0f}-{params['rmax_m']:.0f} m (real range) · "
                  f"SNR >= {params['snr_min']:g} · {params['time_filter']} profiles")

        def worker():
            try:
                results = []
                for i, (label, proto, mpl) in enumerate(slots, 1):
                    self._safe_log(f"--- {label} ---")
                    results.append(_val_run(proto, mpl, case_label=label,
                                            logger=self._safe_log, **params))
                    self._safe(self.progress.set, 100.0 * i / len(slots))
                    self._safe(self.pb.set, i / len(slots))
                _val_write(results, Path(out))
                self._results = results
                self._safe(self._populate_times)
                self._safe(self._log, f"[OK] Saved: {Path(out).resolve()}")
                self._safe(self._log_verdict, results)
                self._safe(self.status.set, "Done", "ok")
                self._safe(self.refresh_plot)
                self._safe(messagebox.showinfo, "Validation Complete", f"Saved:\n{out}")
            except Exception as e:
                self._safe(self._log, f"[FAILED] {e}")
                self._safe(self.status.set, "Failed", "error")
                self._safe(messagebox.showerror, "Failed", str(e))
            finally:
                self._safe(self.run_btn.configure, state="normal")
                self._safe(self._log, "=== END ===")

        threading.Thread(target=worker, daemon=True).start()

    def _log_verdict(self, results):
        """Say which case agrees better, and on what evidence."""
        if len(results) < 2:
            return
        best = min(results, key=lambda r: _val_metric(r, "Ratio CV % (median)"))
        self._log("")
        for r in results:
            self._log(
                f"{r['label']}: ratio CV {_val_metric(r, 'Ratio CV % (median)'):.1f}% · "
                f"within 20% on {_val_metric(r, 'Within 20% (median)'):.0f}% of bins · "
                f"r2 {_val_metric(r, 'Regression r2 (median)'):.2f}")
        self._log(f">> {best['label']} reproduces the Mini-MPL profile shape more "
                  f"closely in this window.")

    # ── Plot ───────────────────────────────────────────────────────────────
    def refresh_plot(self):
        self._update_view_help()
        self.fig.clear()
        self.ax = self.fig.add_subplot(111)
        if not self._results:
            self.ax.set_title("No data — run the validation first")
            self.ax.grid(True, alpha=0.3)
            self.canvas.draw_idle()
            return
        key = self.plot_mode.get().strip()[:1]
        try:
            {"1": self._plot_overlay, "2": self._plot_reldiff, "3": self._plot_ratio,
             "4": self._plot_depol, "6": self._plot_rti_lines,
             "7": self._plot_layer_height}.get(key, self._plot_summary)()
        except Exception as e:
            self.ax.clear()
            self.ax.text(0.5, 0.5, f"Plot failed:\n{e}", ha="center", va="center",
                         transform=self.ax.transAxes, fontsize=9)
        self.fig.tight_layout()
        self.canvas.draw_idle()

    # Every range-resolved view shares X = Range [km] over the comparison window.
    def _range_axis(self, ax):
        first = self._results[0]["summary"].iloc[0]
        try:
            lo, hi = (float(v) / 1000.0 for v in str(first["Window (m)"]).split("-"))
            ax.set_xlim(lo, hi)
        except Exception:
            pass
        ax.set_xlabel("Range [km]")
        ax.grid(True, alpha=0.3)

    @staticmethod
    def _across_profiles(df, fn):
        """Apply a nan-aware reducer across the time columns of a Range x time frame."""
        x = df["Range(m)"].to_numpy(float) / 1000.0
        block = df.drop(columns=["Range(m)"]).to_numpy(float)
        if block.ndim != 2 or block.shape[1] == 0:
            return x, np.full(x.shape, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return x, fn(block)

    def _col(self, df, name):
        if df is None or name not in getattr(df, "columns", []):
            return None
        return pd.to_numeric(df[name], errors="coerce").to_numpy(float)

    def _plot_overlay(self):
        ax = self.ax
        sel = self._selected()
        if sel:
            drew = False
            for j, (ci, name, _t) in enumerate(sel):
                res = self._results[ci]
                c = _VAL_PROFILE_COLORS[j % len(_VAL_PROFILE_COLORS)]
                x = res["proto_scaled"]["Range(m)"].to_numpy(float) / 1000.0
                yp, ym = self._col(res["proto_scaled"], name), self._col(res["mpl_nrb"], name)
                lab = self._sel_label(ci, name)
                if ym is not None and np.isfinite(ym).any():
                    ax.plot(x, np.where(ym > 0, ym, np.nan), color=c, lw=1.4, ls="--", label=f"{lab} MPL")
                    drew = True
                if yp is not None and np.isfinite(yp).any():
                    ax.plot(x, np.where(yp > 0, yp, np.nan), color=c, lw=1.6, label=f"{lab} prototype")
                    drew = True
            if drew:
                ax.set_yscale("log")
            ax.set_ylabel("NRB (Mini-MPL scale)")
            ax.set_title("Profile overlay — selected profiles\nprototype ÷ k (solid) vs Mini-MPL (dashed)",
                         fontsize=10)
            self._range_axis(ax)
            ax.legend(fontsize=7, ncol=2)
            return
        drew = False
        for i, res in enumerate(self._results):
            c = _VAL_CASE_COLORS[i % len(_VAL_CASE_COLORS)]
            x, p_med = self._across_profiles(res["proto_scaled"], lambda b: np.nanmedian(b, axis=1))
            _, m_med = self._across_profiles(res["mpl_nrb"], lambda b: np.nanmedian(b, axis=1))
            ok_p = np.isfinite(p_med) & (p_med > 0)
            ok_m = np.isfinite(m_med) & (m_med > 0)
            if ok_m.any():
                ax.plot(x[ok_m], m_med[ok_m], color=c, lw=1.6, ls="--",
                        label=f"{res['label']} — Mini-MPL")
                drew = True
            if ok_p.any():
                ax.plot(x[ok_p], p_med[ok_p], color=c, lw=1.8,
                        label=f"{res['label']} — prototype ÷ k")
                drew = True
        if drew:
            ax.set_yscale("log")
        ax.set_ylabel("NRB (Mini-MPL scale)")
        ax.set_title("Profile overlay — prototype (solid) vs Mini-MPL (dashed)\n"
                     "median of all matched profiles", fontsize=10)
        self._range_axis(ax)
        ax.legend(fontsize=8)

    def _plot_reldiff(self):
        """EARLINET-style relative difference, drawn against range."""
        ax = self.ax
        for band, alpha in ((20.0, 0.08), (10.0, 0.12)):
            ax.axhspan(-band, band, color="#7FB069", alpha=alpha, zorder=0)
        ax.axhline(0, color=theme.TEXT_MUTED, lw=1, ls="--", zorder=1)
        sel = self._selected()
        if sel:
            for j, (ci, name, _t) in enumerate(sel):
                res = self._results[ci]
                y = self._col(res["reldiff"], name)
                if y is None:
                    continue
                x = res["reldiff"]["Range(m)"].to_numpy(float) / 1000.0
                ax.plot(x, y, color=_VAL_PROFILE_COLORS[j % len(_VAL_PROFILE_COLORS)], lw=1.4,
                        label=self._sel_label(ci, name), zorder=3)
            ax.set_ylabel("(prototype − MPL) / MPL  [%]")
            ax.set_title("Relative difference vs range — selected profiles\n"
                         "green bands = ±10 % and ±20 %", fontsize=10)
            ax.set_ylim(-120, 120)
            self._range_axis(ax)
            ax.legend(fontsize=8, ncol=2)
            return
        for i, res in enumerate(self._results):
            c = _VAL_CASE_COLORS[i % len(_VAL_CASE_COLORS)]
            st = res["reldiff_stats"]
            st = st[st["n_profiles"] > 0]
            if st.empty:
                continue
            x = st["Range(m)"].to_numpy(float) / 1000.0
            m = st["median_pct"].to_numpy(float)
            sd = st["std_pct"].to_numpy(float)
            ax.fill_between(x, m - sd, m + sd, color=c, alpha=0.15, zorder=2)
            ax.plot(x, m, color=c, lw=1.8, label=res["label"], zorder=3)
        ax.set_ylabel("(prototype − MPL) / MPL  [%]")
        ax.set_title("Relative difference vs range\n"
                     "green bands = ±10 % and ±20 % · shaded = ±1σ across profiles",
                     fontsize=10)
        ax.set_ylim(-120, 120)
        self._range_axis(ax)
        ax.legend(fontsize=9)

    def _plot_ratio(self):
        """Ratio normalised to its own median, drawn against range."""
        ax = self.ax
        ax.axhline(1.0, color=theme.TEXT_MUTED, lw=1, ls="--", zorder=1)
        sel = self._selected()
        if sel:
            for j, (ci, name, _t) in enumerate(sel):
                res = self._results[ci]
                y = self._col(res["ratio"], name)
                if y is None:
                    continue
                x = res["ratio"]["Range(m)"].to_numpy(float) / 1000.0
                ax.plot(x, y, color=_VAL_PROFILE_COLORS[j % len(_VAL_PROFILE_COLORS)], lw=1.4,
                        label=self._sel_label(ci, name), zorder=3)
            ax.set_ylabel("prototype / MPL  (÷ its own median)")
            ax.set_title("Ratio vs range — selected profiles\nflat at 1.0 means identical profile shape",
                         fontsize=10)
            ax.set_ylim(0, 2.5)
            self._range_axis(ax)
            ax.legend(fontsize=8, ncol=2)
            return
        for i, res in enumerate(self._results):
            c = _VAL_CASE_COLORS[i % len(_VAL_CASE_COLORS)]
            x, med = self._across_profiles(res["ratio"], lambda b: np.nanmedian(b, axis=1))
            _, lo = self._across_profiles(res["ratio"], lambda b: np.nanpercentile(b, 25, axis=1))
            _, hi = self._across_profiles(res["ratio"], lambda b: np.nanpercentile(b, 75, axis=1))
            if not np.isfinite(med).any():
                continue
            ax.fill_between(x, lo, hi, color=c, alpha=0.15, zorder=2)
            ax.plot(x, med, color=c, lw=1.8, label=res["label"], zorder=3)
        ax.set_ylabel("prototype / MPL  (÷ its own median)")
        ax.set_title("Ratio vs range — flat at 1.0 means identical profile shape\n"
                     "shaded = inter-quartile range across profiles", fontsize=10)
        ax.set_ylim(0, 2.5)
        self._range_axis(ax)
        ax.legend(fontsize=9)

    def _plot_rti_lines(self):
        """Every matched profile as its own column, like Step 5's RTI-lines view.

        One row per case. Each profile pair is scaled by that profile's Mini-MPL
        maximum inside the window, so a column's width means "as strong as MPL's
        peak" in every profile and columns never overlap. The number above each
        column is the share of its bins within +/-20 % of the Mini-MPL.
        """
        import matplotlib.dates as mdates
        from matplotlib.lines import Line2D
        TEAL, RED = "#2b8ca6", "#e24a3b"
        self.fig.clear()
        n = len(self._results)
        axes = [self.fig.add_subplot(n, 1, i + 1) for i in range(n)]
        self.ax = axes[0]
        first = self._results[0]["summary"].iloc[0]
        try:
            y0, y1 = (float(v) for v in str(first["Window (m)"]).split("-"))
        except Exception:
            y0, y1 = NRB_MIN_RANGE_M, 5000.0

        sel_keys = {(ci, name) for ci, name, _t in self._selected()}
        for ci_ax, (ax, res) in enumerate(zip(axes, self._results)):
            ps, mn, pp = res["proto_scaled"], res["mpl_nrb"], res["per_profile"]
            r = ps["Range(m)"].to_numpy(float)
            win = (r >= y0) & (r <= y1)
            times = [pd.Timestamp(t) for t in pp["Time"]]
            if not times:
                ax.text(0.5, 0.5, "no matched profiles", ha="center", va="center",
                        transform=ax.transAxes)
                continue
            xnum = np.array([mdates.date2num(t.to_pydatetime()) for t in times], float)
            order = np.argsort(xnum)
            gap = float(np.median(np.diff(np.sort(xnum)))) if xnum.size >= 2 else 30.0 / 1440.0
            xscale = gap * 0.8
            drawn = []
            for i in order:
                name = times[i].strftime("%H:%M")
                if name not in ps.columns or name not in mn.columns:
                    continue
                yp = pd.to_numeric(ps[name], errors="coerce").to_numpy(float)
                ym = pd.to_numeric(mn[name], errors="coerce").to_numpy(float)
                ref = np.nanmax(np.where(win, ym, np.nan)) if np.isfinite(ym[win]).any() else np.nan
                if not np.isfinite(ref) or ref <= 0:
                    continue
                x0 = xnum[i]
                # Keep NaN where a bin was masked so lines and fills break there
                # instead of bridging the gap with a straight segment.
                ap = np.where(win, np.clip(yp / ref, 0.0, 1.3), np.nan)
                am = np.where(win, np.clip(ym / ref, 0.0, 1.3), np.nan)
                mp, mm = np.isfinite(ap), np.isfinite(am)
                if not (mp.any() or mm.any()):
                    continue
                drawn.append(i)
                fade = bool(sel_keys) and (ci_ax, name) not in sel_keys
                lw_ = 0.5 if fade else 0.8
                a_ = 0.25 if fade else 1.0
                ax.axvline(x0, color="#c9ced6", lw=0.5, zorder=1)
                ax.fill_betweenx(r, x0 + xscale * np.nan_to_num(am), x0 + xscale * np.nan_to_num(ap),
                                 where=mp & mm, color="#8a8f98", alpha=0.30, lw=0, zorder=2)
                ax.fill_betweenx(r, x0, x0 + xscale * np.nan_to_num(am), where=mm,
                                 color=RED, alpha=0.10, lw=0, zorder=2)
                ax.plot(x0 + xscale * am, r, color=RED, lw=lw_, alpha=a_, zorder=4)
                ax.fill_betweenx(r, x0, x0 + xscale * np.nan_to_num(ap), where=mp,
                                 color=TEAL, alpha=0.10, lw=0, zorder=3)
                ax.plot(x0 + xscale * ap, r, color=TEAL, lw=lw_, alpha=a_, zorder=5)
                w20 = float(pp["within_20pct"].iloc[i]) if "within_20pct" in pp else np.nan
                if np.isfinite(w20):
                    col = "#3a9a4a" if w20 >= 80 else ("#e08a1e" if w20 >= 50 else "#d23b2e")
                    ax.text(x0 + xscale * 0.4, y1, f"{w20:.0f}", ha="center", va="bottom",
                            fontsize=7, color=col, fontweight="bold", clip_on=False)
            xs = xnum[drawn] if drawn else xnum
            ax.set_xlim(xs.min() - gap * 0.5, xs.max() + xscale + gap * 0.5)
            ax.set_ylim(y0, y1)
            # Tick only the profiles that had bins to draw; the rest were masked out.
            ax.set_xticks(xnum[drawn])
            ax.set_xticklabels([times[i].strftime("%H:%M") for i in drawn], rotation=30,
                               ha="right", fontsize=8)
            skipped = len(order) - len(drawn)
            if skipped:
                ax.text(1.0, -0.16, f"{skipped} matched profile(s) had no bins passing the SNR mask",
                        transform=ax.transAxes, ha="right", va="top", fontsize=7, color=theme.TEXT_MUTED)
            ax.set_ylabel("Range [m]")
            ax.set_title(f"{res['label']} — each matched profile (prototype ÷ k vs Mini-MPL)",
                         fontsize=10, pad=14)
            ax.grid(True, axis="y", alpha=0.20)
        axes[-1].set_xlabel("Time (local)")
        leg = axes[0].legend([Line2D([0], [0], color=TEAL, lw=1.4), Line2D([0], [0], color=RED, lw=1.4)],
                             ["Prototype ÷ k", "Mini-MPL"], loc="upper left", framealpha=0.95, fontsize=8)
        leg.set_zorder(20)

    def _plot_depol(self):
        ax = self.ax
        drew = False
        sel = self._selected()
        if sel:
            for j, (ci, name, _t) in enumerate(sel):
                res = self._results[ci]
                c = _VAL_PROFILE_COLORS[j % len(_VAL_PROFILE_COLORS)]
                lab = self._sel_label(ci, name)
                dp, dm = res.get("depol_proto"), res.get("depol_mpl")
                yp, ym = self._col(dp, name), self._col(dm, name)
                x = (dm if dm is not None else dp)["Range(m)"].to_numpy(float) / 1000.0 \
                    if (dm is not None or dp is not None) else None
                if ym is not None and np.isfinite(ym).any():
                    ax.plot(x, ym, color=c, lw=1.4, ls="--", label=f"{lab} MPL")
                    drew = True
                if yp is not None and np.isfinite(yp).any():
                    ax.plot(x, yp, color=c, lw=1.6, label=f"{lab} prototype")
                    drew = True
            if drew:
                ax.set_ylabel("Volume depolarization ratio δ")
                ax.set_title("Depolarization vs range — selected profiles\n"
                             "prototype (solid) vs Mini-MPL converted δ = d/(1−d) (dashed)", fontsize=10)
                ax.set_ylim(bottom=0)
                self._range_axis(ax)
                ax.legend(fontsize=7, ncol=2)
                return
        for i, res in enumerate(self._results):
            c = _VAL_CASE_COLORS[i % len(_VAL_CASE_COLORS)]
            dp, dm = res.get("depol_proto"), res.get("depol_mpl")
            if dp is None or dm is None or dp.shape[1] < 2:
                continue
            x, p_med = self._across_profiles(dp, lambda b: np.nanmedian(b, axis=1))
            _, m_med = self._across_profiles(dm, lambda b: np.nanmedian(b, axis=1))
            if np.isfinite(m_med).any():
                ax.plot(x, m_med, color=c, lw=1.6, ls="--", label=f"{res['label']} — Mini-MPL")
                drew = True
            if np.isfinite(p_med).any():
                ax.plot(x, p_med, color=c, lw=1.8, label=f"{res['label']} — prototype δ_v")
                drew = True
        if not drew:
            ax.text(0.5, 0.5,
                    "No depolarization comparison available.\n"
                    "The prototype workbook needs a Depol_delta_v sheet and the\n"
                    "MPL workbook an MPL_depol sheet.",
                    ha="center", va="center", transform=ax.transAxes, fontsize=10,
                    color=theme.TEXT_MUTED)
            ax.set_axis_off()
            return
        ax.set_ylabel("Volume depolarization ratio δ")
        ax.set_title("Depolarization vs range — prototype (solid) vs Mini-MPL (dashed)\n"
                     "MPL converted to the same definition: δ = d / (1 − d)", fontsize=10)
        ax.set_ylim(bottom=0)
        self._range_axis(ax)
        ax.legend(fontsize=8)

    def _plot_layer_height(self):
        """Mixing-layer top over time: our method on both datasets, plus MPL's own PBL.

        Keeping the three apart is the point — the same method on the two datasets
        answers "do we measure the same layer?", while the Mini-MPL's own PBL is a
        different quantity (on a cloudy night its detector sits on the cloud).
        """
        ax = self.ax
        drew = False
        for i, res in enumerate(self._results):
            per = res.get("per_profile")
            if per is None or not len(per) or "layer_ours_m" not in per.columns:
                continue
            d = per[per["n_bins"] >= 10] if "n_bins" in per.columns else per
            if not len(d):
                continue
            t = pd.to_datetime(d["Time"])
            c = _VAL_CASE_COLORS[i % len(_VAL_CASE_COLORS)]
            lab = res["label"]

            def _gapped(col):
                """Break the line across a gap in time (no measurement, not a flat layer):
                a night run leaves 12 h between the morning and evening profiles."""
                y = pd.to_numeric(d[col], errors="coerce").to_numpy(float) / 1000.0
                dt = t.diff().dt.total_seconds().to_numpy()
                return np.where(np.isfinite(dt) & (dt > 2 * 3600), np.nan, y)

            ax.plot(t, _gapped("layer_ours_m"), "o-", color=c, lw=1.4, ms=5,
                    label=f"{lab} — prototype")
            ax.plot(t, _gapped("layer_mpl_m"), "o--", color=c, lw=1.2, ms=5,
                    mfc="none", label=f"{lab} — Mini-MPL, same method")
            if "mpl_pbl_m" in d.columns and np.isfinite(d["mpl_pbl_m"]).any():
                ax.plot(t, d["mpl_pbl_m"] / 1000.0, "x", color=theme.TEXT_MUTED, ms=6, lw=1.2,
                        label=f"{lab} — Mini-MPL own PBL")
            if "cloud_base_m" in d.columns and np.isfinite(d["cloud_base_m"]).any():
                ax.plot(t, _gapped("cloud_base_m"), ":", color=c, lw=1.0, alpha=.7,
                        label=f"{lab} — cloud base")
            drew = True
        if not drew:
            ax.text(0.5, 0.5,
                    "No layer heights available. "
                    "Re-run the validation so the per-profile table carries layer_ours_m.",
                    ha="center", va="center", transform=ax.transAxes, fontsize=10,
                    color=theme.TEXT_MUTED)
            ax.set_axis_off()
            return
        ax.set_ylabel("Height [km]")
        ax.set_xlabel("Time")
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3)
        ax.set_title("Mixing-layer top over time\n"
                     "same method on both datasets (filled vs open); MPL's own PBL is a different "
                     "quantity (grey ×)", fontsize=10)
        for lbl in ax.get_xticklabels():
            lbl.set_rotation(30); lbl.set_ha("right")
        ax.legend(fontsize=7, ncol=2)

    def _plot_summary(self):
        """Render the cross-case comparison as a table inside the figure."""
        ax = self.ax
        ax.set_axis_off()
        sel = self._selected()
        if sel:
            prow = [
                ("Day / night", "day_night", "{}"),
                ("MPL time", "MPL time", "time"),
                ("BG [MHz]", "bg_par_mhz", "{:.2f}"),
                ("Bins", "n_bins", "{:.0f}"),
                ("Ratio CV [%]", "ratio_cv_pct", "{:.1f}"),
                ("Rel diff RMS [%]", "reldiff_rms_pct", "{:.1f}"),
                ("Within 10 % [%]", "within_10pct", "{:.0f}"),
                ("Within 20 % [%]", "within_20pct", "{:.0f}"),
                ("Slope", "slope", "{:.2f}"),
                ("r²", "r2", "{:.2f}"),
                ("Depol rel diff [%]", "_depol", "{:.1f}"),
            ]
            cols, cells = [], [[] for _ in prow]
            for ci, name, t in sel[:8]:
                res = self._results[ci]
                pp = res["per_profile"]
                row = pp[pd.to_datetime(pp["Time"]) == t]
                row = row.iloc[0] if len(row) else None
                dep = res.get("depol")
                dval = np.nan
                if dep is not None and len(dep):
                    m = dep[pd.to_datetime(dep["Time"]) == t]
                    dval = float(m["reldiff_median_pct"].iloc[0]) if len(m) else np.nan
                cols.append(self._sel_label(ci, name))
                for k, (_, key, fmt) in enumerate(prow):
                    if key == "_depol":
                        v = dval
                    else:
                        v = row.get(key, np.nan) if row is not None else np.nan
                    if fmt == "time":
                        cells[k].append(pd.Timestamp(v).strftime("%H:%M") if pd.notna(v) else "—")
                    elif fmt == "{}":
                        cells[k].append(str(v) if isinstance(v, str) and v else "—")
                    else:
                        try:
                            fv = float(v)
                            cells[k].append(fmt.format(fv) if np.isfinite(fv) else "—")
                        except (TypeError, ValueError):
                            cells[k].append("—")
            tbl = ax.table(cellText=cells, rowLabels=[r[0] for r in prow],
                           colLabels=cols, loc="center", cellLoc="center")
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(8)
            tbl.scale(1.0, 1.5)
            more = f" (first 8 of {len(sel)})" if len(sel) > 8 else ""
            ax.set_title(f"Per-profile metrics — selected profiles{more}", fontsize=10)
            return
        rows = [
            ("Profiles valid", "Profiles valid", "{:.0f}"),
            ("Bins / profile", "Bins per profile (median)", "{:.0f}"),
            ("Ratio CV [%]", "Ratio CV % (median)", "{:.1f}"),
            ("Rel diff RMS [%]", "Rel diff RMS % (median)", "{:.1f}"),
            ("Within 10 % [%]", "Within 10% (median)", "{:.0f}"),
            ("Within 20 % [%]", "Within 20% (median)", "{:.0f}"),
            ("Slope", "Regression slope (median)", "{:.2f}"),
            ("r²", "Regression r2 (median)", "{:.2f}"),
            ("Depol rel diff [%]", "Depol rel diff % (median)", "{:.1f}"),
        ]
        labels = [r["label"] for r in self._results]
        cells = []
        for disp, key, fmt in rows:
            line = []
            for res in self._results:
                v = _val_metric(res, key)
                line.append(fmt.format(v) if np.isfinite(v) else "—")
            cells.append(line)
        tbl = ax.table(cellText=cells, rowLabels=[r[0] for r in rows],
                       colLabels=labels, loc="center", cellLoc="center")
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9)
        tbl.scale(1.0, 1.6)
        first = self._results[0]["summary"].iloc[0]
        ax.set_title(f"Validation summary — window {first['Window (m)']} m, "
                     f"{first['Time filter']} profiles, SNR ≥ {first['SNR min']:g}",
                     fontsize=10)

    def save_png(self):
        if not self._results:
            messagebox.showinfo("No data", "Run the validation first."); return
        p = filedialog.asksaveasfilename(
            title="Save figure", defaultextension=".png",
            filetypes=[("PNG", "*.png")])
        if not p:
            return
        self.fig.savefig(p, dpi=200, bbox_inches="tight", facecolor="white")
        self._log(f"Saved figure -> {p}")


# ═════════════════════════════════════════════════════════════════════════════
# Raw QC Page  –  raw-data quality check before any processing
# ═════════════════════════════════════════════════════════════════════════════
class RawQCPage(ctk.CTkFrame):
    """Measure every raw Licel file against the acquisition criteria (raw_quality_check)
    before Step 3 processes it: analog clipping, PMT current, photon background, glue
    window, SNR, ratio stability. Saves a DCT-04-style check sheet and hands the per-file
    verdicts to Depolarization (attached to its QC sheet) and Validation (filter)."""

    # plan presets from LiDAR-DCT-04 (shots, bin m, HV V, altitude km)
    PRESETS = {
        "Case 01 · Baseline · 3.75 m · 2400 shot": (2400, 3.75, 750, 15.0),
        "Case 02 · MPL · 30 m · 6000 shot": (6000, 30.0, 750, 30.0),
        "Case 03 · Noise · 3.75 m · 2400 shot": (2400, 3.75, 750, 15.0),
        "Custom": None,
    }
    VERDICT_COLORS = {"PASS": "#1E7A46", "WARN": "#E0900E", "FAIL": "#C0392B", "NA": "#D9D9D9"}
    STATUS_BG = {"ผ่าน": "#D7F4E8", "บางส่วน": "#FFF1CC", "ไม่ผ่าน": "#FFE0E6", "NA": "#EFEFEF"}
    PAR_COLOR, PERP_COLOR = "#1F5FA6", "#B5541F"
    VIEWS = ["Usable files (by profile)", "Summary by criterion", "Files × criteria", "Time series"]
    USE_BG = {"USABLE": "#D7F4E8", "LIMITED": "#FFF1CC", "UNUSABLE": "#FFE0E6"}
    # matrix columns: plain-language label (the plot font has no Thai / ∥ ⊥ glyphs),
    # the measured value behind the verdict, its unit
    MATRIX_COLS = {
        "A1": ("Shots", "shots", ""), "A2": ("Header\n= plan", "A2_note", ""),
        "B1p": ("Analog\npeak par", "par_peak_mv", "mV"), "B1s": ("Analog\npeak perp", "perp_peak_mv", "mV"),
        "B1cp": ("Clip top\npar", "par_clip_top_m", "m"), "B1cs": ("Clip top\nperp", "perp_clip_top_m", "m"),
        "B3p": ("PMT\ncurrent par", "par_pmt_uA", "µA"), "B3s": ("PMT\ncurrent perp", "perp_pmt_uA", "µA"),
        "C1p": ("Sky bg\npar", "par_bg_photon_mhz", "MHz"), "C1s": ("Sky bg\nperp", "perp_bg_photon_mhz", "MHz"),
        "C2p": ("Night bg\npar", "par_bg_photon_mhz", "MHz"), "C2s": ("Night bg\nperp", "perp_bg_photon_mhz", "MHz"),
        "D1p": ("Glue\nwindow par", "par_glue_span_m", "m"), "D1s": ("Glue\nwindow perp", "perp_glue_span_m", "m"),
        "D2p": ("Glue\ngain par", "par_gain_dev_pct", "% off"), "D2s": ("Glue\ngain perp", "perp_gain_dev_pct", "% off"),
        "E1": ("SNR 3 km\npar", "par_snr_3km", ""), "E2": ("SNR 5 km\nperp", "perp_snr_5km", ""),
        "F1": ("perp/par\nratio", "ratio_dev_pct", "% off"),
        "B2p": ("Overflow\npar", "par_overflow_bins", "bins"), "B2s": ("Overflow\nperp", "perp_overflow_bins", "bins"),
        "G1": ("Low\ncloud", "par_cloud_base_m", "m"),
    }
    MATRIX_GROUPS = [("Acquisition", 2), ("Analog", 4), ("Photon background", 4), ("Glue (night)", 4),
                     ("SNR", 2), ("Ratio", 1), ("Info — not scored", 3)]
    VIEW_HELP = [
        "หนึ่งแถว = หนึ่ง profile · เวลา = เวลาสิ้นสุดการเก็บ (ชื่อไฟล์) · ∥/⊥ up to = ความสูงที่สัญญาณยังใช้ได้ "
        "(SNR ≥ 3 ต่อ 30 m) · สีแถว = ผลที่แย่กว่าระหว่าง NRB กับ δ (เขียว ใช้ได้ · เหลือง มีข้อจำกัด · แดง ใช้ไม่ได้)",
        "หนึ่งแถว = หนึ่งเกณฑ์ · Night/Day PASS = สัดส่วนไฟล์ที่ผ่าน · สถานะ: ผ่าน = PASS ≥ 90 % ของไฟล์, "
        "บางส่วน = PASS+WARN ≥ 50 %, ไม่ผ่าน = ต่ำกว่านั้น · ตัวเทา = ข้อมูลประกอบ ไม่นับคะแนน",
        "แถว = ไฟล์ (เวลาสิ้นสุด · D กลางวัน / N กลางคืน) · คอลัมน์ = เกณฑ์ · เขียว ผ่าน · เหลือง เกือบถึงขีด · "
        "แดง ไม่ผ่าน · เทา ไม่ได้ตรวจ (เกณฑ์กลางคืนกับไฟล์กลางวัน หรือไฟล์ทดสอบ) · ชี้เมาส์ที่ช่องเพื่อดูค่าที่วัดได้และเกณฑ์",
        "ค่าที่วัดได้ของแต่ละไฟล์ตามเวลา · น้ำเงิน = ∥ (parallel) · ส้ม = ⊥ (perpendicular) · เส้นประ = ขีดของเกณฑ์ · "
        "แถบเทา = กลางคืน · ปุ่ม Open large เปิดรูปในหน้าต่างใหญ่",
    ]

    def __init__(self, master, app_state: AppState):
        super().__init__(master, fg_color="transparent")
        self.app_state = app_state
        self.folder = tk.StringVar()
        self.case_name = tk.StringVar(value="C01")
        self.preset = tk.StringVar(value=next(iter(self.PRESETS)))
        self.plan_shots = tk.StringVar(value="2400")
        self.plan_bin = tk.StringVar(value="3.75")
        self.plan_hv = tk.StringVar(value="750")        # parallel (PMT 1 / TR0)
        self.plan_hv_perp = tk.StringVar(value="750")   # perpendicular (PMT 2 / TR1)
        self.plan_alt = tk.StringVar(value="15")
        self.out_path = tk.StringVar()
        self.conditions = tk.StringVar()     # the report's Testing Conditions (blank = date · case · plan)
        self.view = tk.StringVar(value=self.VIEWS[0])
        self.progress = tk.DoubleVar(value=0.0)
        self._df: Optional[pd.DataFrame] = None
        self._summary: Optional[pd.DataFrame] = None
        self._report_path: Optional[str] = None
        self._auto_folder = ""   # values the page filled in itself, so a hand-chosen one is kept
        self._auto_out = ""
        app_state.register_cb(self._on_state)

        if not _HAS_RAWQC:
            self.grid_columnconfigure(0, weight=1)
            card = Card(self, title="Backend missing", icon="⚠️")
            card.grid(row=0, column=0, sticky="nsew")
            ctk.CTkLabel(card.body, text="raw_quality_check.py / raw_quality_sheet.py were not found "
                                         "alongside this script.", font=theme.F_BODY,
                         text_color=theme.TEXT_SECONDARY).pack(pady=20)
            return
        self._build_ui()

    # ── Layout ─────────────────────────────────────────────────────────────
    def _build_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        PageHeader(self, title="Step 2 · Raw QC",
                   subtitle="Check the raw Licel files against the signal-quality criteria "
                            "before processing (LiDAR-DCT-04-QC)",
                   badge=("before processing", "orange")).grid(row=0, column=0, sticky="ew", pady=(0, 16))

        paned = tk.PanedWindow(self, orient="horizontal", bg=theme.APP_BG, sashrelief="flat",
                               sashwidth=8, sashpad=0, bd=0, showhandle=False)
        paned.grid(row=1, column=0, sticky="nsew")
        left_pane = tk.Frame(paned, bg=theme.APP_BG, bd=0, highlightthickness=0)
        left_pane.grid_columnconfigure(0, weight=1); left_pane.grid_rowconfigure(0, weight=1)
        try:   # a plain tk pane is sized in screen pixels: follow the display scaling like the CTk widgets
            s = ctk.ScalingTracker.get_widget_scaling(self)
        except Exception:
            s = 1.0
        paned.add(left_pane, minsize=int(360 * s), width=int(470 * s), stretch="always")
        left = ctk.CTkScrollableFrame(left_pane, fg_color="transparent")
        left.grid(row=0, column=0, sticky="nsew")
        left.grid_columnconfigure(0, weight=1)
        self._build_io_card(left).grid(row=0, column=0, sticky="ew", pady=(0, 12), padx=(0, 10))
        self._build_run_card(left).grid(row=1, column=0, sticky="ew", pady=(0, 12), padx=(0, 10))
        self.console = ConsoleLog(left, title="Console Log")
        self.console.grid(row=2, column=0, sticky="nsew", padx=(0, 10))
        self.console.configure(height=260)

        right_pane = tk.Frame(paned, bg=theme.APP_BG, bd=0, highlightthickness=0)
        right_pane.grid_columnconfigure(0, weight=1); right_pane.grid_rowconfigure(0, weight=1)
        paned.add(right_pane, minsize=420, stretch="always")
        self._build_result_card(right_pane).grid(row=0, column=0, sticky="nsew")

    def _label(self, parent, text, row, pady=(0, 0)):
        _autowrap(ctk.CTkLabel(parent, text=text, font=theme.F_SMALL, text_color=theme.TEXT_SECONDARY,
                               anchor="w", justify="left")).grid(row=row, column=0, sticky="ew", pady=pady)

    def _note(self, parent, text, row, pady=(4, 0)):
        _autowrap(ctk.CTkLabel(parent, text=text, font=theme.F_TINY, text_color=theme.TEXT_MUTED, anchor="w",
                               justify="left", wraplength=420)).grid(row=row, column=0, sticky="ew", pady=pady)

    def _build_io_card(self, parent) -> "Card":
        card = Card(parent, title="Raw data & plan", icon="🩺")
        body = card.body
        self._label(body, "Raw folder (Licel binary, both PMTs in each file)", 0)
        r1 = ctk.CTkFrame(body, fg_color="transparent"); r1.grid(row=1, column=0, sticky="ew", pady=(2, 8))
        r1.grid_columnconfigure(0, weight=1)
        ctk.CTkEntry(r1, textvariable=self.folder, **theme.input_style()).grid(row=0, column=0, sticky="ew", padx=(0, 8))
        ctk.CTkButton(r1, text="Folder…", width=80, command=self._pick_folder,
                      **theme.secondary_button_style(font=theme.F_SMALL)).grid(row=0, column=1)

        self._label(body, "Plan (DCT-04 case)", 2)
        ctk.CTkOptionMenu(
            body, variable=self.preset, values=list(self.PRESETS), command=self._apply_preset,
            fg_color=theme.CARD_BG, button_color=theme.CARD_BG, button_hover_color=theme.CREAM_SOFT,
            text_color=theme.TEXT_PRIMARY, dropdown_fg_color=theme.CARD_BG,
            dropdown_text_color=theme.TEXT_PRIMARY, dropdown_hover_color=theme.CREAM,
            corner_radius=theme.RADIUS_INPUT, height=30, font=theme.F_SMALL, width=300,
        ).grid(row=3, column=0, sticky="w", pady=(2, 8))
        grid = ctk.CTkFrame(body, fg_color="transparent"); grid.grid(row=4, column=0, sticky="ew")
        for j, (lab, var) in enumerate([("Case name", self.case_name), ("Shots", self.plan_shots),
                                        ("Bin (m)", self.plan_bin), ("HV ∥ (V)", self.plan_hv),
                                        ("HV ⊥ (V)", self.plan_hv_perp),
                                        ("Altitude (km)", self.plan_alt)]):
            grid.grid_columnconfigure(j, weight=1)
            FieldRow(grid, lab, var, width=70).grid(row=0, column=j, sticky="ew", padx=(0, 6))
        self._note(body, "The header of every file is compared with this plan (criterion A2); "
                         "A1 needs ≥ 95 % of the planned shots.", 5)

        self._label(body, "Testing conditions for the report (optional — blank = date · case · plan)", 6,
                    pady=(10, 0))
        ctk.CTkEntry(body, textvariable=self.conditions, **theme.input_style()).grid(
            row=7, column=0, sticky="ew", pady=(2, 0))

        self._label(body, "Check sheet (.xlsx) — blank = RawQC-<date>.xlsx in the day's out/ "
                          "(or the raw folder)", 8, pady=(10, 0))
        r2 = ctk.CTkFrame(body, fg_color="transparent"); r2.grid(row=9, column=0, sticky="ew", pady=(2, 0))
        r2.grid_columnconfigure(0, weight=1)
        ctk.CTkEntry(r2, textvariable=self.out_path, **theme.input_style()).grid(row=0, column=0, sticky="ew", padx=(0, 8))
        ctk.CTkButton(r2, text="Save As…", width=90, command=self._pick_output,
                      **theme.secondary_button_style(font=theme.F_SMALL)).grid(row=0, column=1)
        self._note(body, "Criteria, limits, reasons and references are on the sheet 'เกณฑ์ (Criteria)'. "
                         "Night = 19:00–05:30; SNR per 30 m; files under 1500 shots only count for A1. "
                         "Nothing is removed here — Step 3 attaches the verdicts to its QC sheet and "
                         "Validation can drop profiles that FAIL chosen criteria.", 10, pady=(8, 0))
        self._note(body, "The experiment report DCT-04-Log-<date>.xlsx (summary + per-file log) is saved "
                         "beside the check sheet. What you type into its yellow cells, a corrected HV, the "
                         "block descriptions and your notes are kept when Raw QC runs again (the previous "
                         "copy goes to _backup/).", 11, pady=(4, 0))
        return card

    def _build_run_card(self, parent) -> "Card":
        card = Card(parent)
        body = card.body
        body.grid_columnconfigure(1, weight=1)
        self.run_btn = ctk.CTkButton(body, text="▶  Run Raw QC", command=self.run,
                                     **theme.primary_button_style(width=200))
        self.run_btn.grid(row=0, column=0, sticky="w")
        self.pb = ctk.CTkProgressBar(body, variable=self.progress, progress_color=theme.ORANGE,
                                     fg_color=theme.LIGHT_GRAY, height=8, corner_radius=4)
        self.pb.set(0); self.pb.configure(mode="determinate")
        self.pb.grid(row=0, column=1, sticky="ew", padx=(16, 0))
        self.status = StatusBar(body)
        self.status.grid(row=1, column=0, columnspan=2, sticky="w", pady=(10, 0))
        ctk.CTkButton(body, text="Open check sheet", command=self._open_sheet,
                      **theme.ghost_button_style(width=150, height=30)).grid(row=2, column=0, sticky="w", pady=(10, 0))
        ctk.CTkButton(body, text="Open report", command=self._open_report,
                      **theme.ghost_button_style(width=150, height=30)).grid(row=3, column=0, sticky="w", pady=(4, 0))
        return card

    def _build_result_card(self, parent) -> "Card":
        card = Card(parent, title="Raw data quality", icon="📋")
        body = card.body
        body.grid_rowconfigure(4, weight=1)

        tiles = ctk.CTkFrame(body, fg_color="transparent")
        tiles.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        self._tiles = {}
        for j, (key, title, tone) in enumerate([("passed", "Passed", theme.GREEN_SOFT),
                                                ("partial", "Partial", "#FFF1CC"),
                                                ("failed", "Failed", theme.RED_SOFT),
                                                ("files", "Files (night / day)", theme.NAVY_SOFT)]):
            tiles.grid_columnconfigure(j, weight=1)
            f = ctk.CTkFrame(tiles, fg_color=tone, corner_radius=theme.RADIUS_INPUT)
            f.grid(row=0, column=j, sticky="ew", padx=(0 if j == 0 else 6, 0))
            ctk.CTkLabel(f, text=title, font=theme.F_TINY, text_color=theme.TEXT_SECONDARY,
                         anchor="w").pack(anchor="w", padx=12, pady=(8, 0))
            v = ctk.CTkLabel(f, text="–", font=(theme.FONT_FAMILY, 22, "bold"),
                             text_color=theme.TEXT_PRIMARY, anchor="w")
            v.pack(anchor="w", padx=12, pady=(0, 8))
            self._tiles[key] = v

        self.day_banner = ctk.CTkLabel(
            body, text="Run Raw QC to see which profiles of the day can be used.",
            font=theme.F_SMALL, text_color=theme.TEXT_PRIMARY, anchor="w", justify="left",
            wraplength=820, fg_color=theme.CREAM_SOFT, corner_radius=theme.RADIUS_INPUT)
        self.day_banner.grid(row=1, column=0, sticky="ew", pady=(0, 10), ipadx=10, ipady=8)
        self.day_banner.bind("<Configure>", lambda e: self.day_banner.configure(wraplength=max(300, e.width - 30)))

        ctrl = ctk.CTkFrame(body, fg_color="transparent")
        ctrl.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        ctk.CTkLabel(ctrl, text="View:", font=theme.F_SMALL, text_color=theme.TEXT_SECONDARY).pack(side="left")
        ctk.CTkOptionMenu(
            ctrl, variable=self.view, values=self.VIEWS, command=lambda *_: self.refresh(),
            fg_color=theme.CARD_BG, button_color=theme.CARD_BG, button_hover_color=theme.CREAM_SOFT,
            text_color=theme.TEXT_PRIMARY, dropdown_fg_color=theme.CARD_BG,
            dropdown_text_color=theme.TEXT_PRIMARY, dropdown_hover_color=theme.CREAM,
            corner_radius=theme.RADIUS_INPUT, height=30, font=theme.F_SMALL, width=220,
        ).pack(side="left", padx=(8, 12))
        ctk.CTkButton(ctrl, text="Save PNG", command=self._save_png,
                      **theme.ghost_button_style(width=90, height=28)).pack(side="right")
        ctk.CTkButton(ctrl, text="Open large", command=self._open_large,
                      **theme.ghost_button_style(width=100, height=28)).pack(side="right", padx=(0, 6))

        self.view_help = ctk.CTkLabel(body, text=self.VIEW_HELP[0], font=theme.F_TINY,
                                      text_color=theme.TEXT_SECONDARY, anchor="w", justify="left", wraplength=820)
        self.view_help.grid(row=3, column=0, sticky="ew", pady=(0, 6))
        self.view_help.bind("<Configure>", lambda e: self.view_help.configure(wraplength=max(300, e.width - 10)))

        self._stack = ctk.CTkFrame(body, fg_color=theme.CARD_BG, corner_radius=theme.RADIUS_INPUT,
                                   border_width=1, border_color=theme.BORDER)
        self._stack.grid(row=4, column=0, sticky="nsew")
        self._stack.grid_columnconfigure(0, weight=1); self._stack.grid_rowconfigure(0, weight=1)

        # table view
        self._tree_wrap = tk.Frame(self._stack, bg=theme.CARD_BG)
        self._tree_wrap.grid_columnconfigure(0, weight=1); self._tree_wrap.grid_rowconfigure(0, weight=1)
        style = ttk.Style()
        style.configure("RawQC.Treeview", font=(theme.FONT_FAMILY, 11), rowheight=26,
                        background=theme.CARD_BG, fieldbackground=theme.CARD_BG)
        style.configure("RawQC.Treeview.Heading", font=(theme.FONT_FAMILY, 11, "bold"))
        cols = ("item", "name", "night", "day", "pwf", "status")
        self.tree = ttk.Treeview(self._tree_wrap, columns=cols, show="headings", style="RawQC.Treeview")
        for c, head, w, anchor in [("item", "Item", 70, "w"), ("name", "Criterion", 330, "w"),
                                   ("night", "Night PASS", 90, "center"), ("day", "Day PASS", 90, "center"),
                                   ("pwf", "PASS / WARN / FAIL", 160, "center"), ("status", "Status", 90, "center")]:
            self.tree.heading(c, text=head)
            self.tree.column(c, width=w, anchor=anchor, stretch=(c == "name"))
        for st, bg in self.STATUS_BG.items():
            self.tree.tag_configure(st, background=bg)
        self.tree.tag_configure("context", foreground=theme.TEXT_MUTED)
        sb = ttk.Scrollbar(self._tree_wrap, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.grid(row=0, column=0, sticky="nsew", padx=(6, 0), pady=6)
        sb.grid(row=0, column=1, sticky="ns", pady=6)

        # usable-files view: one row per profile
        self._use_wrap = tk.Frame(self._stack, bg=theme.CARD_BG)
        self._use_wrap.grid_columnconfigure(0, weight=1); self._use_wrap.grid_rowconfigure(0, weight=1)
        ucols = ("time", "acq", "dn", "shots", "ptop", "stop", "nrb", "delta", "why")
        self.use_tree = ttk.Treeview(self._use_wrap, columns=ucols, show="headings", style="RawQC.Treeview")
        for c, head, w, anchor in [("time", "Profile (end)", 100, "w"), ("acq", "Recorded (header)", 150, "center"),
                                   ("dn", "D/N", 45, "center"), ("shots", "Shots", 55, "center"),
                                   ("ptop", "∥ up to km", 95, "center"), ("stop", "⊥ up to km", 95, "center"),
                                   ("nrb", "NRB / PBL", 115, "center"), ("delta", "δ", 115, "center"),
                                   ("why", "Why (this file)", 520, "w")]:
            self.use_tree.heading(c, text=head)
            self.use_tree.column(c, width=w, anchor=anchor, stretch=(c == "why"))
        for st, bg in self.USE_BG.items():
            self.use_tree.tag_configure(st, background=bg)
        usb = ttk.Scrollbar(self._use_wrap, orient="vertical", command=self.use_tree.yview)
        uxs = ttk.Scrollbar(self._use_wrap, orient="horizontal", command=self.use_tree.xview)
        self.use_tree.configure(yscrollcommand=usb.set, xscrollcommand=uxs.set)
        self.use_tree.grid(row=0, column=0, sticky="nsew", padx=(6, 0), pady=(6, 0))
        usb.grid(row=0, column=1, sticky="ns", pady=6)
        uxs.grid(row=1, column=0, sticky="ew", padx=(6, 0))

        # figure view
        self._fig_wrap = tk.Frame(self._stack, bg=theme.CARD_BG)
        self._fig_wrap.grid_columnconfigure(0, weight=1); self._fig_wrap.grid_rowconfigure(0, weight=1)
        self.fig = plt.Figure(figsize=(4, 3), dpi=100, facecolor=theme.CARD_BG, layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.fig, master=self._fig_wrap)
        cw = self.canvas.get_tk_widget()
        cw.configure(width=300, height=200)
        cw.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)
        self.hover_lbl = tk.Label(self._fig_wrap, text="", bg=theme.CARD_BG, fg=theme.TEXT_PRIMARY,
                                  font=(theme.FONT_FAMILY, 10), anchor="w", justify="left")
        self.hover_lbl.grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 4))
        self.canvas.mpl_connect("motion_notify_event", self._on_hover)
        self._matrix_ax = None

        self._use_wrap.grid(row=0, column=0, sticky="nsew")
        return card

    # ── Helpers ────────────────────────────────────────────────────────────
    def _log(self, msg): self.console.log(msg)
    def _safe(self, fn, *a, **kw): self.after(0, lambda: fn(*a, **kw))
    def _safe_log(self, msg): self._safe(self._log, msg)

    def _set_outputs(self, out: str, report: Optional[str], auto: bool):
        self.out_path.set(out)
        self._auto_out = out if auto else ""
        if report:
            self._report_path = report

    def _apply_preset(self, name):
        p = self.PRESETS.get(name)
        if not p:
            return
        shots, bin_m, hv, alt = p
        self.plan_shots.set(str(shots)); self.plan_bin.set(f"{bin_m:g}")
        self.plan_hv.set(str(hv)); self.plan_hv_perp.set(str(hv)); self.plan_alt.set(f"{alt:g}")
        self.case_name.set(name.split(" · ")[0].replace("Case ", "C"))

    def _pick_folder(self):
        p = filedialog.askdirectory(title="Raw data folder")
        if p:
            self.folder.set(p)

    def _pick_output(self):
        p = filedialog.asksaveasfilename(defaultextension=".xlsx", filetypes=[("Excel", "*.xlsx")])
        if p:
            self.out_path.set(p)

    def _open_sheet(self):
        p = self.out_path.get().strip()
        if p and os.path.exists(p):
            try:
                os.startfile(p)  # type: ignore[attr-defined]
            except Exception as e:
                messagebox.showerror("Open", str(e))
        else:
            messagebox.showinfo("Open", "Run Raw QC first — no check sheet yet.")

    def _open_report(self):
        p = self._report_path
        if p and os.path.exists(p):
            try:
                os.startfile(p)  # type: ignore[attr-defined]
            except Exception as e:
                messagebox.showerror("Open", str(e))
        else:
            messagebox.showinfo("Open", "Run Raw QC first — no report yet.")

    def _on_state(self):
        """Step 1 has set up a day folder: offer its raw/ as the input."""
        d = getattr(self.app_state, "day_folder", None)
        if not d:
            return
        raw = Path(d) / "raw"
        cur = self.folder.get().strip()
        if raw.is_dir() and (not cur or cur == self._auto_folder) and cur != str(raw):
            self.folder.set(str(raw))
            self._auto_folder = str(raw)

    # ── Run ────────────────────────────────────────────────────────────────
    def run(self):
        folder = self.folder.get().strip()
        if not folder or not os.path.isdir(folder):
            messagebox.showerror("Error", "Choose the raw data folder."); return
        try:
            plan = dict(shots=int(float(self.plan_shots.get())), bin_m=float(self.plan_bin.get()),
                        hv_par=int(float(self.plan_hv.get())), hv_perp=int(float(self.plan_hv_perp.get())),
                        altitude_km=float(self.plan_alt.get()))
        except Exception:
            messagebox.showerror("Error", "Plan values must be numbers."); return
        name = self.case_name.get().strip() or "Case"
        out_typed = self.out_path.get().strip()
        if out_typed and out_typed == self._auto_out:
            out_typed = ""          # the last run's default: follow the folder chosen now
        conditions = self.conditions.get().strip()

        self.run_btn.configure(state="disabled")
        self.pb.configure(mode="indeterminate"); self.pb.start()
        self.status.set("Reading raw files…", "running")
        self._log(f"=== START Raw QC · {folder} ===")
        self._log(f"plan: {plan['shots']} shots · {plan['bin_m']:g} m · HV ∥ {plan['hv_par']} / "
                  f"⊥ {plan['hv_perp']} V · {plan['altitude_km']:g} km")

        def worker():
            try:
                D = _rq.check_folder(Path(folder), plan=plan)
                if D is None or not len(D):
                    in_day = _HAS_DAYF and Path(folder).name == "raw" and _dayf.day_of(folder) is not None
                    raise ValueError("No readable Licel raw file in this folder."
                                     + (" Copy the day's Licel files into it, or give Step 1 the Licel "
                                        "folder to sort (Day folder card)." if in_day else ""))
                t0 = pd.to_datetime(D["time"]).dropna()
                date = t0.min().strftime("%Y-%m-%d") if len(t0) else ""
                # inside a day folder the products go to its out/, next to the other steps'
                out_dir = _dayf.out_dir_for(folder) if _HAS_DAYF else Path(folder)
                out = out_typed or str(out_dir / f"RawQC-{date or 'case'}.xlsx")
                Path(out).parent.mkdir(parents=True, exist_ok=True)
                summ = _rq.summarize(D)
                sc = _rq.score(summ)
                try:
                    _rqs.write_case_workbook(D, Path(out), name=name, folder=folder, plan=plan, date=date,
                                             condition=(f"{name} · {plan['bin_m']:g} m · {plan['shots']} shot · "
                                                        f"HV ∥ {plan['hv_par']} / ⊥ {plan['hv_perp']} V"))
                    self._safe_log(f"[OK] Check sheet: {Path(out).resolve()}")
                except PermissionError:
                    self._safe_log(f"[WARN] {out} is open in Excel — close it and run again to save the sheet.")
                report = None
                if _HAS_ELS:
                    rep = Path(out).parent / f"DCT-04-Log-{date or 'case'}.xlsx"
                    try:
                        report = str(_els.write_report(
                            folder, rep, D, conditions=conditions,
                            conditions_auto=_els.conditions_text(t0.min() if len(t0) else None, name, plan),
                            presets=self.PRESETS, summary=summ, score=sc))
                        self._safe_log(f"[OK] Report: {Path(report).resolve()}")
                    except PermissionError:
                        self._safe_log(f"[WARN] {rep.name} is open in Excel — close it and run again "
                                       "to save the report.")
                    except Exception as e:
                        self._safe_log(f"[WARN] report not written: {e}")
                self._df, self._summary = D, summ
                self._safe(self._set_outputs, out, report, not out_typed)
                self._safe(self._report, D, summ, sc)
                self._safe(self.app_state.set_rawqc, out, D, folder)
                self._safe(self.status.set, f"Done — {sc['passed']} / {sc['total']} passed", "ok")
            except Exception as e:
                self._safe(self._log, f"[FAILED] {e}")
                self._safe(self.status.set, "Failed", "error")
                self._safe(messagebox.showerror, "Raw QC failed", str(e))
            finally:
                self._safe(self.pb.stop)
                self._safe(self.pb.configure, mode="determinate")
                self._safe(self.pb.set, 1.0)
                self._safe(self.run_btn.configure, state="normal")
                self._safe(self._log, "=== END ===")

        threading.Thread(target=worker, daemon=True).start()

    def _report(self, D: pd.DataFrame, summ: pd.DataFrame, sc: Dict[str, int]):
        ok = D["shots"] >= _rq.CRITERIA["A1"]["min_shots"]
        n_test = int((~ok).sum())
        self._log(f"{len(D)} file(s): {int((ok & D.night).sum())} night, {int((ok & ~D.night).sum())} day, "
                  f"{n_test} test file(s) under 1500 shots")
        self._log(f"score: {sc['passed']} / {sc['total']} passed · {sc['partial']} partial · {sc['failed']} failed")
        for _, r in summ.iterrows():
            if r["status"] in ("ไม่ผ่าน", "บางส่วน"):
                tag = "context" if not r["scored"] else r["status"]
                self._log(f"  {r['item']:<5} {r['status']:<8} P/W/F {r['n_pass']}/{r['n_warn']}/{r['n_fail']}"
                          f"  ({tag if tag == 'context' else r['name']})")
        # the two acquisition problems worth shouting about
        night = D[ok & D.night]
        if len(night):
            pk = night["par_peak_mv"].median()
            if pk > 250:
                self._log(f"[!] ∥ analog peak at night {pk:.0f} mV (limit 250) — near field clipped")
            bg = night[["par_bg_photon_mhz", "perp_bg_photon_mhz"]].median()
            if (bg > 0.5).any():
                self._log(f"[!] night photon background ∥ {bg.iloc[0]:.2f} / ⊥ {bg.iloc[1]:.2f} MHz "
                          f"(baseline 0.1–0.2) — look for stray light, record a dark file")
        dd = _rq.day_decision(D)
        common = sorted(set(dd["nrb_common"]) | set(dd["delta_common"]))
        banner = (f"NRB / PBL: {dd['nrb_verdict']} — ใช้ได้ {dd['nrb']['USABLE']} · มีข้อจำกัด {dd['nrb']['LIMITED']} · "
                  f"ใช้ไม่ได้ {dd['nrb']['UNUSABLE']}   |   ช่วงที่ใช้ได้: {', '.join(dd['nrb_periods']) or '–'}\n"
                  f"δ: {dd['delta_verdict']} — ใช้ได้ {dd['delta']['USABLE']} · มีข้อจำกัด {dd['delta']['LIMITED']} · "
                  f"ใช้ไม่ได้ {dd['delta']['UNUSABLE']}   |   ช่วงที่ใช้ได้: {', '.join(dd['delta_periods']) or '–'}")
        if common:
            banner += "\nข้อจำกัดของทั้งวัน: " + "; ".join(common)
        okf = D[D["shots"] >= _rq.CRITERIA["A1"]["min_shots"]]
        if "hv_off_calibration" in D and bool(D["hv_off_calibration"].any()):
            hv = sorted({(int(a), int(b)) for a, b in zip(D["par_hv"], D["perp_hv"])})
            self._log(f"[!] HV ต่างจาก {_rq.CALIBRATED_HV} V ที่ใช้คาลิเบรตค่าคงที่ไว้: "
                      + ", ".join(f"∥ {a} / ⊥ {b}" for a, b in hv)
                      + " — glue gain สำรอง (87/96) และ dead time (4.7/5.0 ns) ใช้กับไฟล์เหล่านี้ไม่ได้ "
                        "ต้องให้ Step 3 วัด gain เองจากช่วง glue ของคืนนั้น")
        if len(okf) and (okf["A2"] == "FAIL").all():
            # every file disagrees with the plan: almost always the wrong preset
            bins = sorted(okf["bin_m"].unique())
            match = [n for n, pl in self.PRESETS.items() if pl and abs(pl[1] - bins[0]) < 1e-6
                     and abs(pl[0] - okf["shots"].median()) <= 0.05 * pl[0]]
            hint = (f"⚠ header ไม่ตรงแผนทุกไฟล์ ({okf['A2_note'].iloc[0]}) — เลือก plan ผิดหรือเปล่า?"
                    + (f" ไฟล์ตรงกับ '{match[0]}'" if match else "") + " แล้วรันใหม่\n")
            banner = hint + banner
        self.day_banner.configure(text=banner)
        self._log("--- usable profiles ---")
        self._log(banner)
        for _, r in D.sort_values("time").iterrows():
            if r["shots"] >= _rq.CRITERIA["A1"]["min_shots"] and "UNUSABLE" in (r["use_nrb"], r["use_delta"]):
                self._log(f"  {pd.Timestamp(r['time']):%H:%M}  NRB {_rq.USE_TEXT[r['use_nrb']]} · "
                          f"δ {_rq.USE_TEXT[r['use_delta']]} — {r['use_delta_reason'] or r['use_nrb_reason']}")
        self._tiles["passed"].configure(text=f"{sc['passed']} / {sc['total']}")
        self._tiles["partial"].configure(text=str(sc["partial"]))
        self._tiles["failed"].configure(text=str(sc["failed"]))
        self._tiles["files"].configure(text=f"{int((ok & D.night).sum())} / {int((ok & ~D.night).sum())}"
                                             + (f"  +{n_test} test" if n_test else ""))
        self.refresh()

    # ── Views ──────────────────────────────────────────────────────────────
    def refresh(self):
        if self._df is None:
            return
        v = self.view.get()
        self.view_help.configure(text=self.VIEW_HELP[self.VIEWS.index(v)])
        for w in (self._use_wrap, self._tree_wrap, self._fig_wrap):
            w.grid_remove()
        if v == self.VIEWS[0]:
            self._use_wrap.grid(row=0, column=0, sticky="nsew")
            self._fill_use_tree()
            return
        if v == self.VIEWS[1]:
            self._tree_wrap.grid(row=0, column=0, sticky="nsew")
            self._fill_tree()
            return
        self._fig_wrap.grid(row=0, column=0, sticky="nsew")
        self.hover_lbl.configure(text="ชี้เมาส์ที่ช่องเพื่อดูค่าที่วัดได้" if v == self.VIEWS[2] else "")
        self._draw_view(self.fig, v)
        self.canvas.draw_idle()

    def _draw_view(self, fig, v):
        fig.clear()
        if v == self.VIEWS[2]:
            self._matrix_ax = self._plot_matrix(fig)
        else:
            self._matrix_ax = None
            self._plot_series(fig)

    def _fill_use_tree(self):
        self.use_tree.delete(*self.use_tree.get_children())
        D = self._df.sort_values("time")
        dd = _rq.day_decision(self._df)
        common = set(dd["nrb_common"]) | set(dd["delta_common"])
        order = ["USABLE", "LIMITED", "UNUSABLE"]
        for _, r in D.iterrows():
            t = pd.Timestamp(r["time"])
            a0, a1 = r.get("acq_start"), r.get("acq_stop")
            acq = (f"{pd.Timestamp(a0):%H:%M:%S}–{pd.Timestamp(a1):%H:%M:%S}"
                   if pd.notna(a0) and pd.notna(a1) else "")
            test = r["shots"] < _rq.CRITERIA["A1"]["min_shots"]
            # day-wide limitations sit in the banner; the row lists what is particular to it
            parts = []
            for txt in (r["use_nrb_reason"], r["use_delta_reason"]):
                for x in [y.strip() for y in str(txt).split(";") if y.strip()]:
                    if x not in common and x not in parts:
                        parts.append(x)
            worst = max((r["use_nrb"], r["use_delta"]), key=order.index)
            self.use_tree.insert("", "end", tags=(worst,), values=(
                f"{t:%d/%m %H:%M}" if pd.notna(t) else r["file"], acq,
                "N" if r["night"] else "D", int(r["shots"]),
                "–" if test else f"{r['par_top_m'] / 1000:.1f}",
                "–" if test else f"{r['perp_top_m'] / 1000:.1f}",
                _rq.USE_TEXT[r["use_nrb"]], _rq.USE_TEXT[r["use_delta"]],
                "; ".join(parts) if parts else ("เฉพาะข้อจำกัดของทั้งวัน" if worst != "USABLE" else "")))

    def _fill_tree(self):
        self.tree.delete(*self.tree.get_children())
        fmt = lambda x: "–" if not np.isfinite(x) else f"{x:.0%}"
        for _, r in self._summary.iterrows():
            tags = (r["status"],) if r["scored"] else (r["status"], "context")
            name = r["name"] if r["scored"] else f"{r['name']}  (not scored)"
            self.tree.insert("", "end", values=(r["item"], name, fmt(r["night_pass"]), fmt(r["day_pass"]),
                                                f"{r['n_pass']} / {r['n_warn']} / {r['n_fail']}", r["status"]),
                             tags=tags)

    def _plot_matrix(self, fig):
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import Patch
        from matplotlib.transforms import blended_transform_factory
        D = self._df.sort_values("time").reset_index(drop=True)
        self._matrix_df = D
        cols = _rq.VERDICT_COLS
        code = {"PASS": 0, "WARN": 1, "FAIL": 2, "NA": 3}
        M = np.array([[code.get(str(D.iloc[i][c]), 3) for c in cols] for i in range(len(D))])
        ax = fig.add_subplot(111)
        cmap = ListedColormap([self.VERDICT_COLORS[k] for k in ("PASS", "WARN", "FAIL", "NA")])
        ax.imshow(M, cmap=cmap, vmin=-0.5, vmax=3.5, aspect="auto", interpolation="nearest")
        # criterion names on top, where the eye starts
        ax.xaxis.tick_top()
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([self.MATRIX_COLS[c][0] for c in cols], fontsize=6.5, linespacing=0.95)
        ax.tick_params(axis="x", length=0, pad=2)
        ylab = []
        for i in range(len(D)):
            t = pd.Timestamp(D.iloc[i]["time"])
            tag = "N" if D.iloc[i]["night"] else "D"
            test = " test" if D.iloc[i]["shots"] < _rq.CRITERIA["A1"]["min_shots"] else ""
            ylab.append(f"{t:%d/%m %H:%M} {tag}{test}" if pd.notna(t) else D.iloc[i]["file"])
        ax.set_yticks(range(len(D)))
        ax.set_yticklabels(ylab, fontsize=6.5 if len(D) > 30 else 7.5)
        ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(D)), minor=True)
        ax.grid(which="minor", color=theme.CARD_BG, linewidth=1.0)
        ax.tick_params(which="minor", length=0)
        # day/night boundaries
        nights = D["night"].to_numpy(bool)
        for i in range(1, len(D)):
            if nights[i] != nights[i - 1]:
                ax.axhline(i - 0.5, color=theme.TEXT_PRIMARY, linewidth=1.4)
        # criterion groups above the names, separated by lines
        trans = blended_transform_factory(ax.transData, ax.transAxes)
        x0 = 0
        for name, n in self.MATRIX_GROUPS:
            ax.annotate(name, xy=((x0 + x0 + n - 1) / 2, 1.0), xycoords=trans, xytext=(0, 26),
                        textcoords="offset points", ha="center", va="bottom", fontsize=7.5,
                        fontweight="bold", color=theme.TEXT_PRIMARY, annotation_clip=False)
            if x0:
                ax.axvline(x0 - 0.5, color=theme.TEXT_PRIMARY,
                           linewidth=2.0 if name.startswith("Info") else 0.8)
            x0 += n
        for sp in ax.spines.values():
            sp.set_visible(False)
        fig.legend(handles=[Patch(color=self.VERDICT_COLORS["PASS"], label="PASS  meets the criterion"),
                            Patch(color=self.VERDICT_COLORS["WARN"], label="WARN  close to the limit"),
                            Patch(color=self.VERDICT_COLORS["FAIL"], label="FAIL  outside the limit"),
                            Patch(color=self.VERDICT_COLORS["NA"], label="NA  not checked (night-only / test fire)")],
                   loc="outside lower center", ncol=4, fontsize=7, frameon=False)
        return ax

    def _on_hover(self, event):
        ax = self._matrix_ax
        if ax is None or event.inaxes is not ax or event.xdata is None:
            return
        j, i = int(round(event.xdata)), int(round(event.ydata))
        D = getattr(self, "_matrix_df", None)
        cols = _rq.VERDICT_COLS
        if D is None or not (0 <= i < len(D) and 0 <= j < len(cols)):
            return
        c = cols[j]; r = D.iloc[i]
        name, vcol, unit = self.MATRIX_COLS[c]
        val = r.get(vcol)
        if isinstance(val, (float, np.floating)):
            val_txt = "–" if not np.isfinite(val) else f"{val:.3g} {unit}".strip()
        else:
            val_txt = f"{val} {unit}".strip() if val not in (None, "") else "–"
        crit = _rq.CRITERIA[c[:2]]
        rule = f"PASS {crit['pass_']} · FAIL {crit['fail']}"
        t = pd.Timestamp(r["time"])
        self.hover_lbl.configure(
            text=f"{t:%d/%m %H:%M} ({'night' if r['night'] else 'day'}) · {c} {name.replace(chr(10), ' ')}: "
                 f"{r[c]}  —  measured {val_txt}   [{rule}]")

    def _open_large(self):
        """The current figure view in its own resizable window with the matplotlib toolbar."""
        if self._df is None or self.view.get() in self.VIEWS[:2]:
            messagebox.showinfo("Open large", "Switch to 'Files × criteria' or 'Time series' first."); return
        win = tk.Toplevel(self)
        win.title(f"Raw QC — {self.view.get()}")
        win.geometry("1400x900")
        fig = plt.Figure(figsize=(14, 9), dpi=100, facecolor="white", layout="constrained")
        canvas = FigureCanvasTkAgg(fig, master=win)
        NavigationToolbar2Tk(canvas, win).update()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        self._draw_view(fig, self.view.get())
        self._matrix_ax = None   # hover stays with the embedded view
        self.refresh()
        canvas.draw()

    def _plot_series(self, fig):
        D = self._df[self._df["shots"] >= _rq.CRITERIA["A1"]["min_shots"]].sort_values("time").copy()
        t = pd.to_datetime(D["time"])
        axs = fig.subplots(4, 1, sharex=True)
        night = D["night"].to_numpy(bool)

        def shade(ax):
            for i in range(len(D)):
                if night[i]:
                    ax.axvspan(t.iloc[i] - pd.Timedelta(minutes=15), t.iloc[i] + pd.Timedelta(minutes=15),
                               color=theme.NAVY_SOFT, linewidth=0, zorder=0)

        def pair(ax, cp, cs, ylabel, limit=None, limit_label="", log=False):
            shade(ax)
            ax.plot(t, D[cp], "o-", color=self.PAR_COLOR, ms=3.5, lw=1.2, label="parallel")
            ax.plot(t, D[cs], "s-", color=self.PERP_COLOR, ms=3.5, lw=1.2, label="perpendicular")
            for y, lab in (limit or []):
                ax.axhline(y, color=theme.TEXT_SECONDARY, ls="--", lw=0.9)
                ax.text(1.0, y, f" {lab}", transform=ax.get_yaxis_transform(), va="center", ha="left",
                        fontsize=7, color=theme.TEXT_SECONDARY)
            if log:
                ax.set_yscale("log")
            ax.set_ylabel(ylabel, fontsize=8)
            ax.grid(True, alpha=0.4)

        pair(axs[0], "par_peak_mv", "perp_peak_mv", "Analog peak\n[mV]", [(250, "B1 250")])
        pair(axs[1], "par_pmt_uA", "perp_pmt_uA", "PMT current\n[µA]", [(100, "B3 100")])
        pair(axs[2], "par_bg_photon_mhz", "perp_bg_photon_mhz", "Photon bg\n[MHz]",
             [(10, "C1 10"), (0.5, "C2 0.5")], log=True)
        shade(axs[3])
        axs[3].plot(t, D["par_snr_3km"].clip(lower=0.05), "o-", color=self.PAR_COLOR, ms=3.5, lw=1.2,
                    label="parallel at 3 km (E1)")
        axs[3].plot(t, D["perp_snr_5km"].clip(lower=0.05), "s-", color=self.PERP_COLOR, ms=3.5, lw=1.2,
                    label="perpendicular at 5 km (E2)")
        for y, lab in ((10, "E1 10"), (3, "E2 3")):
            axs[3].axhline(y, color=theme.TEXT_SECONDARY, ls="--", lw=0.9)
            axs[3].text(1.0, y, f" {lab}", transform=axs[3].get_yaxis_transform(), va="center",
                        fontsize=7, color=theme.TEXT_SECONDARY)
        axs[3].set_yscale("log"); axs[3].set_ylabel("SNR\n(per 30 m)", fontsize=8)
        axs[3].grid(True, alpha=0.4)
        axs[3].legend(loc="upper left", fontsize=7, ncol=2)
        axs[0].legend(loc="upper left", fontsize=7, ncol=2)
        axs[0].set_title("Acquisition quality over the day  (shaded = night, dashed = limit)", fontsize=9)
        import matplotlib.dates as mdates
        axs[3].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        for ax in axs:
            ax.tick_params(labelsize=7)

    def _save_png(self):
        if self._df is None or self.view.get() in self.VIEWS[:2]:
            messagebox.showinfo("Save PNG", "Switch to a figure view first."); return
        out = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")])
        if out:
            # render at a fixed, readable size rather than whatever the card is now
            fig = plt.Figure(figsize=(14, 9), dpi=150, facecolor="white", layout="constrained")
            self._draw_view(fig, self.view.get())
            self.refresh()
            fig.savefig(out, dpi=150, facecolor="white")
            self._log(f"[OK] Saved {out}")


class PlaceholderPage(ctk.CTkFrame):
    def __init__(self, master, step_label: str, description: str):
        super().__init__(master, fg_color="transparent")
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        header = PageHeader(self, title=step_label, subtitle=description,
                            badge=("Coming next phase", "navy"))
        header.grid(row=0, column=0, sticky="ew", pady=(0, 16))

        card = Card(self)
        card.grid(row=1, column=0, sticky="nsew")

        inner = ctk.CTkFrame(card.body, fg_color="transparent")
        inner.pack(expand=True)

        ctk.CTkLabel(inner, text="🚧", font=(theme.FONT_FAMILY, 56)).pack(pady=(40, 12))
        ctk.CTkLabel(
            inner, text="Migration in progress", font=theme.F_H1, text_color=theme.TEXT_PRIMARY,
        ).pack()
        ctk.CTkLabel(
            inner,
            text="This step will be ported to the new theme in the next phase.\n"
                 "All logic and outputs remain available in main.py for now.",
            font=theme.F_BODY, text_color=theme.TEXT_SECONDARY, justify="center",
        ).pack(pady=(8, 40))


# ═════════════════════════════════════════════════════════════════════════════
# Main Application
# ═════════════════════════════════════════════════════════════════════════════
class App(ctk.CTk):
    def __init__(self):
        super().__init__(fg_color=theme.APP_BG)
        self.title("LiDAR Analysis Suite")
        self.geometry("1400x880")
        self.minsize(1100, 700)

        theme.apply_matplotlib_style()

        self.app_state = AppState()

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.sidebar = Sidebar(self, on_navigate=self.show_step)
        self.sidebar.grid(row=0, column=0, sticky="nsw")

        self.content = ctk.CTkFrame(self, fg_color="transparent")
        self.content.grid(row=0, column=1, sticky="nsew", padx=24, pady=24)
        self.content.grid_columnconfigure(0, weight=1)
        self.content.grid_rowconfigure(0, weight=1)

        self.pages: Dict[str, ctk.CTkFrame] = {}
        self._current_page: Optional[str] = None

        # Real pages (all 5 steps migrated)
        self.pages["step1"] = Step1Page(self.content, self.app_state)
        self.pages["rawqc"] = RawQCPage(self.content, self.app_state)
        self.pages["step2"] = Step2Page(self.content, self.app_state)
        self.pages["step3"] = Step3Page(self.content, self.app_state)
        self.pages["step4"] = Step4Page(self.content, self.app_state)
        self.pages["step5"] = Step5Page(self.content, self.app_state)
        self.pages["step6"] = Step6Page(self.content, self.app_state)
        self.pages["step7"] = Step7Page(self.content, self.app_state)
        if _HAS_AUTORUN:
            self.pages["autorun"] = _AutoRunPage(self.content, self.app_state)
        if _HAS_PTYPE:
            self.pages["ptype"] = _ParticleTypePage(self.content, self.app_state)

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.show_step("step1")

    def _on_close(self):
        """Closing while an auto run is going asks first (and stops it)."""
        page = self.pages.get("autorun")
        if page is not None and not page.confirm_close():
            return
        self.destroy()

    @staticmethod
    def _desc_for(step_id: str) -> str:
        return {
            "step1": "Build the rmin-rmax search table from MPL data.",
            "rawqc": "Check raw Licel files against the signal-quality criteria before processing.",
            "step7": "Validate a prototype case against the Mini-MPL reference.",
            "step2": "Convert TR40 .dat files into a daily NRB profile workbook.",
            "step3": "Detect aerosol layer top (ALT) using FFT + HWCT.",
            "step4": "Display / Visualize — RTI, profile comparison, ALT overlay.",
            "step5": "Fernald/Klett inversion — aerosol backscatter, extinction, AOD.",
            "step6": "Depolarization ratio + aerosol typing from parallel / perpendicular .dat files.",
            "autorun": "Fetch new files and run every changed day through all steps, unattended.",
            "ptype": "TR40 two-axis aerosol classes and Mini-MPL particle classes against time and height.",
        }.get(step_id, "")

    def show_step(self, step_id: str):
        if step_id not in self.pages:
            return
        if self._current_page == step_id:
            return
        for sid, page in self.pages.items():
            page.grid_forget()
        self.pages[step_id].grid(row=0, column=0, sticky="nsew")
        self._current_page = step_id
        self.sidebar.set_active(step_id)
        on_show = getattr(self.pages[step_id], "on_show", None)
        if callable(on_show):
            on_show()


def main():
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
