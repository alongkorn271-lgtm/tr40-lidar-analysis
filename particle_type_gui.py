"""Particle type: aerosol / particle classes against time and height — its own sidebar page (Step 8).

ParticleTypePage is the main GUI's sidebar page "Particle type" (main_v2.py). Two sources:

* TR40 — an NRB-<day>.xlsx from the Depolarization step. It shows the two-axis classes
  (aerosol_typing.py: calibrated particle depolarization x attenuated scattering ratio) from the
  Aerosol_class sheet. Workbooks made before that sheet existed are typed on the fly from
  Depol_delta_v + NRB_co with the K in the field (default aerosol_typing.K_DEFAULT) and the
  delta_mol of the workbook's Parameters, so old days can be viewed without re-running them.
* TR40 vs Mini-MPL (matched) — the day's NRB workbook and the .nc files in the day's mpl folder on one
  grid: the MPL averaged inside each TR40 acquisition window, both in the same 30 m bins, classified with
  the same rules, plus an agreement panel (compare_data / draw_compare / render_compare_png).
* Mini-MPL — .nc files (netCDF4, never xarray) from a folder, searched recursively. Views:
  "Two-axis" (the same rules as the TR40, on the MPL's own delta, K = 1, delta_mol 0.0058), or
  SigmaMPL's own particle_type, grouped or as its 8 classes.

What SigmaMPL's classes mean (MPL year Mar 2025 – May 2026, nights; tools/alt_lab/mpl_layers.py):
they follow the volume depolarization alone (thresholds in PC.txt on the MPL PC): Molecular < 0.01 <
Clean < 0.03 < Polluted < 0.10 < Dust/ash/rain, and Cloud where the backscatter is very strong. So
"Clean" means low-depolarizing (smoke included), not clean air — the two-axis view separates amount
from shape. SigmaMPL writes the depol fill 1e-7 where co or cross is below its noise threshold
(manual p. 25); those bins are "below noise". MPL file names are UTC; the page works in local time
(UTC+7).

Nothing is loaded when the page is built (Auto run builds the whole GUI headless); files are read
only when you press Load, in a worker thread. render_png() draws the same figures without the GUI
(used by Auto run for the daily pictures).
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

import aerosol_typing as at
import bao_theme as theme
from auto_run_gui import Card, PageHeader, StatusBar, checkbox

MPL_NAME = re.compile(r"MPL_\d+_(\d{12})\.nc$")
NRB_NAME = re.compile(r"NRB-(\d{4}-\d{2}-\d{2})(.*)\.xlsx$")
UTC_OFFSET_H = 7
DEPOL_FILL_MAX = 1e-6
MPL_DELTA_MOL = 0.0058          # median delta_v of SigmaMPL's Molecular bins (MPL year)
DEFAULT_NAMES = ["WaterCloud", "MixedCloud", "Ice/dust/ash", "Rain/Dust", "Molecular", "CleanAerosol",
                 "PollutedAerosol", "Undetected"]
SIGMA_COLORS = ["#1baf7a", "#e87ba4", "#4a3aa7", "#eda100", "#e9e7e1", "#2a78d6", "#eb6834", "#6f6e69"]
GROUPS = [("Clean aerosol (δv 0.01–0.03)", "#2a78d6"), ("Polluted aerosol (δv 0.03–0.10)", "#eb6834"),
          ("Cloud", "#1baf7a"), ("Dust / ash / rain (δv > 0.10)", "#eda100"), ("Molecular", "#e9e7e1"),
          ("Below noise / undetected", "#6f6e69")]
CODE_TO_GROUP = np.array([2, 2, 3, 3, 4, 0, 1, 5])
SOURCES = ("TR40 (NRB workbook)", "Mini-MPL (.nc)", "TR40 vs Mini-MPL (matched)")
MPL_VIEWS = ("Two-axis (δp × R_att)", "SigmaMPL grouped (6)", "SigmaMPL (8 classes)")


# ── reading ───────────────────────────────────────────────────────────────────
def scan_mpl(folder: Path) -> pd.DataFrame:
    rows = []
    for p in Path(folder).rglob("MPL_*.nc"):
        m = MPL_NAME.search(p.name)
        if m:
            rows.append((p, pd.Timestamp(m.group(1)) + pd.Timedelta(hours=UTC_OFFSET_H)))
    df = pd.DataFrame(rows, columns=["path", "t_lt"])
    if df.empty:
        return df
    df = df.sort_values("t_lt").reset_index(drop=True)
    df["day"] = df.t_lt.dt.strftime("%Y-%m-%d")
    return df


def scan_tr40(folder: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(Path(folder).rglob("NRB-*.xlsx")):
        m = NRB_NAME.search(p.name)
        if m and not p.name.startswith("~$"):
            rows.append((p, f"{m.group(1)}{m.group(2)}"))
    return pd.DataFrame(rows, columns=["path", "day"])


def read_mpl(paths: List[Path]) -> Dict[str, object]:
    import netCDF4
    t, pt, dv, pb, nrb, sx, names, r = [], [], [], [], [], [], None, None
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
                raw = np.asarray(ds["range_raw"][:], float)
                pt.append(np.asarray(ds["particle_type"][0], np.int16))
                dv.append(np.asarray(ds["depolarization_ratio"][0], np.float32))
                pb.append(float(np.ravel(ds["pbls"][:])[0]))
                nrb.append(np.asarray(ds["copol_nrb"][0], np.float32))
                sx.append(np.interp(rr, raw, np.asarray(ds["crosspol_snr"][0], float), left=np.nan, right=np.nan))
        except Exception:
            continue
        t.append(pd.Timestamp(m.group(1)) + pd.Timedelta(hours=UTC_OFFSET_H))
    if not t:
        raise ValueError("no readable Mini-MPL .nc files")
    return {"source": "mpl", "t": pd.DatetimeIndex(t), "r_km": r, "ptype": np.vstack(pt), "depol": np.vstack(dv),
            "pbls": np.array(pb, float), "nrb": np.vstack(nrb), "snr_cross": np.vstack(sx),
            "names": names if names and len(names) == 8 else DEFAULT_NAMES}


def _wide(xl: "pd.ExcelFile", sheet: str):
    df = pd.read_excel(xl, sheet_name=sheet)
    r = pd.to_numeric(df.iloc[:, 0], errors="coerce").to_numpy(float)
    cols = df.columns[1:]
    t = pd.to_datetime(pd.Series([str(c) for c in cols]), errors="coerce")
    return r, pd.DatetimeIndex(t), df.iloc[:, 1:].to_numpy(float)


def read_tr40(path: Path, k: float) -> Dict[str, object]:
    """Classes from the Aerosol_class sheet, or typed now from Depol_delta_v + NRB_co (older workbooks)."""
    xl = pd.ExcelFile(path)
    note = "Aerosol_class sheet"
    if "Aerosol_class" in xl.sheet_names:
        r, t, cls = _wide(xl, "Aerosol_class")
    elif {"Depol_delta_v", "NRB_co"} <= set(xl.sheet_names):
        dmol, tail = 0.0042, False
        if "Parameters" in xl.sheet_names:
            prm = pd.read_excel(xl, sheet_name="Parameters")
            if "delta_mol" in prm and pd.notna(prm["delta_mol"].iloc[0]):
                dmol = float(prm["delta_mol"].iloc[0])
            if "perp_tail_removed" in prm and pd.notna(prm["perp_tail_removed"].iloc[0]):
                tail = bool(prm["perp_tail_removed"].iloc[0])
        if not (k and k > 0):
            raise ValueError("this workbook has no Aerosol_class sheet; set K > 0 to type it now")
        r, t, dv = _wide(xl, "Depol_delta_v")
        _, _, nco = _wide(xl, "NRB_co")
        R = at.r_att_tr40(r, nco.T).T
        cls = at.mask_low(r, at.classify(at.k_of_range(r, k, tail)[:, None] * dv, R, dmol)).astype(float)
        note = f"typed now: K {k:g}, δ_mol {dmol:g}" + (", ⊥ tail removed" if tail else "")
    else:
        raise ValueError("no Aerosol_class or Depol_delta_v + NRB_co sheet in this workbook")
    ok = pd.notna(t)
    up, lo, unc = _alt_on(t[ok], read_alt(path))
    return {"source": "tr40", "t": t[ok], "r_km": r / 1000.0, "img_t": cls[:, ok].T, "note": note,
            "alt_upper": up, "alt_lower": lo, "alt_uncertain": unc}


def read_alt(nrb_path: Path) -> Optional[pd.DataFrame]:
    """Our own aerosol layer tops for an NRB workbook: ALT-<same tag>.xlsx next to it (the ALT step's
    unguided two-layer columns ALT_upper_m / ALT_lower_m, not the MPL-guided ALT_TR40_m). None if absent."""
    f = Path(nrb_path).with_name("ALT-" + Path(nrb_path).name[4:])
    if not f.exists():
        return None
    try:
        df = pd.read_excel(f, sheet_name="ALT_results")
    except Exception:
        return None
    if "ALT_upper_m" not in df.columns:
        return None
    out = pd.DataFrame({"t": pd.to_datetime(df["Time"], errors="coerce"),
                        "upper": pd.to_numeric(df["ALT_upper_m"], errors="coerce"),
                        "lower": pd.to_numeric(df.get("ALT_lower_m"), errors="coerce")})
    # ALT_conf (pbl_engine since 2026-12-02): "uncertain" tops are drawn hollow; older workbooks have no column
    out["uncertain"] = ((df["ALT_conf"].astype(str).str.lower() == "uncertain").to_numpy()
                        if "ALT_conf" in df.columns else False)
    kept = df["two_layer_kept"] if "two_layer_kept" in df.columns else df.get("two_layer")
    out["two"] = kept.fillna(False).astype(bool).to_numpy() if kept is not None else False
    return out.dropna(subset=["t"]).reset_index(drop=True)


def _alt_on(times, alt: Optional[pd.DataFrame]):
    """(upper km, lower km where two layers are kept, uncertain flag of the upper top) on the given profile
    times; NaN / False when unmatched."""
    up, lo = np.full(len(times), np.nan), np.full(len(times), np.nan)
    unc = np.zeros(len(times), dtype=bool)
    if alt is None or alt.empty:
        return up, lo, unc
    for i, t in enumerate(times):
        j = int(np.argmin(np.abs(alt.t - t)))
        if abs(alt.t.iloc[j] - t) <= pd.Timedelta(minutes=2):
            up[i] = alt.upper.iloc[j] / 1000.0
            unc[i] = bool(alt.uncertain.iloc[j]) if "uncertain" in alt.columns else False
            if alt.two.iloc[j]:
                lo[i] = alt.lower.iloc[j] / 1000.0
    return up, lo, unc


def _draw_alt(ax, x, up, lo, unc) -> None:
    """Our ALT on a TR40 panel: upper top solid with filled points where the engine is confident (ALT_conf
    "good") and hollow points where it is "uncertain"; the lower top dashed."""
    x = np.asarray(x)
    unc = np.zeros(len(up), dtype=bool) if unc is None else np.asarray(unc, dtype=bool)
    ok = np.isfinite(up)
    ax.plot(x[ok], up[ok], "-", color="#0b0b0b", lw=1.0, alpha=0.9)
    ax.plot(x[ok & ~unc], up[ok & ~unc], "o", color="#0b0b0b", ms=3.0, ls="none")
    ax.plot(x[ok & unc], up[ok & unc], "o", mfc="white", mec="#0b0b0b", mew=0.9, ms=3.5, ls="none")
    ok = np.isfinite(lo)
    if ok.any():
        ax.plot(x[ok], lo[ok], "o--", color="#0b0b0b", ms=2.0, lw=0.9, alpha=0.8)


# ── images ────────────────────────────────────────────────────────────────────
def class_image(data: Dict[str, object], view: str, fill_as_noise: bool):
    """(image (n_time, n_range), labels, colours) for the chosen view."""
    if data["source"] == "tr40":
        return np.asarray(data["img_t"], float), list(at.CLASS_NAMES), list(at.CLASS_COLORS)
    if view == MPL_VIEWS[0]:                       # two-axis on the MPL's own delta (K = 1)
        r_m = np.asarray(data["r_km"]) * 1000.0
        dv = np.asarray(data["depol"], float)
        dv = np.where((dv > DEPOL_FILL_MAX) & (np.asarray(data["snr_cross"]) >= 3), dv, np.nan)
        R = at.r_att(r_m, np.asarray(data["nrb"], float))
        return at.classify(dv, R, MPL_DELTA_MOL).astype(float), list(at.CLASS_NAMES), list(at.CLASS_COLORS)
    code = np.clip(np.asarray(data["ptype"], int), 0, 7)
    if fill_as_noise:
        code = np.where(np.asarray(data["depol"]) <= DEPOL_FILL_MAX, 7, code)
    if view == MPL_VIEWS[1]:
        return CODE_TO_GROUP[code].astype(float), [g[0] for g in GROUPS], [g[1] for g in GROUPS]
    return code.astype(float), list(data["names"]), SIGMA_COLORS


def draw(fig, data: Dict[str, object], view: str, hmax_km: float, show_pbls: bool, fill_as_noise: bool,
         title: str) -> Dict[str, float]:
    """Draw the RTI on `fig`; returns the share (%) of each class over the plotted bins."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    import matplotlib.dates as mdates
    fig.clear()
    ax = fig.add_subplot(111)
    img, labels, colors = class_image(data, view, fill_as_noise)
    r = np.asarray(data["r_km"], float)
    keep = (r > 0) & (r <= hmax_km)
    ax.pcolormesh(data["t"], r[keep], img[:, keep].T, cmap=ListedColormap(colors), vmin=-0.5,
                  vmax=len(colors) - 0.5, shading="nearest", rasterized=True)
    line_note = ""
    if show_pbls and data["source"] == "mpl":
        pb = np.asarray(data["pbls"])
        ok = np.isfinite(pb) & (pb > 0)
        ax.plot(data["t"][ok], pb[ok], color="#0b0b0b", lw=1.0, alpha=0.85)
        line_note = " · black line = MPL pbls"
    if show_pbls and data["source"] == "tr40" and np.isfinite(data.get("alt_upper", np.array([np.nan]))).any():
        _draw_alt(ax, data["t"], data["alt_upper"], data["alt_lower"], data.get("alt_uncertain"))
        line_note = " · black = our ALT from the TR40 alone (hollow = uncertain; dashed = lower top)"
    ax.set_ylim(float(r[keep][0]), hmax_km)
    ax.set_ylabel("height (km AGL)")
    ax.set_xlabel("local time (UTC+7)" + line_note)
    span = data["t"][-1] - data["t"][0]
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M" if span <= pd.Timedelta("1D") else "%d %b %H:%M"))
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(colors, labels)], loc="upper left",
              bbox_to_anchor=(0.0, -0.16), ncol=3 if len(colors) <= 7 else 4, frameon=False, fontsize=9)
    fig.tight_layout()
    vals = img[:, keep].ravel()
    return {l: float(np.mean(vals == k) * 100) for k, l in enumerate(labels)}


def render_png(out: Path, *, tr40_workbook: Optional[Path] = None, mpl_paths: Optional[List[Path]] = None,
               k: float = at.K_DEFAULT, view: str = MPL_VIEWS[0], hmax_km: float = 6.0, title: str = "") -> Dict[str, float]:
    """The page's figure without the GUI (Agg), for Auto run's daily pictures."""
    from matplotlib.figure import Figure
    data = read_tr40(tr40_workbook, k) if tr40_workbook is not None else read_mpl(list(mpl_paths or []))
    fig = Figure(figsize=(12, 4.8), dpi=130)
    shares = draw(fig, data, view, hmax_km, True, True, title)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
    return shares


# ── TR40 vs Mini-MPL on one grid ──────────────────────────────────────────────
# The two instruments differ in time step (TR40 one ~5-min profile every ~30 min, MPL every 5 min) and range
# bin (3.75 m vs 30 m), so their class pictures are not comparable as drawn. The comparison uses the TR40's
# own acquisition windows (file time = end, duration = shots / 20 Hz): the MPL profiles inside each window
# are averaged (delta and R_att), both instruments are averaged into the same height bins, then classified
# with the same rules. Each window is drawn as one slot (up to the next profile, at most SLOT_MAX_MIN), the
# same slots in both panels; a third panel shows where the classes agree.
COMPARE_BIN_M = 30.0
SLOT_MAX_MIN = 40.0
LASER_HZ = 20.0
TR40_DELTA_MOL = 0.0042


def _bin_mean(r_m: np.ndarray, M: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Mean of M (n_range, n) over height bins; NaN where a bin holds no finite value."""
    out = np.full((edges.size - 1, M.shape[1]), np.nan)
    idx = np.digitize(r_m, edges) - 1
    for b in range(edges.size - 1):
        rows = idx == b
        if rows.any():
            with np.errstate(invalid="ignore"):
                out[b] = np.nanmean(M[rows], axis=0) if np.isfinite(M[rows]).any() else np.nan
    return out


def compare_data(nrb_path: Path, mpl_paths: List[Path], k: float = at.K_DEFAULT, bin_m: float = COMPARE_BIN_M,
                 top_m: float = 6000.0, dp_spherical: float = at.DP_SPHERICAL) -> Dict[str, object]:
    xl = pd.ExcelFile(nrb_path)
    dmol, tail = TR40_DELTA_MOL, False
    if "Parameters" in xl.sheet_names:
        prm = pd.read_excel(xl, sheet_name="Parameters")
        if "delta_mol" in prm and pd.notna(prm["delta_mol"].iloc[0]):
            dmol = float(prm["delta_mol"].iloc[0])
        if "perp_tail_removed" in prm and pd.notna(prm["perp_tail_removed"].iloc[0]):
            tail = bool(prm["perp_tail_removed"].iloc[0])
    if {"Depol_delta_v_cal", "R_att"} <= set(xl.sheet_names):
        r, t_end, dct = _wide(xl, "Depol_delta_v_cal")
        _, _, Rt = _wide(xl, "R_att")
    elif {"Depol_delta_v", "NRB_co"} <= set(xl.sheet_names):
        r, t_end, dv = _wide(xl, "Depol_delta_v")
        _, _, nco = _wide(xl, "NRB_co")
        dct = at.k_of_range(r, k, tail)[:, None] * dv
        Rt = at.r_att_tr40(r, nco.T).T
    else:
        raise ValueError("the NRB workbook has no Depol_delta_v_cal + R_att (or Depol_delta_v + NRB_co) sheets")
    ok = pd.notna(t_end)
    t_end, dct, Rt = t_end[ok], dct[:, ok], Rt[:, ok]
    shots = None
    if "QC_calibration" in xl.sheet_names:
        q = pd.read_excel(xl, sheet_name="QC_calibration")
        if {"time", "shots"} <= set(q.columns):
            s = pd.Series(pd.to_numeric(q["shots"], errors="coerce").to_numpy(), index=pd.to_datetime(q["time"]))
            shots = np.array([s.iloc[int(np.argmin(np.abs(s.index - t)))] if len(s) else np.nan for t in t_end])
    dur = pd.to_timedelta(np.where(np.isfinite(shots), shots / LASER_HZ, 300.0) if shots is not None
                          else np.full(len(t_end), 300.0), unit="s")
    t_start = t_end - dur
    M = read_mpl(mpl_paths)
    rm = np.asarray(M["r_km"], float) * 1000.0
    dvm = np.asarray(M["depol"], float)
    dvm = np.where((dvm > DEPOL_FILL_MAX) & (np.asarray(M["snr_cross"]) >= 3), dvm, np.nan)
    Rm = at.r_att(rm, np.asarray(M["nrb"], float))
    edges = np.arange(at.TYPING_RMIN_M, top_m + bin_m, bin_m)
    zc = 0.5 * (edges[:-1] + edges[1:])
    ct = at.classify(_bin_mean(r, dct, edges), _bin_mean(r, Rt, edges), dmol, dp_spherical)
    cm = np.full(ct.shape, 6, np.int8)
    pbl = np.full(len(t_end), np.nan)
    n_mpl = np.zeros(len(t_end), int)
    for i, (a, b) in enumerate(zip(t_start, t_end)):
        sel = (M["t"] >= a - pd.Timedelta(minutes=5)) & (M["t"] <= b)      # MPL stamp = start of its 5 min
        n_mpl[i] = int(sel.sum())
        if not sel.any():
            continue
        with np.errstate(invalid="ignore"):
            d_i = np.nanmean(dvm[sel], axis=0)
            R_i = np.nanmean(Rm[sel], axis=0)
        cm[:, i] = at.classify(_bin_mean(rm, d_i[:, None], edges)[:, 0], _bin_mean(rm, R_i[:, None], edges)[:, 0],
                               MPL_DELTA_MOL, dp_spherical)
        pb = np.asarray(M["pbls"])[sel]
        pb = pb[np.isfinite(pb) & (pb > 0)]
        pbl[i] = float(np.median(pb)) if pb.size else np.nan
    cm[:, n_mpl == 0] = 6
    slot_end = np.array([min(t_start[i + 1] if i + 1 < len(t_start) else t_end[i] + pd.Timedelta(minutes=SLOT_MAX_MIN),
                             t_start[i] + pd.Timedelta(minutes=SLOT_MAX_MIN)) for i in range(len(t_start))])
    alt_up, alt_lo, alt_unc = _alt_on(t_end, read_alt(nrb_path))
    return {"source": "compare", "t_start": t_start, "t_end": t_end, "slot_end": pd.DatetimeIndex(slot_end),
            "alt_upper": alt_up, "alt_lower": alt_lo, "alt_uncertain": alt_unc,
            "z_km": zc / 1000.0, "edges_km": edges / 1000.0, "cls_tr40": ct, "cls_mpl": cm, "pbls": pbl,
            "n_mpl": n_mpl, "bin_m": bin_m, "dp_spherical": dp_spherical}


def compare_stats(data: Dict[str, object], hmax_km: float) -> Dict[str, float]:
    z = np.asarray(data["z_km"]) * 1000.0
    ct, cm = data["cls_tr40"], data["cls_mpl"]
    # bins typed by both where at least one instrument sees aerosol (classes 1-4): clean air above the
    # layer agrees trivially and would inflate the score
    both = (ct != 6) & (cm != 6) & (z[:, None] <= hmax_km * 1000.0) & (np.isin(ct, (1, 2, 3, 4)) | np.isin(cm, (1, 2, 3, 4)))
    out = {"all": float(np.mean(ct[both] == cm[both]) * 100) if both.any() else np.nan, "n": int(both.sum())}
    for lo, hi in ((150, 500), (500, 1000), (1000, 2500)):
        m = both & (z[:, None] >= lo) & (z[:, None] < hi)
        out[f"{lo}-{hi}"] = float(np.mean(ct[m] == cm[m]) * 100) if m.any() else np.nan
    return out


def draw_compare(fig, data: Dict[str, object], hmax_km: float, show_pbls: bool, title: str) -> Dict[str, float]:
    """Three panels on one time / height grid: TR40, Mini-MPL in the TR40 windows, agreement."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    import matplotlib.dates as mdates
    fig.clear()
    axes = fig.subplots(3, 1, sharex=True, sharey=True)
    st = compare_stats(data, hmax_km)
    xs, xe = data["t_start"], data["slot_end"]
    X = []
    for a, b in zip(xs, xe):
        X += [a, b]
    X = pd.DatetimeIndex(X)
    y = np.asarray(data["edges_km"], float)

    def slots(C):                            # one column per slot, NaN columns for the gaps between slots
        img = np.full((C.shape[0], 2 * C.shape[1] - 1), np.nan)
        img[:, ::2] = C
        return img

    cmap = ListedColormap(at.CLASS_COLORS)
    ag = np.where((data["cls_tr40"] == 6) | (data["cls_mpl"] == 6), np.nan,
                  (data["cls_tr40"] != data["cls_mpl"]).astype(float))
    panels = [(data["cls_tr40"].astype(float), cmap, (-0.5, 6.5), "TR40"),
              (data["cls_mpl"].astype(float), cmap, (-0.5, 6.5), "Mini-MPL, averaged in the TR40 windows"),
              (ag, ListedColormap(["#cfcfcf", "#d1495b"]), (-0.5, 1.5),
               f"agreement on aerosol bins (typed by both, aerosol in at least one): same class {st['all']:.0f} % "
               f"(150-500 m {st['150-500']:.0f} % · 0.5-1 km {st['500-1000']:.0f} % · 1-2.5 km {st['1000-2500']:.0f} %)")]
    for ax, (C, cm_, (v0, v1), label) in zip(axes, panels):
        ax.set_facecolor("white")
        ax.pcolormesh(X, y, slots(C), cmap=cm_, vmin=v0, vmax=v1, shading="flat", rasterized=True)
        mid = xs + (data["t_end"] - xs) / 2
        if show_pbls and ax is axes[0]:                    # our own layer tops (TR40 alone, no MPL guide)
            up = data.get("alt_upper")
            if up is not None and np.isfinite(up).any():
                _draw_alt(ax, mid, up, data.get("alt_lower"), data.get("alt_uncertain"))
        if show_pbls and ax is axes[1]:                    # the MPL's own pbls, for reference
            ok = np.isfinite(data["pbls"])
            ax.plot(mid[ok], data["pbls"][ok], "o-", color="#6f6e69", ms=2.0, lw=0.8, alpha=0.8)
        ax.set_ylim(0, hmax_km)
        ax.set_ylabel("km AGL")
        ax.set_title(label, loc="left", fontsize=10)
        for sp in ax.spines.values():
            sp.set_visible(False)
    span = data["t_end"][-1] - data["t_start"][0]
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M" if span <= pd.Timedelta("1D") else "%d %b %H:%M"))
    axes[2].set_xlabel(f"local time (UTC+7) · same {data['bin_m']:.0f} m height bins and the TR40 acquisition windows"
                       + (" · TR40: black = our ALT (hollow = uncertain; dashed = lower) · MPL: gray = its pbls" if show_pbls else ""))
    fig.suptitle(title + f"  (δp spherical/mixed edge {data.get('dp_spherical', at.DP_SPHERICAL):g})", x=0.01, ha="left",
                 fontsize=11, fontweight="bold")
    handles = [Patch(color=c, label=l) for c, l in zip(at.CLASS_COLORS, at.CLASS_NAMES)]
    handles += [Patch(color="#cfcfcf", label="same class"), Patch(color="#d1495b", label="different class")]
    axes[2].legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, -0.32), ncol=3, frameon=False, fontsize=9)
    fig.tight_layout()
    return st


def render_compare_png(out: Path, *, tr40_workbook: Path, mpl_paths: List[Path], k: float = at.K_DEFAULT,
                       hmax_km: float = 6.0, title: str = "", dp_spherical: float = at.DP_SPHERICAL) -> Dict[str, float]:
    """TR40 vs Mini-MPL on one grid, without the GUI (Agg), for Auto run's daily pictures."""
    from matplotlib.figure import Figure
    data = compare_data(tr40_workbook, list(mpl_paths), k, dp_spherical=dp_spherical)
    fig = Figure(figsize=(12, 9.5), dpi=130)
    st = draw_compare(fig, data, hmax_km, True, title)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
    return st


# ── page ──────────────────────────────────────────────────────────────────────
class ParticleTypePage(ctk.CTkFrame):
    def __init__(self, master, app_state=None):
        super().__init__(master, fg_color="transparent")
        self.app_state = app_state
        self.files = pd.DataFrame()
        self.data: Optional[Dict[str, object]] = None
        self.day = ""
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        PageHeader(self, "Particle type",
                   "TR40: two-axis aerosol classes (calibrated δp × R_att). Mini-MPL: the same rules, or SigmaMPL's "
                   "own classes (by δ alone: \"clean\" = low-depolarizing, smoke included).").grid(
            row=0, column=0, sticky="ew", pady=(0, theme.SECTION_GAP))

        card = Card(self, "Data", "🗂")
        card.grid(row=1, column=0, sticky="ew", pady=(0, theme.SECTION_GAP))
        b = card.body
        b.grid_columnconfigure(1, weight=1)
        top = ctk.CTkFrame(b, fg_color="transparent")
        top.grid(row=0, column=0, columnspan=4, sticky="ew", pady=(0, 8))
        ctk.CTkLabel(top, text="Source", font=theme.F_SMALL, text_color=theme.TEXT_SECONDARY).pack(side="left")
        self.source_var = tk.StringVar(value=SOURCES[0])
        ctk.CTkOptionMenu(top, variable=self.source_var, values=list(SOURCES), width=200, font=theme.F_SMALL,
                          fg_color=theme.NAVY_SOFT, button_color=theme.NAVY_SOFT, text_color=theme.TEXT_PRIMARY,
                          command=lambda _v: self._source_changed()).pack(side="left", padx=(6, 16))
        ctk.CTkLabel(top, text="K (TR40 δ × K)", font=theme.F_SMALL, text_color=theme.TEXT_SECONDARY).pack(side="left")
        self.k_var = tk.StringVar(value=f"{at.K_DEFAULT:g}")
        ctk.CTkEntry(top, textvariable=self.k_var, width=70, **theme.input_style()).pack(side="left", padx=(6, 0))
        ctk.CTkLabel(top, text=" used only for workbooks without an Aerosol_class sheet", font=theme.F_TINY,
                     text_color=theme.TEXT_MUTED).pack(side="left")

        ctk.CTkLabel(b, text="Folder", font=theme.F_SMALL, text_color=theme.TEXT_SECONDARY).grid(
            row=1, column=0, sticky="w", padx=(0, 8))
        self.folder_var = tk.StringVar()
        ctk.CTkEntry(b, textvariable=self.folder_var, **theme.input_style()).grid(row=1, column=1, sticky="ew")
        ctk.CTkButton(b, text="Browse…", command=self.browse, width=100, **theme.secondary_button_style(height=34)).grid(
            row=1, column=2, padx=(8, 0))
        ctk.CTkButton(b, text="Find days", command=self.scan, width=100, **theme.secondary_button_style(height=34)).grid(
            row=1, column=3, padx=(8, 0))

        row = ctk.CTkFrame(b, fg_color="transparent")
        row.grid(row=2, column=0, columnspan=4, sticky="ew", pady=(10, 0))
        ctk.CTkLabel(row, text="Day", font=theme.F_SMALL, text_color=theme.TEXT_SECONDARY).pack(side="left")
        self.day_var = tk.StringVar(value="—")
        self.day_menu = ctk.CTkOptionMenu(row, variable=self.day_var, values=["—"], width=170, font=theme.F_SMALL,
                                          fg_color=theme.NAVY_SOFT, button_color=theme.NAVY_SOFT,
                                          text_color=theme.TEXT_PRIMARY)
        self.day_menu.pack(side="left", padx=(6, 16))
        ctk.CTkLabel(row, text="MPL view", font=theme.F_SMALL, text_color=theme.TEXT_SECONDARY).pack(side="left")
        self.view_var = tk.StringVar(value=MPL_VIEWS[0])
        ctk.CTkOptionMenu(row, variable=self.view_var, values=list(MPL_VIEWS), width=190, font=theme.F_SMALL,
                          fg_color=theme.NAVY_SOFT, button_color=theme.NAVY_SOFT, text_color=theme.TEXT_PRIMARY,
                          command=lambda _v: self.redraw()).pack(side="left", padx=(6, 16))
        ctk.CTkLabel(row, text="Top (km)", font=theme.F_SMALL, text_color=theme.TEXT_SECONDARY).pack(side="left")
        self.hmax_var = tk.StringVar(value="6")
        ctk.CTkEntry(row, textvariable=self.hmax_var, width=60, **theme.input_style()).pack(side="left", padx=(6, 16))
        self.pbls_var = tk.BooleanVar(value=True)
        checkbox(row, "ALT / pbls line", self.pbls_var).pack(side="left", padx=(0, 12))
        self.fill_var = tk.BooleanVar(value=True)
        checkbox(row, "MPL depol fill → below noise", self.fill_var).pack(side="left", padx=(0, 12))

        act = ctk.CTkFrame(b, fg_color="transparent")
        act.grid(row=3, column=0, columnspan=4, sticky="ew", pady=(10, 0))
        self.load_btn = ctk.CTkButton(act, text="Load and plot", command=self.load, width=150,
                                      **theme.primary_button_style(height=36))
        self.load_btn.pack(side="left")
        ctk.CTkButton(act, text="Save figure…", command=self.save, width=130,
                      **theme.secondary_button_style(height=36)).pack(side="left", padx=(8, 0))
        self.status = StatusBar(act)
        self.status.pack(side="left", padx=(16, 0))

        plot = Card(self, "Classes", "🧩")
        plot.grid(row=2, column=0, sticky="nsew")
        plot.body.grid_rowconfigure(0, weight=1)
        self.plot_body = plot.body
        self.fig = None
        self.canvas = None

    # -- helpers -------------------------------------------------------------
    def _is_tr40(self) -> bool:
        """True for the sources that start from an NRB workbook (TR40 alone, or TR40 vs Mini-MPL)."""
        return self.source_var.get() in (SOURCES[0], SOURCES[2])

    def _is_compare(self) -> bool:
        return self.source_var.get() == SOURCES[2]

    @staticmethod
    def _mpl_for(nrb_path: Path, day: str) -> List[Path]:
        """The day's Mini-MPL files next to the workbook: <day>/out/NRB-*.xlsx -> <day>/mpl/*.nc."""
        folder = Path(nrb_path).parent.parent / "mpl"
        files = scan_mpl(folder) if folder.is_dir() else pd.DataFrame()
        return [] if files.empty else list(files[files.day == day[:10]].path)

    def _k(self) -> float:
        try:
            return float(self.k_var.get())
        except ValueError:
            return at.K_DEFAULT

    def _ensure_canvas(self):
        if self.canvas is not None:
            return
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        self.fig = Figure(figsize=(11, 7.5), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_body)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        bar = tk.Frame(self.plot_body)
        bar.grid(row=1, column=0, sticky="ew")
        NavigationToolbar2Tk(self.canvas, bar).update()

    def _default_folder(self) -> str:
        if self.app_state is not None and getattr(self.app_state, "day_folder", None):
            sub = Path(self.app_state.day_folder) / ("out" if self._is_tr40() else "mpl")
            if sub.is_dir():
                return str(sub)
        return ""

    def on_show(self):
        if not self.folder_var.get():
            self.folder_var.set(self._default_folder())

    def _source_changed(self):
        self.files = pd.DataFrame()
        self.day_menu.configure(values=["—"])
        self.day_var.set("—")
        d = self._default_folder()
        if d:
            self.folder_var.set(d)

    def browse(self):
        d = filedialog.askdirectory(title="Folder with NRB-*.xlsx" if self._is_tr40() else "Folder with Mini-MPL .nc files")
        if d:
            self.folder_var.set(d)
            self.scan()

    def scan(self):
        folder = Path(self.folder_var.get().strip())
        if not folder.is_dir():
            self.status.set("Pick a folder", "error")
            return
        self.files = scan_tr40(folder) if self._is_tr40() else scan_mpl(folder)
        if self.files.empty:
            self.status.set("No NRB-*.xlsx found" if self._is_tr40() else "No MPL_*.nc files found", "error")
            return
        days = list(dict.fromkeys(self.files.day))
        self.day_menu.configure(values=days)
        self.day_var.set(days[-1])
        self.status.set(f"{len(self.files)} file(s) · {len(days)} day(s)", "ok")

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
        tr40, k, compare = self._is_tr40(), self._k(), self._is_compare()
        mpl_paths = self._mpl_for(paths[0], day) if compare else []
        if compare and not mpl_paths:
            self.status.set("No Mini-MPL files in this day's mpl folder", "error")
            return
        self.load_btn.configure(state="disabled")
        self.status.set("Reading the workbook and the Mini-MPL files…" if compare else
                        "Reading the workbook…" if tr40 else f"Reading {len(paths)} files…", "running")
        q: "queue.Queue" = queue.Queue()

        def work():                       # worker thread: no Tk calls here, only the queue
            try:
                q.put(("ok", compare_data(paths[0], mpl_paths, k) if compare else
                       read_tr40(paths[0], k) if tr40 else read_mpl(paths)))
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
        if self.data["source"] == "compare":
            st = draw_compare(self.fig, self.data, hmax, self.pbls_var.get(),
                              f"Particle type, TR40 vs Mini-MPL on one grid · {self.day}")
            self.canvas.draw_idle()
            self.status.set(f"Same class on aerosol bins {st['all']:.0f} % (150-500 m {st['150-500']:.0f} % · "
                            f"0.5-1 km {st['500-1000']:.0f} % · 1-2.5 km {st['1000-2500']:.0f} %)", "ok")
            return
        if self.data["source"] == "tr40":
            title = f"TR40 two-axis aerosol class · {self.day} · {len(self.data['t'])} profiles ({self.data['note']})"
        else:
            title = f"Mini-MPL · {self.view_var.get()} · {self.day} · {len(self.data['t'])} profiles"
        shares = draw(self.fig, self.data, self.view_var.get(), hmax, self.pbls_var.get(), self.fill_var.get(), title)
        self.canvas.draw_idle()
        top = sorted(shares.items(), key=lambda kv: -kv[1])[:3]
        self.status.set(" · ".join(f"{k.split(' (')[0]} {v:.0f} %" for k, v in top) + f"  (bins to {hmax:g} km)", "ok")

    def save(self):
        if self.fig is None or self.data is None:
            self.status.set("Nothing plotted yet", "error")
            return
        tag = {"tr40": "TR40", "mpl": "MPL", "compare": "TR40_vs_MPL"}[self.data["source"]]
        f = filedialog.asksaveasfilename(defaultextension=".png", initialfile=f"particle_type_{tag}_{self.day}.png",
                                         filetypes=[("PNG", "*.png"), ("PDF", "*.pdf")])
        if f:
            self.fig.savefig(f, dpi=150, bbox_inches="tight", facecolor="white")
            self.status.set(f"Saved {Path(f).name}", "ok")
