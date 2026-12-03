# -*- coding: utf-8 -*-
"""
PBL version 02 (Report-style output; robust to missing profiles / missing MPL PBL)

✅ New behavior requested by user:
1) Keep timeline intact (typically 48 profiles: 00:05, 00:35, ... 23:35)
   - If an NRB profile column is missing/incomplete (all NaN or too few valid bins)
     -> ALL outputs for that time become NaN (profile skipped).
2) If "PBL from MPL (m)" is missing / NaN / 0
   -> profile is NOT computed, outputs NaN.
3) If rmin/rmax is missing / NaN / invalid
   -> profile is NOT computed, outputs NaN.

Inputs:
- One Excel file that contains:
  * NRB wide sheet (Range(m) + profile columns)
  * rmin-rmax sheet (Time + rmin + rmax + optional PBL from MPL (m))

Outputs:
- Excel workbook with multiple sheets (same style as v01).

Note:
- Time matching is done by **HH:MM slot** (not nearest), to avoid wrongly borrowing
  rmin/rmax from adjacent slots when some slots are missing.

"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Tuple, List, Dict

import numpy as np
import pandas as pd


# -------------------------
# Defaults (keep from v01)
# -------------------------
PBL_VERSION = 3  # v3: ALT chooses the negative (falling-edge) HWCT peak = layer top
FC_CYCLES_PER_M = 0.015  # cutoff wavelength ~67 m; tuned vs MPL ALT (2026-03-26 sample, 48 profiles)
FFT_ORDER = 6
FFT_PAD_FRAC = 0.10
SMOOTH_WIN_BINS = 7
HWCT_TOL_M = 22.5  # ±22.5 m half-window

# "auto_no_mpl": ALT without any MPL window. Tuned on the five nights we have against the
# MPL PBL product (08, 09, 14, 15, 22-23 Sep 2026, 41 night profiles): a heavier low-pass
# and a wider Haar window than the MPL-guided defaults, searching 300-4000 m and taking
# the strongest falling edge. Median |ALT - MPL PBL| = 209 m (the MPL-guided mode reaches
# 90 m), so this is the fallback for slots the MPL does not cover, not a replacement.
AUTO_FC_CYCLES_PER_M = 0.010
AUTO_TOL_M = 90.0
AUTO_RMIN_M = 300.0
AUTO_RMAX_M = 4000.0
# Which falling edge to report when several qualify. SigmaMPL's own PBL detection has a
# height limit, a maximum layer thickness and a "multilayer limit" (secondary/main peak
# ratio) — manual p. 25. Tested on the five nights: the multilayer limit only decides
# which edges count as candidates, and the thickness rule never changed the answer
# (the strongest edge passes it anyway), so what is left is the choice between
# candidates. Following the previous profile (the layer moves slowly) does help:
# 209 m -> 171 m median against the MPL PBL, 78 % of profiles within 400 m.
AUTO_MULTILAYER_LIMIT = 0.30    # keep edges at least this fraction of the strongest
AUTO_CONTINUITY = 1.0           # cost per km of jump from the previous profile (0 = off)
AUTO_MAX_THICKNESS_M = 0.0      # 0 = off; layer measured from the rising edge below

# New defaults for "incomplete NRB" detection
MIN_VALID_FRAC_DEFAULT = 0.50  # if < 50% finite bins -> treat as incomplete
MIN_VALID_BINS_DEFAULT = 50    # guard for very short / broken columns


# -----------------------------------------------------------------------------
# Track A — algorithm improvements for nrb_profile ALT detection
# -----------------------------------------------------------------------------
# All five helpers are independent and optional. They only activate when the
# corresponding CLI flag / GUI checkbox is set; default behaviour matches the
# legacy fixed-window logic.

def adaptive_window_for_hour(hour: int) -> tuple:
    """Diurnal-adaptive search window for the Chiang Mai / NARIT site.

    Tropical mid-latitude convective boundary layer (CBL) over Chiang Mai shows
    a clear diurnal cycle (Janta et al. 2020; Pani et al. 2019; Lertusee &
    Sherwood 2018; long-term NARIT BL observations). Typical heights:

        Night (SBL):         100 - 500 m    (cool, stable)
        Morning growth:      200 - 1500 m   (rapid CBL expansion)
        Afternoon peak:      1500 - 2800 m  (deepest CBL)
        Evening collapse:    500 - 2000 m   (CBL shrinking)

    The function returns (rmin, rmax) windows that bracket each phase with
    a safety margin so HWCT search avoids residual aerosol layers above.

    Note: burning season (Feb–Apr) often shows lower CBL due to subsidence
    inversion; user can override these defaults via UI.
    """
    h = int(hour) % 24
    if 8 <= h < 11:       # Morning growth
        return (200.0, 2200.0)
    if 11 <= h < 16:      # CBL peak
        return (400.0, 3500.0)
    if 16 <= h < 20:      # Evening collapse
        return (200.0, 2500.0)
    return (150.0, 1500.0)  # Night SBL (20:00 - 07:59)


def peak_anchored_window(
    r_m,
    y,
    rmin_base: float,
    rmax_base: float,
    below_offset_m: float = 300.0,
    above_offset_m: float = 2500.0,
    min_width_m: float = 1000.0,
):
    """Narrow the search window around the NRB peak in the profile.

    Logic: the BL top sits ABOVE the aerosol concentration peak, at a roughly
    *fixed distance* (a few hundred metres to a couple of km) — not at a fixed
    *ratio*. A multiplicative window (peak × factor) collapses when the peak is
    near the surface (e.g. a nocturnal BL whose aerosol peaks at ~100 m), so the
    BL top at ~400 m falls outside [50, 200]. Using additive offsets keeps the
    window wide enough regardless of how low the peak sits.

        rmin = peak - below_offset_m   (trim noise just below the peak)
        rmax = peak + above_offset_m   (reach the BL top well above the peak)

    Both are clipped to the base window; a minimum width is guaranteed.

    Returns (rmin, rmax).
    """
    r_arr = np.asarray(r_m, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    mask = (r_arr >= float(rmin_base)) & (r_arr <= float(rmax_base)) & np.isfinite(y_arr)
    if not np.any(mask):
        return float(rmin_base), float(rmax_base)
    # Light smoothing for stability (boxcar 5 bins) to avoid noise spikes
    y_in = np.where(mask, y_arr, np.nan)
    win = 5
    kernel = np.ones(win, dtype=float) / win
    finite = np.isfinite(y_in)
    y_filled = np.where(finite, y_in, 0.0)
    norm = np.convolve(finite.astype(float), kernel, mode="same")
    y_smooth = np.where(
        norm > 0,
        np.convolve(y_filled, kernel, mode="same") / np.maximum(norm, 1e-9),
        np.nan,
    )
    idx_peak = int(np.nanargmax(np.where(mask, y_smooth, -np.inf)))
    r_peak = float(r_arr[idx_peak])

    rmin = max(float(rmin_base), r_peak - float(below_offset_m))
    rmax = min(float(rmax_base), r_peak + float(above_offset_m))
    # Guarantee a usable width — extend rmax if the window collapsed
    if rmax - rmin < float(min_width_m):
        rmax = min(float(rmax_base), rmin + float(min_width_m))
    if rmax <= rmin:
        # Last-resort fallback — keep the base window
        return float(rmin_base), float(rmax_base)
    return rmin, rmax


def detect_cloud_in_window(
    r_m,
    y,
    rmin: float,
    rmax: float,
    threshold: float,
    surface_bl_max_m: float = 800.0,
) -> bool:
    """Return True only when an ELEVATED cloud is present in [rmin, rmax].

    A naive "max NRB > threshold" test wrongly flags a strong surface boundary
    layer — a nocturnal BL legitimately has very high NRB right at the surface.
    That would make the engine skip exactly the profiles where ALT is easiest
    to find.

    This version flags a cloud only when an above-threshold NRB region exists
    ABOVE the surface BL zone (`surface_bl_max_m`). Surface-attached dense
    aerosol (all high-NRB bins below that height) is treated as the BL, not a
    cloud, and is NOT screened out.
    """
    if threshold is None or float(threshold) <= 0:
        return False
    r_arr = np.asarray(r_m, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    mask = (r_arr >= float(rmin)) & (r_arr <= float(rmax)) & np.isfinite(y_arr)
    if not np.any(mask):
        return False
    high = mask & (y_arr > float(threshold))
    if not np.any(high):
        return False
    # If every above-threshold bin sits within the surface BL zone, it's the
    # boundary layer itself — not a cloud.
    r_high = r_arr[high]
    if float(np.max(r_high)) <= float(surface_bl_max_m):
        return False
    return True


def nrb_cloud_cap_base(
    r_m,
    nrb,
    rmin: float,
    rmax: float,
    threshold: float,
    surface_gap_m: float = 150.0,
) -> Optional[float]:
    """Base range (m) of the lowest ELEVATED cloud in [rmin, rmax], else None.

    NRB-magnitude cloud guard for the ALT search. A cloud (water OR ice) is a
    contiguous region where normalized NRB exceeds `threshold` whose base is
    NOT surface-attached. Unlike a fixed `surface_bl_max_m`, "surface-attached"
    is defined relative to the search start (base within `surface_gap_m` of
    rmin), so a DEEP boundary layer — high NRB rising straight from the surface,
    however thick — is treated as the BL and NOT capped. Only a separated,
    elevated high-NRB layer (the classic cloud signature, including low-δ water
    clouds that the δ ice-screen misses) returns a cap height.

    Caller caps the ALT search rmax below this base so ALT = aerosol top below
    the cloud (instead of skipping the profile or grabbing the cloud edge).
    """
    if threshold is None or float(threshold) <= 0:
        return None
    r = np.asarray(r_m, dtype=float)
    y = np.asarray(nrb, dtype=float)
    mask = (r >= float(rmin)) & (r <= float(rmax)) & np.isfinite(y)
    if not np.any(mask):
        return None

    # Boxcar-3 smooth (mirror detect_cloud_layers) to suppress single-bin spikes.
    y_in = np.where(mask, y, np.nan)
    kernel = np.ones(3, dtype=float) / 3.0
    finite = np.isfinite(y_in)
    y_filled = np.where(finite, y_in, 0.0)
    norm = np.convolve(finite.astype(float), kernel, mode="same")
    y_smooth = np.where(norm > 0,
                        np.convolve(y_filled, kernel, mode="same") / np.maximum(norm, 1e-9),
                        np.nan)

    above = (y_smooth >= float(threshold)) & mask
    if not np.any(above):
        return None
    breaks = np.where(np.diff(above.astype(int)) != 0)[0] + 1
    chunks = [c for c in np.split(np.arange(len(above)), breaks)
              if c.size and bool(above[c[0]])]
    # chunks are in ascending range order; return the first ELEVATED one.
    for chunk in chunks:
        base_m = float(r[int(chunk[0])])
        if base_m <= float(rmin) + float(surface_gap_m):
            continue  # surface-attached boundary layer, not a cloud
        return base_m
    return None


def select_lowest_stable_edge(
    W,
    r_use,
    rmin: float,
    rmax: float,
    threshold_factor: float = 0.30,
):
    """Pick the lowest-altitude HWCT negative peak that crosses a threshold.

    Default behaviour (legacy) is to pick the SINGLE most-negative HWCT peak in
    the window — that often lands on a residual layer instead of the surface
    BL top. This helper instead returns the FIRST (lowest-R) statistically
    significant negative peak: |W| >= threshold_factor * max(|W_negative|).

    Returns (r_alt, W_value, mode_str).
    """
    W_arr = np.asarray(W, dtype=float)
    r_arr = np.asarray(r_use, dtype=float)
    m = np.isfinite(W_arr) & (r_arr >= float(rmin)) & (r_arr <= float(rmax))
    if not np.any(m):
        return float("nan"), float("nan"), "no_valid_hwct"
    W_win = W_arr[m]
    r_win = r_arr[m]
    w_min = float(np.nanmin(W_win))
    if w_min >= 0:
        return float("nan"), float("nan"), "no_negative_edge"
    thresh = float(threshold_factor) * w_min  # also negative
    candidates = W_win < thresh
    if not np.any(candidates):
        # No bin meets threshold — fall back to strongest peak
        idx = int(np.nanargmin(W_win))
        return float(r_win[idx]), float(W_win[idx]), "strongest_fallback"
    # Group consecutive candidate bins into chunks; pick the lowest-R chunk
    indices = np.where(candidates)[0]
    breaks = np.where(np.diff(indices) > 1)[0]
    chunks = np.split(indices, breaks + 1) if breaks.size else [indices]
    first_chunk = chunks[0]
    local_min_in_chunk = first_chunk[int(np.nanargmin(W_win[first_chunk]))]
    return float(r_win[local_min_in_chunk]), float(W_win[local_min_in_chunk]), "lowest_stable"


def detect_cloud_layers(
    r_m,
    nrb,
    threshold: float = 0.3,
    min_thickness_m: float = 100.0,
    max_layers: int = 3,
    r_min_m: float = 100.0,
    r_max_m: float = 15000.0,
):
    """Detect cloud layers from NRB profile (no inversion required).

    A cloud layer is a contiguous range bin region where smoothed NRB exceeds
    `threshold` (in normalized 0–1 units). Sharp NRB peaks above ambient aerosol
    indicate condensed water / ice (Mie scattering with very high β).

    Parameters
    ----------
    r_m : ndarray
        Range axis (m).
    nrb : ndarray
        Normalized NRB profile (0–1).
    threshold : float
        Minimum NRB value to flag as cloud (typical 0.3 — clouds usually >0.5
        but allowing 0.3 catches thin cirrus and partial layers).
    min_thickness_m : float
        Reject thin spurious peaks; require at least this thickness (m).
    max_layers : int
        Return up to N strongest cloud layers (sorted by peak NRB).
    r_min_m, r_max_m : float
        Search window — exclude near-surface noise and below ALT zone.

    Returns
    -------
    layers : list of dict
        Each dict has: base_m, top_m, peak_R_m, peak_value, thickness_m,
        rough_OD (optical depth proxy from cloud attenuation).
    """
    r_arr = np.asarray(r_m, dtype=float)
    y = np.asarray(nrb, dtype=float)
    base_mask = (r_arr >= float(r_min_m)) & (r_arr <= float(r_max_m)) & np.isfinite(y)
    if not np.any(base_mask):
        return []

    # Light smoothing (boxcar 3) to suppress single-bin spikes
    y_in = np.where(base_mask, y, np.nan)
    kernel = np.ones(3, dtype=float) / 3.0
    finite = np.isfinite(y_in)
    y_filled = np.where(finite, y_in, 0.0)
    norm = np.convolve(finite.astype(float), kernel, mode="same")
    y_smooth = np.where(
        norm > 0,
        np.convolve(y_filled, kernel, mode="same") / np.maximum(norm, 1e-9),
        np.nan,
    )

    above_thresh = (y_smooth >= float(threshold)) & base_mask

    # Find contiguous chunks of above-threshold bins
    if not np.any(above_thresh):
        return []
    chunk_breaks = np.where(np.diff(above_thresh.astype(int)) != 0)[0] + 1
    chunks = np.split(np.arange(len(above_thresh)), chunk_breaks)
    cloud_chunks = [c for c in chunks if c.size and bool(above_thresh[c[0]])]

    layers = []
    for chunk in cloud_chunks:
        if chunk.size < 2:
            continue
        i_base, i_top = int(chunk[0]), int(chunk[-1])
        base_m = float(r_arr[i_base])
        top_m = float(r_arr[i_top])
        thickness = top_m - base_m
        if thickness < float(min_thickness_m):
            continue
        peak_idx_local = int(np.nanargmax(y_smooth[chunk]))
        peak_idx = int(chunk[peak_idx_local])
        peak_R = float(r_arr[peak_idx])
        peak_val = float(y_smooth[peak_idx])

        # Rough optical depth proxy: log-ratio NRB before/after cloud
        # OD ≈ 0.5 × ln(NRB_below / NRB_above)
        # Use median of 5 bins below base and 5 above top
        below_idx = np.arange(max(0, i_base - 10), i_base)
        above_idx = np.arange(i_top + 1, min(len(y_smooth), i_top + 11))
        below_idx = below_idx[base_mask[below_idx]] if below_idx.size else below_idx
        above_idx = above_idx[base_mask[above_idx]] if above_idx.size else above_idx
        if below_idx.size >= 2 and above_idx.size >= 2:
            nrb_below = float(np.nanmedian(y_smooth[below_idx]))
            nrb_above = float(np.nanmedian(y_smooth[above_idx]))
            if nrb_below > 0 and nrb_above > 0 and nrb_below > nrb_above:
                od_rough = 0.5 * np.log(nrb_below / nrb_above)
            else:
                od_rough = float("nan")
        else:
            od_rough = float("nan")

        layers.append({
            "base_m": base_m,
            "top_m": top_m,
            "peak_R_m": peak_R,
            "peak_value": peak_val,
            "thickness_m": thickness,
            "rough_OD": od_rough,
        })

    # Sort by peak value descending; keep top max_layers
    layers.sort(key=lambda d: d["peak_value"], reverse=True)
    return layers[:int(max_layers)]


def temporal_smooth_alt(alt_series, window: int = 3, outlier_threshold_m: float = 500.0):
    """Apply rolling-median smoothing with outlier rejection on the ALT time series.

    Steps:
        1. Rolling median over `window` (centred, edge-tolerant).
        2. Replace points whose distance from the median exceeds
           `outlier_threshold_m` with the median value.

    Returns a new Series; the original is not modified.
    """
    if window is None or int(window) <= 1:
        return alt_series.copy()
    s = pd.Series(alt_series).astype(float)
    med = s.rolling(window=int(window), center=True, min_periods=1).median()
    diff = (s - med).abs()
    outliers = diff > float(outlier_threshold_m)
    out = s.copy()
    out[outliers] = med[outliers]
    return out


# -------------------------
# Helpers
# -------------------------
def _odd(k: int) -> int:
    k = int(k)
    if k <= 1:
        return 1
    return k if k % 2 == 1 else (k + 1)


def moving_average(x: np.ndarray, k: int) -> np.ndarray:
    k = _odd(k)
    if k == 1:
        return np.asarray(x, float)
    w = np.ones(k, dtype=float) / k
    return np.convolve(np.asarray(x, float), w, mode="same")


def fft_lowpass_fixed_fc(
    x: np.ndarray,
    dr: float,
    fc: float = FC_CYCLES_PER_M,
    order: int = FFT_ORDER,
    pad_frac: float = FFT_PAD_FRAC,
    pad_mode: str = "reflect",
) -> np.ndarray:
    """FFT-domain Butterworth-like low-pass with fixed cutoff in cycles/m."""
    x = np.asarray(x, float)
    n0 = x.size
    if n0 < 8 or not np.isfinite(dr) or dr <= 0:
        return x.copy()

    # If the entire signal is NaN, return it directly (avoid FFT NaN pollution cost)
    if not np.any(np.isfinite(x)):
        return np.full_like(x, np.nan, dtype=float)

    pad = int(max(1, round(float(pad_frac) * n0)))
    xpad = np.pad(x, (pad, pad), mode=pad_mode)

    n = xpad.size
    X = np.fft.rfft(xpad)
    f = np.fft.rfftfreq(n, d=dr)  # cycles/m

    H = 1.0 / np.sqrt(1.0 + (f / fc) ** (2 * order))
    H[0] = 1.0

    ypad = np.fft.irfft(X * H, n=n)
    y = ypad[pad: pad + n0]
    return np.asarray(y, float)


def falling_edges(W: np.ndarray, r_m: np.ndarray, rmin: float, rmax: float,
                  multilayer_limit: float = AUTO_MULTILAYER_LIMIT,
                  max_thickness_m: float = 0.0) -> List[Tuple[float, float]]:
    """Candidate layer tops in [rmin, rmax]: local minima of W (falling edges) that reach
    ``multilayer_limit`` x the strongest one, lowest first. With ``max_thickness_m`` an
    edge is dropped when the rising edge below it is further away than that."""
    m = np.isfinite(W) & (r_m >= float(rmin)) & (r_m <= float(rmax))
    if int(m.sum()) < 3:
        return []
    Wm, rm = np.asarray(W)[m], np.asarray(r_m)[m]
    tops, bases = [], []
    for i in range(1, Wm.size - 1):
        if Wm[i] <= Wm[i - 1] and Wm[i] <= Wm[i + 1] and Wm[i] < 0:
            tops.append((float(rm[i]), float(Wm[i])))
        elif Wm[i] >= Wm[i - 1] and Wm[i] >= Wm[i + 1] and Wm[i] > 0:
            bases.append(float(rm[i]))
    if not tops:
        return []
    strongest = min(w for _, w in tops)
    keep = [(h, w) for h, w in tops if w <= float(multilayer_limit) * strongest]
    if max_thickness_m and np.isfinite(max_thickness_m) and max_thickness_m > 0:
        thin = []
        for h, w in keep:
            below = [b for b in bases if b < h]
            if (h - (below[-1] if below else float(rmin))) <= float(max_thickness_m):
                thin.append((h, w))
        keep = thin or keep      # the thickness rule never removes the last candidate
    return keep


def pick_edge(cands: List[Tuple[float, float]], prev_m: float, continuity: float) -> float:
    """The strongest candidate, or — with continuity on and a previous answer — the one
    whose strength minus the jump from that answer scores best."""
    if not cands:
        return float("nan")
    strongest = min(w for _, w in cands)
    if not (continuity and np.isfinite(prev_m)):
        return float(min(cands, key=lambda z: z[1])[0])
    return float(min(cands, key=lambda z: (z[1] / strongest) * -1.0
                     + float(continuity) * abs(z[0] - float(prev_m)) / 1000.0)[0])


def hwct_haar_step_right_minus_left(x: np.ndarray, half_bins: int) -> np.ndarray:
    """Haar step (HWCT-like): W[i] = mean(right) - mean(left)."""
    x = np.asarray(x, float)
    n = x.size
    half = int(max(1, half_bins))

    W = np.full(n, np.nan, dtype=float)
    if n < 2 * half + 1:
        return W

    # If there are NaNs, cumsum will propagate; keep behavior consistent by refusing
    # to compute where window contains NaN (we handle mask with finite(W)).
    cs = np.cumsum(np.insert(x, 0, 0.0))
    for i in range(half, n - half):
        l0, l1 = i - half, i
        r0, r1 = i, i + half
        left_mean = (cs[l1] - cs[l0]) / (l1 - l0)
        right_mean = (cs[r1] - cs[r0]) / (r1 - r0)
        W[i] = right_mean - left_mean
    return W


def prepare_profile_for_fft(r_m: np.ndarray, y_raw: np.ndarray) -> Dict[str, np.ndarray | float | int | bool | str]:
    """Prepare a single NRB profile for FFT/HWCT.

    Strategy:
    - sort by range,
    - keep only the contiguous analysis span from the first finite point to the last finite point,
    - fill internal NaN gaps by 1-D interpolation inside that span only,
    - leave leading/trailing bins outside the usable span excluded from analysis.
    """
    r_m = np.asarray(r_m, float)
    y_raw = np.asarray(y_raw, float)

    sidx = np.argsort(r_m)
    r_sorted = r_m[sidx]
    y_sorted = y_raw[sidx]

    valid = np.isfinite(r_sorted) & np.isfinite(y_sorted)
    if not np.any(valid):
        return {
            "status": "all_nan",
            "r_sorted": r_sorted,
            "y_sorted": y_sorted,
            "r_use": np.asarray([], float),
            "y_use": np.asarray([], float),
            "first_idx": None,
            "last_idx": None,
            "trim_leading_bins": int(len(y_sorted)),
            "trim_trailing_bins": 0,
            "internal_nan_filled": 0,
            "analysis_bins_used": 0,
            "analysis_range_max_m": np.nan,
        }

    valid_idx = np.where(valid)[0]
    first_idx = int(valid_idx[0])
    last_idx = int(valid_idx[-1])

    r_use = r_sorted[first_idx:last_idx + 1].astype(float, copy=True)
    y_use = y_sorted[first_idx:last_idx + 1].astype(float, copy=True)

    finite_use = np.isfinite(y_use)
    internal_nan_filled = int((~finite_use).sum())

    if not np.any(finite_use):
        return {
            "status": "all_nan",
            "r_sorted": r_sorted,
            "y_sorted": y_sorted,
            "r_use": np.asarray([], float),
            "y_use": np.asarray([], float),
            "first_idx": first_idx,
            "last_idx": last_idx,
            "trim_leading_bins": first_idx,
            "trim_trailing_bins": int(len(y_sorted) - 1 - last_idx),
            "internal_nan_filled": internal_nan_filled,
            "analysis_bins_used": 0,
            "analysis_range_max_m": np.nan,
        }

    if internal_nan_filled > 0:
        x_good = r_use[finite_use]
        y_good = y_use[finite_use]
        if x_good.size < 2:
            return {
                "status": "too_few_points",
                "r_sorted": r_sorted,
                "y_sorted": y_sorted,
                "r_use": np.asarray([], float),
                "y_use": np.asarray([], float),
                "first_idx": first_idx,
                "last_idx": last_idx,
                "trim_leading_bins": first_idx,
                "trim_trailing_bins": int(len(y_sorted) - 1 - last_idx),
                "internal_nan_filled": internal_nan_filled,
                "analysis_bins_used": int(x_good.size),
                "analysis_range_max_m": float(np.nanmax(x_good)) if x_good.size else np.nan,
            }
        y_use = np.interp(r_use, x_good, y_good).astype(float)

    return {
        "status": "ok",
        "r_sorted": r_sorted,
        "y_sorted": y_sorted,
        "r_use": r_use,
        "y_use": y_use,
        "first_idx": first_idx,
        "last_idx": last_idx,
        "trim_leading_bins": first_idx,
        "trim_trailing_bins": int(len(y_sorted) - 1 - last_idx),
        "internal_nan_filled": internal_nan_filled,
        "analysis_bins_used": int(len(r_use)),
        "analysis_range_max_m": float(np.nanmax(r_use)) if len(r_use) else np.nan,
    }


def denoise_profile_preserve_shape(
    r_m: np.ndarray,
    y_raw: np.ndarray,
    fc: float,
    order: int,
    pad_frac: float,
) -> Tuple[np.ndarray, Dict[str, np.ndarray | float | int | bool | str]]:
    """Denoise one profile while preserving original length/order.

    The denoised signal is only written back into the valid analysis span. Bins outside
    that span remain NaN.
    """
    prep = prepare_profile_for_fft(r_m, y_raw)
    y_out = np.full_like(np.asarray(y_raw, float), np.nan, dtype=float)

    if prep["status"] != "ok" or int(prep["analysis_bins_used"]) < 8:
        return y_out, prep

    r_use = np.asarray(prep["r_use"], float)
    y_use = np.asarray(prep["y_use"], float)
    dr = float(np.nanmedian(np.diff(r_use)))
    if not np.isfinite(dr) or dr <= 0:
        return y_out, prep

    y_dn = fft_lowpass_fixed_fc(y_use, dr=dr, fc=fc, order=order, pad_frac=pad_frac)

    first_idx = int(prep["first_idx"])
    last_idx = int(prep["last_idx"])
    sidx = np.argsort(np.asarray(r_m, float))
    y_sorted_out = np.full_like(np.asarray(y_raw, float), np.nan, dtype=float)
    y_sorted_out[first_idx:last_idx + 1] = y_dn

    inv = np.empty_like(sidx)
    inv[sidx] = np.arange(len(sidx))
    y_out = y_sorted_out[inv]
    return y_out, prep


def read_nrb_wide_excel(path: Path, sheet: str) -> Tuple[np.ndarray, List[pd.Timestamp], np.ndarray, List[str]]:
    """Reads a wide NRB table: col0=Range(m), col1..=profiles (datetime-like headers)."""
    df = pd.read_excel(path, sheet_name=sheet)
    df = df.dropna(axis=0, how="all").dropna(axis=1, how="all")
    if df.empty or df.shape[1] < 2:
        raise ValueError(f"NRB sheet '{sheet}' is empty or not wide-format (need Range + profiles).")

    range_col = df.columns[0]
    r_m = pd.to_numeric(df[range_col], errors="coerce").to_numpy(float)
    keep = np.isfinite(r_m)
    df = df.loc[keep].copy()
    r_m = r_m[keep].astype(float)

    prof_cols = list(df.columns[1:])
    raw_colnames = [str(c) for c in prof_cols]

    times: List[pd.Timestamp] = []
    for c in prof_cols:
        t = pd.to_datetime(c, errors="coerce")
        if pd.isna(t):
            t = pd.to_datetime(str(c).strip(), errors="coerce")
        if pd.isna(t):
            raise ValueError(f"Cannot parse profile column header as datetime: {c!r}")
        times.append(pd.Timestamp(t))

    mat = df[prof_cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    return r_m, times, mat, raw_colnames


def read_rmin_rmax_excel(path: Path, sheet: str = "rmin-rmax") -> pd.DataFrame:
    """
    Reads rmin-rmax table.

    Required columns (case-insensitive): Time, rmin, rmax
    Optional: "PBL from MPL (m)" (any column containing both 'pbl' and 'mpl')

    IMPORTANT (v02): keep rows even if rmin/rmax/MPL-PBL are NaN.
    Only Time is required.
    """
    df = pd.read_excel(path, sheet_name=sheet)
    df = df.dropna(axis=0, how="all").dropna(axis=1, how="all")
    if df.empty:
        raise ValueError(f"Sheet '{sheet}' is empty.")

    cols = {str(c).strip().lower(): c for c in df.columns}

    def pick(*cands: str) -> Optional[str]:
        for k in cands:
            if k in cols:
                return cols[k]
        return None

    time_col = pick("time", "datetime", "date time", "timestamp")
    rmin_col = pick("rmin", "rmin_m", "rmin (m)", "r min", "rmin(m)")
    rmax_col = pick("rmax", "rmax_m", "rmax (m)", "r max", "rmax(m)")

    mpl_col = None
    for key, orig in cols.items():
        # Accept both old PBL naming and new ALT naming.
        if (("pbl" in key or "alt" in key) and "mpl" in key) or key in {"alt_mpl_m", "pbl_mpl_m"}:
            mpl_col = orig
            break

    if time_col is None:
        raise ValueError("rmin-rmax sheet must have a 'Time' column (case-insensitive).")

    # Build output with missing columns allowed (filled as NaN)
    use_cols = [time_col]
    if rmin_col:
        use_cols.append(rmin_col)
    if rmax_col:
        use_cols.append(rmax_col)
    if mpl_col:
        use_cols.append(mpl_col)

    out = df[use_cols].copy()
    out[time_col] = pd.to_datetime(out[time_col], errors="coerce")
    if rmin_col:
        out[rmin_col] = pd.to_numeric(out[rmin_col], errors="coerce")
    else:
        out["__rmin__"] = np.nan
        rmin_col = "__rmin__"
    if rmax_col:
        out[rmax_col] = pd.to_numeric(out[rmax_col], errors="coerce")
    else:
        out["__rmax__"] = np.nan
        rmax_col = "__rmax__"

    if mpl_col:
        out[mpl_col] = pd.to_numeric(out[mpl_col], errors="coerce")
    else:
        out["__mpl__"] = np.nan
        mpl_col = "__mpl__"

    out = out.dropna(subset=[time_col]).sort_values(time_col)
    out = out.rename(columns={time_col: "Time", rmin_col: "rmin", rmax_col: "rmax", mpl_col: "PBL from MPL (m)"})

    # slot for robust matching
    out["Slot"] = out["Time"].dt.strftime("%H:%M")

    # keep last if duplicate slot
    out = out.dropna(subset=["Slot"]).drop_duplicates(subset=["Slot"], keep="last")

    # ensure order
    out = out[["Time", "Slot", "PBL from MPL (m)", "rmin", "rmax"]]
    return out


def compute_pbl_for_profile(
    r_m: np.ndarray,
    y_raw: np.ndarray,
    rmin: float,
    rmax: float,
    fc: float,
    order: int,
    pad_frac: float,
    smooth_win: int,
    tol_m: float,
) -> Dict[str, float]:
    """Compute HWCT peaks inside [rmin,rmax] and choose per v01 rule."""
    r_m = np.asarray(r_m, float)
    y_raw = np.asarray(y_raw, float)

    all_nan = not np.any(np.isfinite(y_raw))
    prep = prepare_profile_for_fft(r_m, y_raw)

    if prep["status"] != "ok" or int(prep["analysis_bins_used"]) < 8:
        return {
            "dr": np.nan,
            "NRB_all_nan": all_nan,
            "PBL_pos_m": np.nan, "HWCT_peak_pos": np.nan,
            "PBL_neg_m": np.nan, "HWCT_peak_neg": np.nan,
            "Chosen_mode": "none",
            "PBL_TR40_m": np.nan, "HWCT_peak_chosen": np.nan,
            "Analysis_status": str(prep["status"]),
            "Analysis_bins_used": int(prep["analysis_bins_used"]),
            "Analysis_range_max_m": float(prep["analysis_range_max_m"]) if np.isfinite(prep["analysis_range_max_m"]) else np.nan,
            "Trim_leading_bins": int(prep["trim_leading_bins"]),
            "Trim_trailing_bins": int(prep["trim_trailing_bins"]),
            "Internal_nan_filled": int(prep["internal_nan_filled"]),
        }

    r_use = np.asarray(prep["r_use"], float)
    y_use = np.asarray(prep["y_use"], float)

    dr = float(np.nanmedian(np.diff(r_use)))
    if not np.isfinite(dr) or dr <= 0:
        return {
            "dr": np.nan,
            "NRB_all_nan": all_nan,
            "PBL_pos_m": np.nan, "HWCT_peak_pos": np.nan,
            "PBL_neg_m": np.nan, "HWCT_peak_neg": np.nan,
            "Chosen_mode": "none",
            "PBL_TR40_m": np.nan, "HWCT_peak_chosen": np.nan,
            "Analysis_status": "invalid_dr",
            "Analysis_bins_used": int(prep["analysis_bins_used"]),
            "Analysis_range_max_m": float(prep["analysis_range_max_m"]) if np.isfinite(prep["analysis_range_max_m"]) else np.nan,
            "Trim_leading_bins": int(prep["trim_leading_bins"]),
            "Trim_trailing_bins": int(prep["trim_trailing_bins"]),
            "Internal_nan_filled": int(prep["internal_nan_filled"]),
        }

    # Per Brooks (2003) and standard WCT/HWCT methodology, apply a single
    # low-pass step (FFT) before the wavelet transform; an additional moving
    # average would over-smooth and shift real BL edge features.
    y_dn = fft_lowpass_fixed_fc(y_use, dr=dr, fc=fc, order=order, pad_frac=pad_frac)

    half_bins = int(max(1, round(float(tol_m) / dr)))
    W = hwct_haar_step_right_minus_left(y_dn, half_bins)

    mask = np.isfinite(W) & (r_use >= float(rmin)) & (r_use <= float(rmax))
    if not np.any(mask):
        return {
            "dr": dr,
            "NRB_all_nan": all_nan,
            "PBL_pos_m": np.nan, "HWCT_peak_pos": np.nan,
            "PBL_neg_m": np.nan, "HWCT_peak_neg": np.nan,
            "Chosen_mode": "none",
            "PBL_TR40_m": np.nan, "HWCT_peak_chosen": np.nan,
            "Analysis_status": "no_valid_hwct_in_window",
            "Analysis_bins_used": int(prep["analysis_bins_used"]),
            "Analysis_range_max_m": float(prep["analysis_range_max_m"]) if np.isfinite(prep["analysis_range_max_m"]) else np.nan,
            "Trim_leading_bins": int(prep["trim_leading_bins"]),
            "Trim_trailing_bins": int(prep["trim_trailing_bins"]),
            "Internal_nan_filled": int(prep["internal_nan_filled"]),
        }

    r_win = r_use[mask]
    W_win = W[mask]

    pos_mask = W_win > 0
    if np.any(pos_mask):
        jpos = int(np.nanargmax(W_win))
        pbl_pos = float(r_win[jpos])
        peak_pos = float(W_win[jpos])
    else:
        pbl_pos = np.nan
        peak_pos = np.nan

    jneg = int(np.nanargmin(W_win))
    pbl_neg = float(r_win[jneg])
    peak_neg = float(W_win[jneg])

    # ALT (aerosol layer top) is where backscatter drops with height. With
    # W = mean(upper) - mean(lower), that falling edge is the most NEGATIVE
    # peak of W. Prefer it; fall back to the positive (rising) edge only when
    # the window contains no negative W at all.
    if np.any(W_win < 0):
        chosen_mode = "negative"
        pbl = pbl_neg
        peak = peak_neg
    else:
        chosen_mode = "positive"
        pbl = pbl_pos
        peak = peak_pos

    return {
        "dr": dr,
        "NRB_all_nan": all_nan,
        "PBL_pos_m": pbl_pos, "HWCT_peak_pos": peak_pos,
        "PBL_neg_m": pbl_neg, "HWCT_peak_neg": peak_neg,
        "Chosen_mode": chosen_mode,
        "PBL_TR40_m": pbl, "HWCT_peak_chosen": peak,
        "Analysis_status": "ok",
        "Analysis_bins_used": int(prep["analysis_bins_used"]),
        "Analysis_range_max_m": float(prep["analysis_range_max_m"]) if np.isfinite(prep["analysis_range_max_m"]) else np.nan,
        "Trim_leading_bins": int(prep["trim_leading_bins"]),
        "Trim_trailing_bins": int(prep["trim_trailing_bins"]),
        "Internal_nan_filled": int(prep["internal_nan_filled"]),
    }


def _profile_validity(y: np.ndarray, min_valid_frac: float, min_valid_bins: int) -> Tuple[bool, float, int]:
    y = np.asarray(y, float)
    n = int(y.size)
    k = int(np.isfinite(y).sum())
    frac = (k / n) if n > 0 else 0.0
    ok = (k >= int(min_valid_bins)) and (frac >= float(min_valid_frac))
    return ok, float(frac), int(k)



def _empty_profile_result(reason: str, r_m: np.ndarray, y_raw: np.ndarray, dr_global: float) -> Dict[str, float]:
    """Return a result dict with the same keys as compute_pbl_for_profile(), filled with NaN."""
    prep = prepare_profile_for_fft(r_m, y_raw)
    return {
        "dr": dr_global,
        "NRB_all_nan": not np.any(np.isfinite(y_raw)),
        "PBL_pos_m": np.nan,
        "HWCT_peak_pos": np.nan,
        "PBL_neg_m": np.nan,
        "HWCT_peak_neg": np.nan,
        "Chosen_mode": "skipped",
        "PBL_TR40_m": np.nan,
        "HWCT_peak_chosen": np.nan,
        "Analysis_status": f"skipped:{reason}",
        "Analysis_bins_used": int(prep["analysis_bins_used"]),
        "Analysis_range_max_m": float(prep["analysis_range_max_m"]) if np.isfinite(prep["analysis_range_max_m"]) else np.nan,
        "Trim_leading_bins": int(prep["trim_leading_bins"]),
        "Trim_trailing_bins": int(prep["trim_trailing_bins"]),
        "Internal_nan_filled": int(prep["internal_nan_filled"]),
    }


def _valid_window(rmin: float, rmax: float) -> bool:
    return np.isfinite(rmin) and np.isfinite(rmax) and float(rmax) > float(rmin)


# -----------------------------------------------------------------------------
# Depolarization support (Track 2) — optional aid to ALT detection
# -----------------------------------------------------------------------------
def load_depol_profiles(path: Path, sheet: str = "Depol_delta_v"):
    """Read a depol workbook -> (range_grid, {slot_HHMM: delta_v array})."""
    df = pd.read_excel(path, sheet_name=sheet)
    r = pd.to_numeric(df.iloc[:, 0], errors="coerce").to_numpy(float)
    out: Dict[str, np.ndarray] = {}
    for c in df.columns[1:]:
        ts = pd.to_datetime(c, errors="coerce")
        slot = ts.strftime("%H:%M") if pd.notna(ts) else str(c)
        out[slot] = pd.to_numeric(df[c], errors="coerce").to_numpy(float)
    return r, out


def load_snr_profiles(path: Path, sheet: str = "SNR"):
    """Read an SNR sheet (Range(m) + timestamp columns) from the NRB/depol
    workbook -> (range_grid, {slot_HHMM: snr array}). Same wide layout as the
    NRB profile, so the columns line up slot-for-slot."""
    df = pd.read_excel(path, sheet_name=sheet)
    r = pd.to_numeric(df.iloc[:, 0], errors="coerce").to_numpy(float)
    out: Dict[str, np.ndarray] = {}
    for c in df.columns[1:]:
        ts = pd.to_datetime(c, errors="coerce")
        slot = ts.strftime("%H:%M") if pd.notna(ts) else str(c)
        out[slot] = pd.to_numeric(df[c], errors="coerce").to_numpy(float)
    return r, out


def load_saturation_states(path: Path, sheet: str = "Saturation_par"):
    """Read Step 2's saturation flags (Range(m) + timestamp columns) -> (range, {slot: states}).

    States (nrb_engine): 0 ok, 1 analog replaced by photon, 2 analog clipped AND
    photon saturated, 3 analog recovering with the photon beyond its linear range,
    4 photon beyond the dead-time model. 2 and 4 carry no valid estimate, so the
    layer search must not see them as atmosphere."""
    df = pd.read_excel(path, sheet_name=sheet)
    r = pd.to_numeric(df.iloc[:, 0], errors="coerce").to_numpy(float)
    out: Dict[str, np.ndarray] = {}
    for c in df.columns[1:]:
        ts = pd.to_datetime(c, errors="coerce")
        slot = ts.strftime("%H:%M") if pd.notna(ts) else str(c)
        out[slot] = pd.to_numeric(df[c], errors="coerce").to_numpy(float)
    return r, out


def snr_trusted_top_m(r_m, snr, snr_min=3.0, smooth_bins=15):
    """Contiguous SNR-trusted-range top [m] from a SMOOTHED SNR profile (rolling
    median): walk UP from the peak-SNR bin until the smoothed SNR drops below
    snr_min. Mirrors nrb_engine.snr_trusted_top so the ALT cap matches the gate.
    Smoothing ignores the ~25% of daytime noise bins that randomly exceed 3σ."""
    r = np.asarray(r_m, float)
    s = np.asarray(snr, float)
    valid = np.isfinite(s) & np.isfinite(r)
    if not valid.any():
        return np.nan
    sm = pd.Series(np.where(valid, s, np.nan)).rolling(
        max(1, int(smooth_bins)), center=True,
        min_periods=max(3, int(smooth_bins) // 2)).median().to_numpy()
    ok = np.isfinite(sm) & (sm >= float(snr_min))
    if not ok.any():
        return np.nan
    core = int(np.nanargmax(np.where(np.isfinite(sm), sm, -np.inf)))
    if not ok[core]:
        return np.nan
    top = float(r[core])
    for i in range(core, len(r)):
        if not ok[i]:
            break
        top = float(r[i])
    return top


def depol_ice_cloud_base(r_m, delta, rmin, rmax, ice_thr, surface_bl_max_m=800.0):
    """Lowest range in (rmin,rmax] above the surface BL where delta_v exceeds
    `ice_thr` (ice cloud / strongly non-spherical). Returns that range or None.
    Used to cap the ALT search window below an overlying cloud."""
    r = np.asarray(r_m, float)
    d = np.asarray(delta, float)
    m = (r >= float(rmin)) & (r <= float(rmax)) & (r > float(surface_bl_max_m)) \
        & np.isfinite(d) & (d > float(ice_thr))
    if not np.any(m):
        return None
    return float(np.min(r[m]))


def compute_depol_alt(r_m, delta, rmin, rmax, fc, order, pad_frac, tol_m):
    """Independent ALT estimate from the depol profile: the aerosol top is the
    most-negative HWCT peak of delta_v (delta falls from aerosol value in the
    BL to molecular above). Returns range [m] or NaN."""
    prep = prepare_profile_for_fft(r_m, delta)
    if prep["status"] != "ok" or int(prep["analysis_bins_used"]) < 8:
        return np.nan
    r_use = np.asarray(prep["r_use"], float)
    y_use = np.asarray(prep["y_use"], float)
    dr = float(np.nanmedian(np.diff(r_use)))
    if not np.isfinite(dr) or dr <= 0:
        return np.nan
    y_dn = fft_lowpass_fixed_fc(y_use, dr=dr, fc=fc, order=order, pad_frac=pad_frac)
    half = int(max(1, round(float(tol_m) / dr)))
    W = hwct_haar_step_right_minus_left(y_dn, half)
    mask = np.isfinite(W) & (r_use >= float(rmin)) & (r_use <= float(rmax))
    if not np.any(mask):
        return np.nan
    W_win = W[mask]
    r_win = r_use[mask]
    if not np.any(W_win < 0):
        return np.nan
    return float(r_win[int(np.nanargmin(W_win))])


# -----------------------------------------------------------------------------
# Two layer tops + the depolarization of each layer (optional, --two_layer)
# Tuned offline in tools/alt_lab (adapt_lab.py, two_top.py, delta_p.py; Nov 2026 against the
# Mini-MPL PBL): the upper top with the height-adaptive Haar window scored 108 -> 156 m median
# |Δ| (tuning -> check days) against 187 -> 441 m for the plain profile track.
# -----------------------------------------------------------------------------
TWO_LAYER_RMIN_M = 300.0
TWO_LAYER_RMAX_M = 4000.0
UPPER_FC, UPPER_K, UPPER_AMIN_M, UPPER_AMAX_M, UPPER_ML = 0.005, 0.5, 100.0, 750.0, 0.7
LOWER_FC, LOWER_TOL_M, LOWER_ML = 0.010, 250.0, 0.5
TWO_LAYER_MIN_SEP_M = 300.0     # closer tops = one layer
LAYER_DELTA_RMIN_M = 450.0      # delta below ~450 m is not trusted (the parallel chain reads low)
LAYER_R_MIN = 1.3               # delta_p only where aerosol dominates enough to be stable
DEPOL_ALT_RMIN_M = 450.0        # same reason: ALT_depol_m used to lock onto that near-range drop


def hwct_haar_step_adaptive(x: np.ndarray, r_m: np.ndarray, k: float,
                            amin_m: float, amax_m: float) -> np.ndarray:
    """Haar step W[i] = mean(right) - mean(left) with a half-window that grows with height,
    a(h) = clip(k*h, amin_m, amax_m). Near the ends the window shrinks symmetrically to fit
    (NaN when even amin_m/2 does not fit), so shallow layers are not lost the way a wide
    fixed window loses everything below its own width.
    The half-window is a FRACTIONAL number of bins (the cumulative sum is interpolated), so W
    changes smoothly with height. Until 2026-11-30 it was rounded to whole bins: the window then
    grew one bin every 2*dr, W got a saw-tooth with false minima, and the highest-edge rule piled
    up just below h = 2*amax_m (TR40 Nov: 76/550 upper tops at 1495 m; tools/alt_lab/ripple_check.py)."""
    x = np.asarray(x, float)
    r = np.asarray(r_m, float)
    n = x.size
    W = np.full(n, np.nan)
    if n < 5:
        return W
    dr = float(np.nanmedian(np.diff(r)))
    i = np.arange(n, dtype=float)
    nb = np.clip(k * r, amin_m, amax_m) / dr
    fit = np.minimum(nb, np.minimum(i, n - i))
    ok = fit >= max(2.0, amin_m / dr / 2)
    cs = np.concatenate([[0.0], np.cumsum(x)])
    grid = np.arange(n + 1, dtype=float)
    ii, ff = i[ok], fit[ok]
    c0, cp, cm = np.interp(ii, grid, cs), np.interp(ii + ff, grid, cs), np.interp(ii - ff, grid, cs)
    W[ok] = (cp - c0) / ff - (c0 - cm) / ff
    return W


def _lowpassed(r_m, y_raw, fc, order, pad_frac):
    prep = prepare_profile_for_fft(r_m, y_raw)
    if prep["status"] != "ok" or int(prep["analysis_bins_used"]) < 8:
        return None
    ru = np.asarray(prep["r_use"], float)
    yu = np.asarray(prep["y_use"], float)
    dr = float(np.nanmedian(np.diff(ru)))
    return ru, fft_lowpass_fixed_fc(yu, dr=dr, fc=fc, order=order, pad_frac=pad_frac), dr


def two_layer_tops(r_m, y_raw, rmin, rmax, order=FFT_ORDER, pad_frac=FFT_PAD_FRAC) -> Tuple[float, float]:
    """(lower top, upper top) [m] inside [rmin, rmax].
    upper = the highest falling edge >= 70 % of the strongest, height-adaptive Haar window
    lower = the lowest falling edge >= 50 % of the strongest, fixed 250 m Haar window"""
    upper = lower = np.nan
    s = _lowpassed(r_m, y_raw, UPPER_FC, order, pad_frac)
    if s is not None:
        W = hwct_haar_step_adaptive(s[1], s[0], UPPER_K, UPPER_AMIN_M, UPPER_AMAX_M)
        c = falling_edges(W, s[0], rmin, rmax, multilayer_limit=UPPER_ML)
        if c:
            upper = float(max(h for h, _ in c))
    s = _lowpassed(r_m, y_raw, LOWER_FC, order, pad_frac)
    if s is not None:
        W = hwct_haar_step_right_minus_left(s[1], int(max(1, round(LOWER_TOL_M / s[2]))))
        c = falling_edges(W, s[0], rmin, rmax, multilayer_limit=LOWER_ML)
        if c:
            lower = float(min(h for h, _ in c))
    return lower, upper


def layer_depol_stats(r_m, delta, nrb, lower, upper, delta_mol, snr_perp=None) -> Dict[str, float]:
    """Median delta_v of layer 1 (450 m .. lower-100), layer 2 (lower+100 .. upper-100) and the
    free troposphere (upper+200 .. upper+700), from bins with SNR_perp >= 3 when given; plus the
    attenuated scattering ratio R_att (NRB / beta_mol, = 1 at 4.5-5.5 km) and the particle depol
      delta_p = [(1+dm) dv R - dm (1+dv)] / [(1+dm) R - (1+dv)]   (bins with R_att >= 1.3).
    R_att ignores extinction (reads ~1.2-1.3x the Fernald ratio), so delta_p here is for comparing
    layers; the absolute delta is only as good as the depol calibration."""
    from fernald_engine import molecular_backscatter_532
    r = np.asarray(r_m, float)
    dv = np.asarray(delta, float)
    two = bool(np.isfinite(lower) and np.isfinite(upper) and upper - lower > TWO_LAYER_MIN_SEP_M)
    out = {"two_layer": two}
    att = np.asarray(nrb, float) / molecular_backscatter_532(r)
    ref = (r >= 4500.0) & (r <= 5500.0) & np.isfinite(att)
    R = att / np.nanmedian(att[ref]) if ref.sum() > 20 and np.nanmedian(att[ref]) > 0 else np.full_like(r, np.nan)
    good = np.isfinite(dv)
    if snr_perp is not None:
        good &= np.asarray(snr_perp, float) >= 3.0
    top1 = lower if two else upper
    spans = {"layer1": (LAYER_DELTA_RMIN_M, top1 - 100.0),
             "layer2": (lower + 100.0, upper - 100.0) if two else (np.nan, np.nan),
             "free": (upper + 200.0, upper + 700.0)}
    for name, (a, b) in spans.items():
        m = good & (r >= a) & (r <= b) if np.isfinite(a) and np.isfinite(b) else np.zeros_like(good)
        out[f"{name}_delta_v"] = float(np.median(dv[m])) if m.sum() >= 10 else np.nan
        if name == "free":
            continue
        mr = m & np.isfinite(R) & (R >= LAYER_R_MIN)
        out[f"{name}_R_att"] = float(np.median(R[mr])) if mr.sum() >= 10 else np.nan
        if mr.sum() >= 10:
            dm, d, RR = float(delta_mol), dv[mr], R[mr]
            out[f"{name}_delta_p"] = float(np.median(((1 + dm) * d * RR - dm * (1 + d)) / ((1 + dm) * RR - (1 + d))))
        else:
            out[f"{name}_delta_p"] = np.nan
    return out


# How far to trust ALT_upper_m, decided from the profile itself (no MPL, no manual pick; tools/alt_lab/
# alt_decide.py, Nov 2026). Every falling edge >= CONF_ML_MIN of the strongest is a candidate h, with
#   s = edge strength W(h)/min W, f = share of the aerosol excess (R_att - 1)+ between 150 m and the window top
#   that lies below h, a = aerosol left above (median excess over h+100..h+600 m / over h-400..h-100 m, <= 1),
#   score = sqrt(s) * f * (1 - a).
# ALT_conf = "good" when the chosen top has f >= CONF_SHARE_MIN, a <= CONF_ABOVE_MAX and a score at least
# CONF_MARGIN_MIN x the best other candidate; else "uncertain". Nov 2026: good 43 % of tops, 112 m from the
# usable Mini-MPL PBL, against 164 m for the uncertain ones (f and a alone: 57 % good, 117 m vs 177 m).
CONF_ML_MIN, CONF_SHARE_MIN, CONF_ABOVE_MAX, CONF_MARGIN_MIN = 0.3, 0.6, 0.5, 1.5


def alt_confidence(r_m, y_raw, upper, rmin, rmax, order=FFT_ORDER, pad_frac=FFT_PAD_FRAC) -> Dict[str, object]:
    """ALT_conf ("good" / "uncertain" / "none"), ALT_share_below, ALT_aerosol_above and ALT_edge_margin for
    the upper top (see CONF_* above)."""
    out = {"ALT_conf": "none", "ALT_share_below": np.nan, "ALT_aerosol_above": np.nan, "ALT_edge_margin": np.nan}
    if not np.isfinite(upper):
        return out
    s_ = _lowpassed(r_m, y_raw, UPPER_FC, order, pad_frac)
    if s_ is None:
        return out
    W = hwct_haar_step_adaptive(s_[1], s_[0], UPPER_K, UPPER_AMIN_M, UPPER_AMAX_M)
    cands = falling_edges(W, s_[0], rmin, rmax, multilayer_limit=CONF_ML_MIN)
    if not cands:
        return out
    import aerosol_typing as _at
    r = np.asarray(r_m, float)
    R = _at.r_att_tr40(r, np.asarray(y_raw, float)[None, :])[0]
    ex = np.clip(np.nan_to_num(R - 1.0, nan=0.0), 0, None)
    win = (r >= 150.0) & (r <= rmax)
    total = float(np.trapezoid(ex[win], r[win])) if win.sum() > 2 else np.nan
    wmin = min(w for _, w in cands)
    rows = []
    for h, w in cands:
        below = (r >= 150.0) & (r <= h)
        f = float(np.trapezoid(ex[below], r[below]) / total) if total and total > 0 and below.sum() > 2 else 0.0
        with np.errstate(invalid="ignore"):
            up = np.nanmedian(ex[(r >= h + 100) & (r <= h + 600)])
            dn = np.nanmedian(ex[(r >= h - 400) & (r <= h - 100)])
        a = float(np.clip(up / dn, 0, 1)) if np.isfinite(dn) and dn > 0 and np.isfinite(up) else 1.0
        s = float(w / wmin)
        rows.append((h, f, a, np.sqrt(s) * f * (1 - a)))
    k = int(np.argmin([abs(h - upper) for h, *_ in rows]))
    if abs(rows[k][0] - upper) > 1.0:              # the upper top is always one of these candidates
        return out
    others = [x[3] for i, x in enumerate(rows) if i != k]
    rival = max(others) if others else 0.0
    # no rival edge (or none with a positive score): the margin test passes; the cell stays blank, because an
    # infinite ratio would be written as the text "inf" into a numeric column
    margin = rows[k][3] / rival if rival > 0 else np.nan
    margin_ok = (not rival > 0) or margin >= CONF_MARGIN_MIN
    f, a = rows[k][1], rows[k][2]
    out.update(ALT_share_below=f, ALT_aerosol_above=a, ALT_edge_margin=float(margin),
               ALT_conf="good" if (f >= CONF_SHARE_MIN and a <= CONF_ABOVE_MAX and margin_ok) else "uncertain")
    return out


TWO_LAYER_COLS = ["ALT_lower_m", "ALT_upper_m", "two_layer", "layer1_delta_v", "layer2_delta_v", "free_delta_v",
                  "layer1_R_att", "layer2_R_att", "layer1_delta_p", "layer2_delta_p",
                  "ALT_conf", "ALT_share_below", "ALT_aerosol_above", "ALT_edge_margin"]


# -----------------------------------------------------------------------------
# What each layer is, by time of day, + continuity (with --two_layer; roadmap S5)
# Rules worked out in tools/alt_lab/s5_labels.py (Nov 2026). The periods follow the sun at the
# site, so they move with the season; the offsets are first guesses for re-tuning with the
# Dec–Apr Mini-MPL data (roadmap S6). There is no independent PBL reference yet (roadmap S8),
# so the night and morning choices rest on boundary-layer physics, not on a score.
# -----------------------------------------------------------------------------
SITE_LAT_DEG, SITE_LON_DEG, SITE_UTC_OFFSET_H = 18.853054, 98.958545, 7.0   # TR40 file header (NARIT-CM)
NIGHT_UNTIL_SUNRISE_H = 2.0     # the new mixed layer is not seen above 300 m until ~2 h after sunrise
TWO_LAYER_ENTER_M = 500.0       # smoothed tops this far apart start a two-layer run ...
TWO_LAYER_STAY_M = 300.0        # ... which lasts until they come closer than this (hysteresis)
CONT_GAP_MIN = 45.0             # profiles further apart than this start a new run
LAYER_GAP_REL = 0.15            # backscatter climbs >= 15 % again above its minimum between the tops
LAYER_GAP_MIN_SEP_M = 200.0


def sun_times(day, lat: float = SITE_LAT_DEG, lon: float = SITE_LON_DEG,
              utc_offset_h: float = SITE_UTC_OFFSET_H):
    """(sunrise, solar noon, sunset) of a local date as local timestamps (NOAA approximation,
    good to ~2 min; sunrise/sunset at the standard -0.833 deg)."""
    d = pd.Timestamp(day).normalize()
    g = 2.0 * np.pi / 365.0 * (d.dayofyear - 1)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    noon = 720.0 - 4.0 * lon - eqt + 60.0 * utc_offset_h
    phi = np.radians(lat)
    ha = np.degrees(np.arccos(np.clip(np.cos(np.radians(90.833)) / (np.cos(phi) * np.cos(decl))
                                      - np.tan(phi) * np.tan(decl), -1.0, 1.0)))
    m = pd.Timedelta(minutes=1)
    return d + (noon - 4.0 * ha) * m, d + noon * m, d + (noon + 4.0 * ha) * m


def day_period(t) -> str:
    """'night' (sunset .. sunrise + 2 h), 'morning' (.. solar noon) or 'afternoon' (.. sunset)."""
    t = pd.Timestamp(t)
    rise, noon, sset = sun_times(t)
    if t < rise + pd.Timedelta(hours=NIGHT_UNTIL_SUNRISE_H) or t >= sset:
        return "night"
    return "morning" if t < noon else "afternoon"


def layer_gap_rise(r_m, y_raw, lower, upper, order=FFT_ORDER, pad_frac=FFT_PAD_FRAC) -> float:
    """How far the backscatter climbs again above its minimum between the two tops, as a fraction
    of that minimum (low-passed like the lower top). >= LAYER_GAP_REL = cleaner air between the
    layers, i.e. the upper layer is detached from the lower one."""
    if not (np.isfinite(lower) and np.isfinite(upper) and upper - lower >= LAYER_GAP_MIN_SEP_M):
        return np.nan
    s = _lowpassed(r_m, y_raw, LOWER_FC, order, pad_frac)
    if s is None:
        return np.nan
    m = (s[0] >= lower) & (s[0] <= upper)
    if m.sum() < 5:
        return np.nan
    y = s[1][m]
    k = int(np.argmin(y))
    return float(y[k:].max() / y[k] - 1.0) if y[k] > 0 else np.nan


def _median3(x: np.ndarray) -> np.ndarray:
    """Centred 3-point running median that skips NaN (keeps steps, drops one-profile spikes)."""
    x = np.asarray(x, float)
    out = np.full_like(x, np.nan)
    for i in range(x.size):
        w = x[max(0, i - 1):i + 2]
        w = w[np.isfinite(w)]
        if np.isfinite(x[i]) and w.size:
            out[i] = float(np.median(w))
    return out


def two_layer_continuity(times, lower, upper) -> np.ndarray:
    """Two-layer state with memory: the tops are median-filtered over 3 profiles within a run
    (gaps > CONT_GAP_MIN start a new run); a run of two layers starts when the filtered tops are
    >= TWO_LAYER_ENTER_M apart and ends when they come closer than TWO_LAYER_STAY_M.
    Times must be sorted."""
    t = pd.to_datetime(pd.Series(times)).reset_index(drop=True)
    lo, up = np.asarray(lower, float), np.asarray(upper, float)
    run = (t.diff() > pd.Timedelta(minutes=CONT_GAP_MIN)).cumsum().to_numpy()
    lo_s, up_s = np.full_like(lo, np.nan), np.full_like(up, np.nan)
    for g in np.unique(run):
        i = run == g
        lo_s[i], up_s[i] = _median3(lo[i]), _median3(up[i])
    sep = up_s - lo_s
    state = np.zeros(lo.size, bool)
    for i in range(lo.size):
        prev = state[i - 1] if i and run[i] == run[i - 1] else False
        state[i] = bool(np.isfinite(sep[i]) and (sep[i] >= TWO_LAYER_ENTER_M or (prev and sep[i] >= TWO_LAYER_STAY_M)))
    return state


def label_layers(period: str, two: bool, gap_rise: float, lower: float, upper: float,
                 unmerged: bool = False) -> Dict[str, object]:
    """Name the layers and pick the boundary-layer top for one profile.
      night     two: near_surface + residual -> PBL = lower top (aerosol trapped near the ground)
                one: residual                -> PBL not seen (under 300 m or not separable)
      morning   two: mixed + residual        -> PBL = lower top (mixed layer growing under the residual layer)
      afternoon two: mixed + mixed           -> PBL = upper top (one mixed layer with an inner step)
                two, unmerged: as morning    -> the morning's two layers have not merged yet
      any       one (day): mixed             -> PBL = the top
    An upper layer with cleaner air below it (gap_rise >= LAYER_GAP_REL) is 'elevated' instead and
    PBL = lower top. RL_top_m = top of the residual layer when there is one."""
    top = upper if np.isfinite(upper) else lower
    out = {"layer1_label": "", "layer2_label": "", "PBL_m": np.nan, "RL_top_m": np.nan, "PBL_rule": "no_top"}
    if not np.isfinite(top):
        return out
    if not (two and np.isfinite(lower) and np.isfinite(upper)):
        if period == "night":
            out.update(layer1_label="residual", RL_top_m=top, PBL_rule="night_one_layer")
        else:
            out.update(layer1_label="mixed", PBL_m=top, PBL_rule=f"{period}_one_layer")
        return out
    elevated = bool(np.isfinite(gap_rise) and gap_rise >= LAYER_GAP_REL)
    l1 = "near_surface" if period == "night" else "mixed"
    if elevated:
        out.update(layer1_label=l1, layer2_label="elevated", PBL_m=lower, PBL_rule=f"{period}_lower_elevated")
    elif period == "afternoon" and not unmerged:
        out.update(layer1_label="mixed", layer2_label="mixed", PBL_m=upper, PBL_rule="afternoon_upper")
    else:
        out.update(layer1_label=l1, layer2_label="residual", PBL_m=lower, RL_top_m=upper,
                   PBL_rule=f"{period}_lower" + ("_unmerged" if period == "afternoon" else ""))
    return out


UNMERGED_MAX_DROP_M = 300.0     # a daytime mixed layer does not shrink; a bigger drop = an inner step


def _unmerged_after_noon(times, periods, kept, lower) -> np.ndarray:
    """True for afternoon profiles inside a two-layer run that started before solar noon and has
    not been broken since (no one-layer profile, no gap > CONT_GAP_MIN): the growing mixed layer
    has not reached the residual-layer top yet, so the switch to the upper top waits for the merge
    instead of happening at the clock time. Ends early if the lower top falls more than
    UNMERGED_MAX_DROP_M below its highest value in the run (then it is not the growing layer)."""
    t = pd.to_datetime(pd.Series(times)).reset_index(drop=True)
    lo = np.asarray(lower, float)
    out = np.zeros(len(t), bool)
    growing, top_max = False, np.nan
    for i in range(len(t)):
        cont = i > 0 and kept[i] and kept[i - 1] and t[i] - t[i - 1] <= pd.Timedelta(minutes=CONT_GAP_MIN)
        if not kept[i]:
            growing = False
        elif not cont:
            growing, top_max = periods[i] != "afternoon", lo[i]
        elif np.isfinite(lo[i]):
            top_max = np.nanmax([top_max, lo[i]])
            if lo[i] < top_max - UNMERGED_MAX_DROP_M:
                growing = False
        out[i] = bool(kept[i] and periods[i] == "afternoon" and growing)
    return out


S5_COLS = ["day_period", "two_layer_kept", "layer_gap_rise", "layer1_label", "layer2_label",
           "PBL_m", "RL_top_m", "PBL_rule"]


def apply_layer_rules(df: pd.DataFrame) -> pd.DataFrame:
    """Add the S5 columns to an ALT table that has Time, ALT_lower_m, ALT_upper_m, layer_gap_rise."""
    if df.empty or "ALT_lower_m" not in df:
        return df
    df = df.sort_values("Time").reset_index(drop=True)
    df["day_period"] = [day_period(t) for t in df["Time"]]
    df["two_layer_kept"] = two_layer_continuity(df["Time"], df["ALT_lower_m"], df["ALT_upper_m"])
    unm = _unmerged_after_noon(df["Time"], df["day_period"].to_numpy(), df["two_layer_kept"].to_numpy(),
                               df["ALT_lower_m"].to_numpy())
    lab = [label_layers(p, k, g, lo, up, u) for p, k, g, lo, up, u in
           zip(df["day_period"], df["two_layer_kept"], df["layer_gap_rise"], df["ALT_lower_m"], df["ALT_upper_m"], unm)]
    for c in ("layer1_label", "layer2_label", "PBL_m", "RL_top_m", "PBL_rule"):
        df[c] = [d[c] for d in lab]
    return df


def _definitions_sheet(args) -> pd.DataFrame:
    """What each reported height means — ours and the MPL's are different products."""
    rows = [
        ("ALT_TR40_m", "ของเรา (TR40)",
         "Aerosol Layer Top — ยอดชั้นละอองลอย: ความสูงที่ NRB ลดลงแรงที่สุด หาจากยอดลบของ "
         "Haar wavelet covariance (HWCT) บน NRB ที่กรองด้วย FFT low-pass แล้ว",
         f"fc={args.fc} cycles/m, Haar half-window={args.tol_m} m, mode={args.detection_mode}",
         "m AGL", "ผลิตภัณฑ์หลักของโครงการ ใช้รายงานและเขียน paper"),
        ("PBL_TR40_m", "ของเรา (ชื่อเดิม)", "ค่าเดียวกับ ALT_TR40_m ทุกประการ เก็บไว้เพื่อไม่ให้ไฟล์เก่าพัง",
         "-", "m AGL", "อย่าใช้ชื่อนี้ในรายงานใหม่ — คำว่า PBL สงวนไว้เรียกผลิตภัณฑ์ของ MPL"),
        ("PBL_MPL_m", "ของ Mini-MPL",
         "Planetary Boundary Layer height ที่ SigmaMPL คำนวณเอง (wavelet + PBL Height Limit + "
         "Max PBL Thickness + Multilayer Limit — คู่มือ SigmaMPL หน้า 25) อ่านจากตัวแปร pbls ในไฟล์ .nc",
         "ค่าพารามิเตอร์ของเขาไม่เปิดเผยในไฟล์", "m AGL",
         "ใช้เป็นข้อมูลอ้างอิงและเป็นหน้าต่างค้นหา (rmin/rmax = PBL ± 300 m) ไม่ใช่ค่าที่เราต้องไล่ตาม"),
        ("ALT_same_method_MPL_m", "ข้อมูลของ MPL + วิธีของเรา",
         "รัน ALT ของเราบน NRB ของ MPL เอง ด้วยค่าตั้งและหน้าต่างชุดเดียวกับข้อมูลเรา",
         "เหมือนแถวแรก", "m AGL",
         "ใช้แยกความต่างของเครื่องออกจากความต่างของอัลกอริทึม"),
        ("Delta_ALT_ours_minus_MPLdata_m", "ส่วนต่าง",
         "ALT_TR40_m − ALT_same_method_MPL_m", "-", "m",
         "อัลกอริทึมเดียวกัน จึงเหลือเฉพาะความต่างของเครื่อง (คืน 22–23 ก.ย. 2569: 99 m)"),
        ("Delta_ALT_selected_minus_MPL_m", "ส่วนต่าง",
         "ALT_TR40_m − PBL_MPL_m", "-", "m",
         "ปนทั้งความต่างของเครื่องและของอัลกอริทึม (คืน 22–23 ก.ย. 2569: 72 m)"),
        ("ALT_depol_m", "ของเรา (δ)",
         "ขอบที่ δ_v ลดลงแรงที่สุด (ยอดชั้นละอองลอยจาก δ)",
         f"หาเหนือ {getattr(args, 'depol_alt_rmin', DEPOL_ALT_RMIN_M):g} m", "m AGL",
         "ก่อน 30/11/2569 ค้นจากช่วงล่าง จึงค้างที่ ~401 m (∥ อ่านต่ำช่วงล่าง ทำให้ δ ล่างสูงผิด)"),
    ]
    if getattr(args, "two_layer", False):
        rows += [
            ("ALT_lower_m", "ของเรา (สองชั้น)",
             "ยอดชั้นล่าง: ขอบลดลงตัวแรกจากพื้นที่แรง ≥ 50 % ของขอบแรงสุด",
             f"Haar {LOWER_TOL_M:g} m, fc {LOWER_FC}, {TWO_LAYER_RMIN_M:g}–{TWO_LAYER_RMAX_M:g} m (ตัดที่ SNR/เมฆ)", "m AGL",
             "ตอนเช้า = ชั้นผสมที่กำลังโต · มี 2 ชั้นราวครึ่งหนึ่งของโปรไฟล์ (พ.ย. 2569)"),
            ("ALT_upper_m", "ของเรา (สองชั้น)",
             "ยอดละอองลอยบนสุด: ขอบสูงสุดที่แรง ≥ 70 % ของขอบแรงสุด หน้าต่าง Haar ปรับตามความสูง",
             f"ครึ่งหน้าต่าง = {UPPER_K} × ความสูง ({UPPER_AMIN_M:g}–{UPPER_AMAX_M:g} m), fc {UPPER_FC}", "m AGL",
             "ใกล้ PBL ของ MPL ที่สุด (พ.ย. 2569: median |Δ| 108–156 m)"),
            ("two_layer", "ของเรา (สองชั้น)", f"True = ยอดสองค่าห่างกัน > {TWO_LAYER_MIN_SEP_M:g} m", "-", "-", ""),
            ("ALT_conf", "ของเรา (ความมั่นใจ)",
             "ความน่าเชื่อถือของ ALT_upper_m ตัดสินจากโปรไฟล์เอง (ไม่ใช้ MPL): good / uncertain / none",
             f"good = ละอองใต้ยอด ≥ {CONF_SHARE_MIN:.0%} · เหลือเหนือยอด ≤ {CONF_ABOVE_MAX:.0%} · "
             f"คะแนนขอบนี้ ≥ {CONF_MARGIN_MIN:g} เท่าของขอบอื่น", "-",
             "พ.ย. 2569: good 43 % ของยอด ต่างจาก MPL 112 m · uncertain ต่าง 164 m"),
            ("ALT_share_below", "ของเรา (ความมั่นใจ)",
             "สัดส่วนละออง (R_att − 1) ระหว่าง 150 m ถึงยอดหน้าต่าง ที่อยู่ใต้ ALT_upper_m", "", "0–1", ""),
            ("ALT_aerosol_above", "ของเรา (ความมั่นใจ)",
             "ละอองที่เหลือเหนือยอด: median (R_att − 1) ที่ +100..+600 m ÷ ที่ −400..−100 m (สูงสุด 1)", "", "0–1",
             "น้อย = เหนือยอดสะอาด"),
            ("ALT_edge_margin", "ของเรา (ความมั่นใจ)",
             "คะแนนของขอบที่เลือก ÷ คะแนนสูงสุดของขอบอื่น (คะแนน = √ความแรง × สัดส่วนใต้ยอด × (1 − เหนือยอด))",
             "", "-", "≥ 1.5 = ขอบนี้เด่นชัด · ว่าง = ไม่มีขอบอื่นให้เทียบ (ผ่านเกณฑ์นี้)"),
            ("layer1_delta_v / layer2_delta_v / free_delta_v", "ของเรา (δ)",
             "median δ_v ของชั้นล่าง (450 m ถึงยอดล่าง), ชั้นบน (ยอดล่าง→ยอดบน), เหนือชั้น (ยอดบน+200 ถึง +700 m)",
             "เฉพาะช่องที่ SNR ⊥ ≥ 3", "-",
             "ค่าสัมบูรณ์ต่ำกว่า MPL ~3.3 เท่า (ปัญหาคาลิเบรต) — ใช้เปรียบเทียบระหว่างชั้น"),
            ("layer1_R_att / layer2_R_att", "ของเรา",
             "อัตราส่วนการกระเจิงแบบลดทอน NRB/β_mol (=1 ที่ 4.5–5.5 km) = ปริมาณละอองลอยโดยประมาณ",
             "ไม่แก้การลดทอน (สูงกว่าค่า Fernald ~1.2–1.3 เท่า)", "-", ""),
            ("layer1_delta_p / layer2_delta_p", "ของเรา (δ)",
             "particle depol ของแต่ละชั้นจาก δ_v และ R_att — แยก 'ชนิด' ออกจาก 'ปริมาณ'",
             f"δ_mol จากไฟล์ depol · ช่องที่ R_att ≥ {LAYER_R_MIN}", "-",
             "ใช้เปรียบเทียบระหว่างชั้น; ค่าสัมบูรณ์รอคาลิเบรต δ"),
            ("day_period", "ของเรา (S5)",
             "ช่วงเวลาตามดวงอาทิตย์ที่สถานี: night = ตกดิน → ขึ้น + 2 ชม. · morning = ถึงเที่ยงสุริยะ · "
             "afternoon = ถึงตกดิน",
             f"พิกัดจากหัวไฟล์ TR40 ({SITE_LAT_DEG:.3f} N, {SITE_LON_DEG:.3f} E) · สูตร NOAA", "-",
             "เลื่อนตามฤดูเอง · ระยะ +2 ชม. เป็นค่าตั้งต้น ปรับด้วยข้อมูล MPL ธ.ค.–เม.ย. (S6)"),
            ("two_layer_kept", "ของเรา (S5)",
             "สถานะสองชั้นหลังกรองความต่อเนื่อง: กรองยอดด้วย median 3 โปรไฟล์ เริ่มเมื่อห่าง ≥ "
             f"{TWO_LAYER_ENTER_M:g} m และคงอยู่จนห่าง < {TWO_LAYER_STAY_M:g} m",
             f"ช่วงห่าง > {CONT_GAP_MIN:g} นาที เริ่มนับใหม่", "-",
             "พ.ย. 2569: สลับไปมาระหว่างโปรไฟล์ติดกันลดจาก 28 % เหลือ 9 %"),
            ("layer_gap_rise", "ของเรา (S5)",
             "NRB ไต่ขึ้นใหม่เหนือจุดต่ำสุดระหว่างยอดล่างกับยอดบน (สัดส่วนของจุดต่ำสุด)",
             f"≥ {LAYER_GAP_REL:g} = มีอากาศใสกว่าคั่น → ชั้นบนลอยแยก (elevated)", "-",
             "ครึ่งหนึ่งของโปรไฟล์สองชั้นเป็น 0 (ฝุ่นจางลงเรื่อยๆ ไม่มีช่องว่าง)"),
            ("layer1_label / layer2_label", "ของเรา (S5)",
             "ชื่อชั้น: mixed = ชั้นผสม · residual = ชั้นค้างจากกลางวัน · near_surface = ชั้นใกล้พื้นตอนกลางคืน · "
             "elevated = ชั้นลอยแยก",
             "ตามช่วงเวลา + two_layer_kept + layer_gap_rise", "-",
             "elevated ยังเป็นแค่เกณฑ์ทางรูปทรง — δ_p ยังยืนยันไม่ได้ (รอคาลิเบรต)"),
            ("PBL_m", "ของเรา (S5)",
             "ยอดชั้นขอบเขต: กลางคืน/เช้า สองชั้น = ยอดล่าง · บ่าย = ยอดบน (หรือยอดล่างถ้าสองชั้นของช่วงเช้ายังไม่รวมกัน "
             "หรือชั้นบนลอยแยก) · ชั้นเดียว = ยอดนั้น · กลางคืนชั้นเดียว = ว่าง (PBL ต่ำกว่า 300 m มองไม่เห็น)",
             "เป็นค่าใดค่าหนึ่งของ ALT_lower_m / ALT_upper_m เสมอ", "m AGL",
             "ไม่ใช่ปริมาณเดียวกับ PBL ของ MPL ตอนกลางคืน/เช้า — MPL รายงานยอดชั้นค้าง (= RL_top_m) · "
             "ยังไม่มีค่าอ้างอิงอิสระมาตัดสิน (S8)"),
            ("RL_top_m", "ของเรา (S5)", "ยอดชั้นค้าง (กลางคืน และเช้าที่ชั้นผสมยังไม่ถึงยอด)", "-", "m AGL",
             "พ.ย. 2569: ห่างจาก PBL ของ MPL median 80–115 m"),
            ("PBL_rule", "ของเรา (S5)",
             "กฎที่ใช้เลือก PBL_m: <ช่วง>_lower / afternoon_upper / <ช่วง>_one_layer / <ช่วง>_lower_elevated / "
             "afternoon_lower_unmerged / no_top",
             f"สองชั้นของช่วงเช้าหยุดตามยอดล่างเมื่อยอดล่างลดลง > {UNMERGED_MAX_DROP_M:g} m", "-", ""),
        ]
    return pd.DataFrame(rows, columns=["คอลัมน์", "มาจาก", "นิยาม", "ค่าตั้งที่ใช้", "หน่วย", "หมายเหตุ"])


def main():
    ap = argparse.ArgumentParser(description="ALT report-style (Excel inputs + multi-sheet outputs).")
    ap.add_argument("--nrb", required=True, help="NRB Excel file path")
    ap.add_argument("--sheet", required=True, help="NRB profile sheet name (wide format)")
    ap.add_argument("--rminrmax_sheet", default="rmin-rmax", help="rmin-rmax sheet name (default: rmin-rmax)")
    ap.add_argument("--out", default="ALT_output.xlsx", help="Output Excel file name")

    ap.add_argument("--fc", type=float, default=FC_CYCLES_PER_M)
    ap.add_argument("--order", type=int, default=FFT_ORDER)
    ap.add_argument("--pad_frac", type=float, default=FFT_PAD_FRAC)
    ap.add_argument("--smooth_win", type=int, default=SMOOTH_WIN_BINS)
    ap.add_argument("--tol_m", type=float, default=HWCT_TOL_M)

    ap.add_argument("--min_valid_frac", type=float, default=MIN_VALID_FRAC_DEFAULT,
                    help="If finite bins / total bins < this => treat NRB profile as incomplete and skip")
    ap.add_argument("--min_valid_bins", type=int, default=MIN_VALID_BINS_DEFAULT,
                    help="Minimum number of finite bins required to compute")

    ap.add_argument(
        "--detection_mode",
        choices=["mpl_guided", "nrb_profile", "dual", "auto_no_mpl"],
        default="dual",
        help=(
            "mpl_guided = search only inside MPL-derived rmin/rmax; "
            "nrb_profile = search inside fixed NRB profile range; "
            "dual = calculate both and use MPL-guided as selected result if available; "
            "auto_no_mpl = no MPL at all: own low-pass/Haar window over a fixed range"
        ),
    )
    ap.add_argument("--auto_fc", type=float, default=AUTO_FC_CYCLES_PER_M,
                    help="auto_no_mpl: FFT cutoff [cycles/m]")
    ap.add_argument("--auto_tol_m", type=float, default=AUTO_TOL_M,
                    help="auto_no_mpl: Haar half-window [m]")
    ap.add_argument("--auto_rmin", type=float, default=AUTO_RMIN_M,
                    help="auto_no_mpl: bottom of the search range [m]")
    ap.add_argument("--auto_rmax", type=float, default=AUTO_RMAX_M,
                    help="auto_no_mpl: top of the search range [m]")
    # Same-method comparison: our ALT is an aerosol-layer top from the Haar wavelet
    # covariance of NRB; SigmaMPL's PBL comes from its own wavelet settings (manual
    # p. 25), so their numbers answer different questions. Running OUR detector on the
    # MPL's own NRB gives the like-for-like number, with their PBL kept as a reference.
    ap.add_argument("--auto_multilayer_limit", type=float, default=AUTO_MULTILAYER_LIMIT,
                    help="auto_no_mpl: keep edges at least this fraction of the strongest")
    ap.add_argument("--auto_continuity", type=float, default=AUTO_CONTINUITY,
                    help="auto_no_mpl: cost per km of jump from the previous profile (0 = off)")
    ap.add_argument("--auto_max_thickness", type=float, default=AUTO_MAX_THICKNESS_M,
                    help="auto_no_mpl: maximum layer thickness [m] (0 = off)")
    ap.add_argument("--mpl_nrb", default="",
                    help="Excel with the MPL NRB (same detector run on it for comparison)")
    ap.add_argument("--mpl_nrb_sheet", default="copol_nrb_norm",
                    help="sheet holding the MPL NRB (Range(m) + HH:MM columns)")
    ap.add_argument("--profile_rmin", type=float, default=0.0,
                    help="Lower range limit for independent NRB-profile ALT mode")
    ap.add_argument("--profile_rmax", type=float, default=4000.0,
                    help="Upper range limit for independent NRB-profile ALT mode")

    # ── Track A improvements (nrb_profile mode) ─────────────────────────────
    ap.add_argument("--adaptive_window", action="store_true",
                    help="Use diurnal-adaptive rmin/rmax for nrb_profile mode (Chiang Mai/NARIT tuned)")
    ap.add_argument("--peak_anchored", action="store_true",
                    help="Narrow nrb_profile window around NRB peak before HWCT")
    ap.add_argument("--cloud_screen_threshold", type=float, default=0.0,
                    help="If max NRB inside window > this (in normalized units), mark as cloudy and skip "
                         "(0 = disabled, typical 0.5-0.7)")
    ap.add_argument("--lowest_edge", action="store_true",
                    help="Multi-layer selection: prefer lowest stable HWCT negative peak instead of strongest")
    ap.add_argument("--lowest_edge_thr_factor", type=float, default=0.30,
                    help="Threshold factor for lowest-edge selection (fraction of strongest |W|)")
    ap.add_argument("--temporal_smooth_window", type=int, default=0,
                    help="Median-smooth ALT time series over N slots after detection (0 = disabled)")
    ap.add_argument("--temporal_smooth_outlier_m", type=float, default=500.0,
                    help="Outlier threshold for temporal smoothing (m); points beyond this are replaced")

    # ── Cloud detection (Track 3) ───────────────────────────────────────────
    ap.add_argument("--cloud_detect", action="store_true",
                    help="Run cloud layer detection on each profile (outputs Cloud_results sheet)")
    ap.add_argument("--cloud_threshold", type=float, default=0.3,
                    help="NRB threshold (normalized 0-1) for cloud detection (default 0.3)")
    ap.add_argument("--cloud_min_thickness_m", type=float, default=100.0,
                    help="Minimum cloud layer thickness in meters (default 100 m)")
    ap.add_argument("--cloud_max_layers", type=int, default=3,
                    help="Max number of cloud layers to report per profile (default 3)")
    ap.add_argument("--cloud_search_rmin", type=float, default=100.0,
                    help="Lower range bound for cloud search (m, default 100)")
    ap.add_argument("--cloud_search_rmax", type=float, default=15000.0,
                    help="Upper range bound for cloud search (m, default 15000)")
    ap.add_argument("--nrb_cloud_cap", action="store_true",
                    help="Cap the ALT search below the lowest ELEVATED NRB cloud "
                         "(catches water + ice clouds; primary cloud guard so ALT "
                         "is not mistaken for a cloud edge). Uses --cloud_threshold.")
    ap.add_argument("--cloud_cap_method", choices=("v2", "legacy"), default="v2",
                    help="Cloud detector behind --nrb_cloud_cap and --cloud_detect. "
                         "v2 (default): layer_classifier.detect_clouds — a >=4x signal "
                         "jump within 300 m with signal-derived SNR, works in daylight. "
                         "legacy: normalised-NRB threshold (--cloud_threshold). On five "
                         "independent days v2 gave 89 %% correct cloud/no-cloud calls vs "
                         "78 %%, 3 false alarms vs 32, and ALT within 339 m of MPL at "
                         "night (legacy cap: 434 m, on 60 of 106 profiles).")
    ap.add_argument("--nrb_cloud_surface_gap_m", type=float, default=150.0,
                    help="A high-NRB layer with base within this gap of the search "
                         "start is the surface BL (any depth), not a cloud (default 150 m)")

    # ── Depolarization aid (Track 2, optional) ──────────────────────────────
    ap.add_argument("--depol_file", default="",
                    help="Path to depol workbook (Step 6 output) to aid ALT detection")
    ap.add_argument("--depol_sheet", default="Depol_delta_v",
                    help="Sheet with delta_v (Range + per-time columns)")
    ap.add_argument("--depol_cloud_screen", action="store_true",
                    help="Cap ALT search below an ice cloud detected from delta_v")
    ap.add_argument("--depol_ice_thr", type=float, default=0.35,
                    help="delta_v above this = ice cloud / strongly non-spherical (default 0.35)")
    ap.add_argument("--depol_confirm", action="store_true",
                    help="Add an independent delta_v-based ALT and agree/disagree flag")
    ap.add_argument("--depol_confirm_tol_m", type=float, default=300.0,
                    help="NRB vs depol ALT agreement tolerance (m, default 300)")
    ap.add_argument("--depol_alt_rmin", type=float, default=DEPOL_ALT_RMIN_M,
                    help="ALT_depol_m is searched above this range (m, default 450: delta below "
                         "~450 m is biased high because the parallel chain reads low there)")
    ap.add_argument("--two_layer", action="store_true",
                    help="Also report two layer tops (ALT_lower_m, ALT_upper_m), with --depol_file the "
                         "delta_v / R_att / delta_p of each layer, and the S5 layer names + PBL_m / RL_top_m by "
                         "time of day (new columns; existing ones unchanged)")

    # ── SNR-trusted-range cap (Track: signal quality) ─────────────────────────
    ap.add_argument("--no_sat_mask", action="store_true",
                    help="Keep bins Step 2 flagged as saturated (state 2) or beyond the "
                         "dead-time model (state 4); by default they are blanked before the search")
    ap.add_argument("--snr_cap", action="store_true",
                    help="Cap the ALT search at the SNR-trusted range top (from the "
                         "SNR sheet) so the search never enters the noise floor")
    ap.add_argument("--snr_sheet", default="SNR",
                    help="SNR sheet name in the NRB workbook (default: SNR)")
    ap.add_argument("--snr_cap_min", type=float, default=3.0,
                    help="SNR threshold for the trusted-range top (default 3.0)")

    args = ap.parse_args()

    in_path = Path(args.nrb)
    if not in_path.exists():
        raise FileNotFoundError(f"NRB file not found: {in_path}")

    # read inputs
    r_m, profile_times, mat_raw, _raw_cols = read_nrb_wide_excel(in_path, sheet=args.sheet)
    try:
        df_rr = read_rmin_rmax_excel(in_path, sheet=args.rminrmax_sheet)
    except Exception:
        # Independent mode can run without a real rmin-rmax table.
        # The GUI normally creates an empty aligned table for this case.
        df_rr = pd.DataFrame({"Time": profile_times})
        df_rr["Time"] = pd.to_datetime(df_rr["Time"], errors="coerce")
        df_rr["Slot"] = df_rr["Time"].dt.strftime("%H:%M")
        df_rr["PBL from MPL (m)"] = np.nan
        df_rr["rmin"] = np.nan
        df_rr["rmax"] = np.nan

    # Same-method comparison data: the MPL's own NRB on its own range grid
    mpl_r = None
    mpl_by_slot: Dict[str, np.ndarray] = {}
    if str(args.mpl_nrb).strip():
        try:
            mpl_r, mpl_times, mpl_mat, mpl_cols = read_nrb_wide_excel(Path(args.mpl_nrb), sheet=args.mpl_nrb_sheet)
            for j, c in enumerate(mpl_cols):
                t = pd.to_datetime(c, errors="coerce")
                slot = t.strftime("%H:%M") if pd.notna(t) else str(c)[:5]
                mpl_by_slot[slot] = mpl_mat[:, j]
            print(f"[same-method] loaded {len(mpl_by_slot)} MPL NRB profile(s) from '{args.mpl_nrb_sheet}'")
        except Exception as e:
            print(f"[same-method] MPL NRB not loaded: {e}")
            mpl_r, mpl_by_slot = None, {}

    # Prepare mapping by slot (HH:MM)
    rr_map = df_rr.set_index("Slot") if "Slot" in df_rr.columns else pd.DataFrame().set_index(pd.Index([]))

    # Optional depolarization profiles (Track 2) keyed by HH:MM slot
    r_delta = None
    depol_map: Dict[str, np.ndarray] = {}
    if str(args.depol_file).strip():
        try:
            r_delta, depol_map = load_depol_profiles(Path(args.depol_file), args.depol_sheet)
            print(f"[depol] loaded {len(depol_map)} delta_v profile(s) from {Path(args.depol_file).name}")
        except Exception as e:
            print(f"[WARN] could not load depol file: {e}")

    # --two_layer: the perpendicular SNR (to trust delta per bin) and delta_mol, from the same
    # depol workbook; without them the layer delta uses every finite bin and delta_mol 0.0042
    r_snrx, snrx_map, delta_mol_layers = None, {}, 0.0042
    if args.two_layer and depol_map:
        try:
            r_snrx, snrx_map = load_snr_profiles(Path(args.depol_file), "SNR_cross")
        except Exception as e:
            print(f"[two_layer] no SNR_cross sheet ({e}) — layer delta uses every finite bin")
        try:
            prm = pd.read_excel(args.depol_file, sheet_name="Parameters")
            if "delta_mol" in prm.columns and pd.notna(prm["delta_mol"].iloc[0]):
                delta_mol_layers = float(prm["delta_mol"].iloc[0])
        except Exception:
            pass
        print(f"[two_layer] delta_mol {delta_mol_layers:g} · SNR_cross profiles {len(snrx_map)}")

    # Optional SNR profiles (signal-quality cap) — read from the SAME NRB workbook,
    # which carries an "SNR" sheet on the same range grid / slots as the NRB.
    r_snr = None
    snr_map: Dict[str, np.ndarray] = {}
    if args.snr_cap:
        try:
            r_snr, snr_map = load_snr_profiles(Path(args.nrb), args.snr_sheet)
            print(f"[snr] loaded {len(snr_map)} SNR profile(s) from sheet '{args.snr_sheet}'")
        except Exception as e:
            print(f"[WARN] could not load SNR sheet '{args.snr_sheet}': {e} — snr_cap disabled")
            snr_map = {}

    # Saturation flags from the same workbook: blank the bins that carry no valid
    # estimate, so a clipped cloud top or a dead-time-invalid near field cannot be
    # picked as a layer edge. Step 2 writes the sheet; older workbooks have none.
    if not args.no_sat_mask:
        try:
            r_sat, sat_map = load_saturation_states(Path(args.nrb))
            n_masked = 0
            if np.allclose(np.asarray(r_sat, float)[:len(r_m)], r_m[:len(r_sat)], equal_nan=True):
                for j, t_profile in enumerate(profile_times):
                    st = sat_map.get(pd.Timestamp(t_profile).strftime("%H:%M"))
                    if st is None or len(st) != mat_raw.shape[0]:
                        continue
                    bad = np.isin(st, (2.0, 4.0))
                    n_masked += int(np.sum(bad & np.isfinite(mat_raw[:, j])))
                    mat_raw[bad, j] = np.nan
                print(f"[sat] blanked {n_masked} bin(s) flagged saturated / beyond dead time")
            else:
                print("[WARN] saturation sheet is on a different range grid — not applied")
        except Exception as e:
            print(f"[sat] no saturation sheet applied ({e})")

    # 1) Input_NRB_raw
    df_raw = pd.DataFrame(mat_raw, columns=profile_times)
    df_raw.insert(0, "Range(m)", r_m)

    # 2) Denoised (compute column-wise; robust to trailing/internal NaN)
    dr_global = float(np.nanmedian(np.diff(np.sort(r_m))))
    den = np.full_like(mat_raw, np.nan, dtype=float)
    for j in range(mat_raw.shape[1]):
        den[:, j], _prep_den = denoise_profile_preserve_shape(
            r_m=r_m,
            y_raw=mat_raw[:, j],
            fc=args.fc,
            order=args.order,
            pad_frac=args.pad_frac,
        )
    df_den = pd.DataFrame(den, columns=profile_times)
    df_den.insert(0, "Range(m)", r_m)

    results_rows = []
    cloud_rows = []  # per-cloud-layer rows for Cloud_results sheet
    prev_auto_alt = np.nan   # auto_no_mpl: last accepted layer top, for continuity
    for j, t_profile in enumerate(profile_times):
        t_profile = pd.Timestamp(t_profile)
        slot = t_profile.strftime("%H:%M")

        ycol = mat_raw[:, j]
        nrb_ok, valid_frac, valid_bins = _profile_validity(ycol, args.min_valid_frac, args.min_valid_bins)

        time_mapping = "slot_exact"
        rr_time = pd.NaT
        alt_mpl = np.nan
        rmin = np.nan
        rmax = np.nan

        if slot in rr_map.index:
            rr_row = rr_map.loc[slot]
            rr_time = rr_row.get("Time", pd.NaT)
            alt_mpl = float(rr_row.get("PBL from MPL (m)", np.nan)) if pd.notna(rr_row.get("PBL from MPL (m)", np.nan)) else np.nan
            rmin = float(rr_row.get("rmin", np.nan)) if pd.notna(rr_row.get("rmin", np.nan)) else np.nan
            rmax = float(rr_row.get("rmax", np.nan)) if pd.notna(rr_row.get("rmax", np.nan)) else np.nan
        else:
            time_mapping = "missing_rminrmax_slot"

        if not nrb_ok:
            guided_res = _empty_profile_result("NRB_incomplete", r_m, ycol, dr_global)
            profile_res = _empty_profile_result("NRB_incomplete", r_m, ycol, dr_global)
        else:
            if _valid_window(rmin, rmax):
                guided_res = compute_pbl_for_profile(
                    r_m=r_m,
                    y_raw=ycol,
                    rmin=rmin,
                    rmax=rmax,
                    fc=args.fc,
                    order=args.order,
                    pad_frac=args.pad_frac,
                    smooth_win=args.smooth_win,
                    tol_m=args.tol_m,
                )
            else:
                reason = "rminrmax_missing" if slot not in rr_map.index else "rminrmax_invalid"
                guided_res = _empty_profile_result(reason, r_m, ycol, dr_global)

            # ── Track A: derive effective nrb_profile window ──────────────────
            # Start with the user-supplied window then apply (in order):
            #   1. Adaptive diurnal window (overrides base if enabled)
            #   2. Peak-anchored narrowing (refines around NRB peak)
            #   3. Cloud screening (marks profile as cloudy and skips HWCT)
            # dual mode with no MPL window for this slot: the fixed 0-4000 m window with
            # the MPL-guided low-pass finds the wrong edge (median 500 m against the MPL
            # PBL), so fall back to the auto_no_mpl settings (209 m) instead.
            auto_mode = (args.detection_mode == "auto_no_mpl"
                         or (args.detection_mode == "dual"
                             and not np.isfinite(guided_res.get("PBL_TR40_m", np.nan))))
            prof_fc = float(args.auto_fc) if auto_mode else float(args.fc)
            prof_tol = float(args.auto_tol_m) if auto_mode else float(args.tol_m)
            if auto_mode:
                prof_rmin, prof_rmax = float(args.auto_rmin), float(args.auto_rmax)
                window_source = "auto_no_mpl"
            else:
                prof_rmin = float(args.profile_rmin)
                prof_rmax = float(args.profile_rmax)
                window_source = "fixed_user"

            if args.adaptive_window:
                ad_rmin, ad_rmax = adaptive_window_for_hour(int(t_profile.hour))
                prof_rmin, prof_rmax = ad_rmin, ad_rmax
                window_source = f"adaptive_h{int(t_profile.hour):02d}"

            if args.peak_anchored and _valid_window(prof_rmin, prof_rmax):
                pa_rmin, pa_rmax = peak_anchored_window(r_m, ycol, prof_rmin, prof_rmax)
                prof_rmin, prof_rmax = pa_rmin, pa_rmax
                window_source = window_source + "+peak_anchor"

            # ── NRB-magnitude cloud cap (primary cloud guard) — cap search below
            # ── Signal-quality: cap the search at the SNR-trusted range top ────
            #    Above it the NRB is noise x R^2, so any "layer" there is spurious.
            #    Runs FIRST (most fundamental — no valid data above the trusted top).
            snr_trusted = np.nan
            if snr_map and r_snr is not None and slot in snr_map:
                snr_prof = np.interp(r_m, r_snr, snr_map[slot], left=np.nan, right=np.nan)
                snr_trusted = snr_trusted_top_m(r_m, snr_prof, float(args.snr_cap_min))
                if (np.isfinite(snr_trusted) and _valid_window(prof_rmin, prof_rmax)
                        and snr_trusted > prof_rmin):
                    prof_rmax = min(prof_rmax, snr_trusted)
                    window_source = window_source + "+snr_cap"

            #    the lowest ELEVATED cloud (water OR ice). Runs before the depol
            #    ice-screen because rainy-season clouds are low-δ water clouds the
            #    δ screen misses; NRB magnitude catches both.
            if args.nrb_cloud_cap and _valid_window(prof_rmin, prof_rmax):
                if args.cloud_cap_method == "v2":
                    import layer_classifier as _lc
                    cbase = None
                    for _c in _lc.detect_clouds(r_m, ycol, None, max_range_m=prof_rmax):
                        if _c["base_m"] > prof_rmin:
                            cbase = _c["base_m"] - _lc.CLOUD_MARGIN_M
                            break
                    tag = "+cloudcap_v2"
                else:
                    cbase = nrb_cloud_cap_base(
                        r_m, ycol, prof_rmin, prof_rmax,
                        float(args.cloud_threshold),
                        surface_gap_m=float(args.nrb_cloud_surface_gap_m))
                    tag = "+nrb_cloudcap"
                if cbase is not None and cbase > prof_rmin:
                    prof_rmax = min(prof_rmax, cbase)
                    window_source = window_source + tag

            # ── Track 2: depol-based cloud screen — cap search below ice cloud ─
            delta_prof = None
            if depol_map and r_delta is not None and slot in depol_map:
                delta_prof = np.interp(r_m, r_delta, depol_map[slot],
                                       left=np.nan, right=np.nan)
                if args.depol_cloud_screen and _valid_window(prof_rmin, prof_rmax):
                    base = depol_ice_cloud_base(
                        r_m, delta_prof, prof_rmin, prof_rmax, args.depol_ice_thr)
                    if base is not None and base > prof_rmin:
                        prof_rmax = min(prof_rmax, base)
                        window_source = window_source + "+depol_cloudcap"

            cloud_flag = detect_cloud_in_window(
                r_m, ycol, prof_rmin, prof_rmax, args.cloud_screen_threshold,
            )

            if cloud_flag:
                profile_res = _empty_profile_result("cloud_screened", r_m, ycol, dr_global)
                profile_res["Analysis_status"] = "cloud_screened"
            elif _valid_window(prof_rmin, prof_rmax):
                profile_res = compute_pbl_for_profile(
                    r_m=r_m,
                    y_raw=ycol,
                    rmin=prof_rmin,
                    rmax=prof_rmax,
                    fc=prof_fc,
                    order=args.order,
                    pad_frac=args.pad_frac,
                    smooth_win=args.smooth_win,
                    tol_m=prof_tol,
                )

                # ── Track A: lowest-stable edge re-selection (optional) ──
                if args.lowest_edge and profile_res.get("Analysis_status") == "ok":
                    try:
                        # Re-run HWCT to get W on the analysis grid (mirrors
                        # compute_pbl_for_profile so result is consistent)
                        prep = prepare_profile_for_fft(r_m, ycol)
                        if prep["status"] == "ok" and int(prep["analysis_bins_used"]) >= 8:
                            r_use = np.asarray(prep["r_use"], float)
                            y_use = np.asarray(prep["y_use"], float)
                            dr_use = float(np.nanmedian(np.diff(r_use)))
                            y_dn = fft_lowpass_fixed_fc(
                                y_use, dr=dr_use, fc=prof_fc,
                                order=args.order, pad_frac=args.pad_frac,
                            )
                            half_bins = int(max(1, round(float(prof_tol) / dr_use)))
                            W = hwct_haar_step_right_minus_left(y_dn, half_bins)
                            r_alt_new, w_new, mode_new = select_lowest_stable_edge(
                                W, r_use, prof_rmin, prof_rmax,
                                threshold_factor=float(args.lowest_edge_thr_factor),
                            )
                            if np.isfinite(r_alt_new):
                                profile_res["PBL_TR40_m"] = r_alt_new
                                profile_res["HWCT_peak_chosen"] = w_new
                                profile_res["Chosen_mode"] = mode_new
                    except Exception:
                        pass  # keep original result if anything goes wrong
            else:
                profile_res = _empty_profile_result("profile_window_invalid", r_m, ycol, dr_global)

            # ── auto_no_mpl: choose among the candidate falling edges, following the
            #    previous profile unless a clearly stronger edge appears ──────────
            if auto_mode and profile_res.get("Analysis_status") == "ok":
                try:
                    prep_a = prepare_profile_for_fft(r_m, ycol)
                    if prep_a["status"] == "ok" and int(prep_a["analysis_bins_used"]) >= 8:
                        r_a = np.asarray(prep_a["r_use"], float)
                        y_a = np.asarray(prep_a["y_use"], float)
                        dr_a = float(np.nanmedian(np.diff(r_a)))
                        y_dn_a = fft_lowpass_fixed_fc(y_a, dr=dr_a, fc=prof_fc,
                                                      order=args.order, pad_frac=args.pad_frac)
                        W_a = hwct_haar_step_right_minus_left(
                            y_dn_a, int(max(1, round(float(prof_tol) / dr_a))))
                        cands = falling_edges(W_a, r_a, prof_rmin, prof_rmax,
                                              multilayer_limit=float(args.auto_multilayer_limit),
                                              max_thickness_m=float(args.auto_max_thickness))
                        h = pick_edge(cands, prev_auto_alt, float(args.auto_continuity))
                        if np.isfinite(h):
                            profile_res["PBL_TR40_m"] = h
                            profile_res["PBL_neg_m"] = h
                            profile_res["Chosen_mode"] = ("auto_continuity"
                                                          if (args.auto_continuity and np.isfinite(prev_auto_alt))
                                                          else "auto_strongest")
                            profile_res["ALT_candidates_n"] = len(cands)
                            prev_auto_alt = h
                except Exception:
                    pass   # keep the plain strongest-edge answer

            # Annotate which window was used for this profile (for QC sheet)
            profile_res["window_source"] = window_source
            profile_res["profile_rmin_used_m"] = float(prof_rmin)
            profile_res["profile_rmax_used_m"] = float(prof_rmax)
            profile_res["snr_trusted_range_m"] = float(snr_trusted)
            profile_res["cloud_screened"] = bool(cloud_flag)

            # ── Track 2: independent depol ALT + agreement flag ──────────────
            # delta below depol_alt_rmin is biased high, and the Haar window reaching down into
            # it put the "edge" on the window floor (401 m before 2026-11-30): blank it first,
            # so neither the low-pass nor the Haar window ever sees those bins.
            dep_rmin = max(float(prof_rmin), float(args.depol_alt_rmin))
            if (args.depol_confirm and delta_prof is not None
                    and _valid_window(dep_rmin, prof_rmax)):
                try:
                    delta_cut = np.where(np.asarray(r_m, float) >= dep_rmin, delta_prof, np.nan)
                    a_dep = compute_depol_alt(
                        r_m, delta_cut, dep_rmin, prof_rmax,
                        args.fc, args.order, args.pad_frac, args.tol_m)
                    profile_res["ALT_depol_m"] = a_dep
                    nrb_alt = profile_res.get("PBL_TR40_m", np.nan)
                    if np.isfinite(a_dep) and np.isfinite(nrb_alt):
                        profile_res["depol_confirm"] = (
                            "agree" if abs(a_dep - nrb_alt) <= args.depol_confirm_tol_m
                            else "disagree")
                    else:
                        profile_res["depol_confirm"] = "no_depol_edge"
                except Exception:
                    profile_res["ALT_depol_m"] = np.nan
                    profile_res["depol_confirm"] = "error"

            # ── Two layer tops + the delta of each layer (--two_layer) ─────────
            #    Own window, as tuned offline: 300-4000 m, capped at the SNR-trusted
            #    top and below the lowest elevated cloud (v2 detector).
            if args.two_layer:
                try:
                    tl_hi = TWO_LAYER_RMAX_M
                    if np.isfinite(snr_trusted) and snr_trusted > TWO_LAYER_RMIN_M:
                        tl_hi = min(tl_hi, float(snr_trusted))
                    import layer_classifier as _lc
                    for _c in _lc.detect_clouds(r_m, ycol, None, max_range_m=tl_hi):
                        if _c["base_m"] > TWO_LAYER_RMIN_M:
                            tl_hi = min(tl_hi, _c["base_m"] - _lc.CLOUD_MARGIN_M)
                            break
                    lo_top, up_top = (two_layer_tops(r_m, ycol, TWO_LAYER_RMIN_M, tl_hi, args.order, args.pad_frac)
                                      if tl_hi > TWO_LAYER_RMIN_M else (np.nan, np.nan))
                    profile_res["ALT_lower_m"], profile_res["ALT_upper_m"] = lo_top, up_top
                    profile_res["two_layer"] = bool(np.isfinite(lo_top) and np.isfinite(up_top)
                                                    and up_top - lo_top > TWO_LAYER_MIN_SEP_M)
                    profile_res["layer_gap_rise"] = layer_gap_rise(r_m, ycol, lo_top, up_top, args.order, args.pad_frac)
                    profile_res.update(alt_confidence(r_m, ycol, up_top, TWO_LAYER_RMIN_M, tl_hi, args.order,
                                                      args.pad_frac) if tl_hi > TWO_LAYER_RMIN_M else {})
                    if delta_prof is not None:
                        sx = (np.interp(r_m, r_snrx, snrx_map[slot], left=np.nan, right=np.nan)
                              if snrx_map and slot in snrx_map else None)
                        profile_res.update(layer_depol_stats(r_m, delta_prof, ycol, lo_top, up_top,
                                                             delta_mol_layers, sx))
                except Exception as e:
                    print(f"[two_layer] {slot}: {e}")

        guided_alt = guided_res["PBL_TR40_m"]
        profile_alt = profile_res["PBL_TR40_m"]

        if args.detection_mode == "auto_no_mpl":
            selected_label = "auto_no_mpl"
            selected_res = profile_res
        elif args.detection_mode == "mpl_guided":
            selected_label = "mpl_guided"
            selected_res = guided_res
        elif args.detection_mode == "nrb_profile":
            selected_label = "nrb_profile"
            selected_res = profile_res
        else:
            if np.isfinite(guided_alt):
                selected_label = "dual_selected_mpl_guided"
                selected_res = guided_res
            else:
                selected_label = "dual_selected_nrb_profile"
                selected_res = profile_res

        alt_tr40 = selected_res["PBL_TR40_m"]

        # ── Same-method ALT on the MPL's NRB (only differs by the instrument) ──
        alt_mpl_same = np.nan
        if mpl_r is not None:
            y_mpl = mpl_by_slot.get(slot)
            # the MPL NRB sheet carries HH:MM only, so a slot can belong to the day
            # before: trust it only when the rmin-rmax table (which keeps full dates)
            # puts that slot within 6 h of this profile
            # the MPL NRB sheet carries HH:MM only, so the same slot can belong to another
            # day; only trust it where this slot really has MPL data (a window or a PBL)
            if not (_valid_window(rmin, rmax) or np.isfinite(alt_mpl)):
                y_mpl = None
            if y_mpl is not None and np.any(np.isfinite(y_mpl)):
                same_fc = float(args.auto_fc) if auto_mode else float(args.fc)
                same_tol = float(args.auto_tol_m) if auto_mode else float(args.tol_m)
                if selected_label.endswith("mpl_guided") and _valid_window(rmin, rmax):
                    lo, hi = rmin, rmax
                else:
                    lo, hi = prof_rmin, prof_rmax
                if _valid_window(lo, hi):
                    same = compute_pbl_for_profile(
                        r_m=mpl_r, y_raw=y_mpl, rmin=lo, rmax=hi,
                        fc=same_fc, order=args.order, pad_frac=args.pad_frac,
                        smooth_win=args.smooth_win, tol_m=same_tol,
                    )
                    alt_mpl_same = same.get("PBL_TR40_m", np.nan)

        # ── δ-at-ALT QC flag: classify the SELECTED (reported) ALT edge as
        #    cloud / aerosol so a (low-δ) water cloud or (high-δ) ice cloud
        #    mistaken for the layer top is visible. Computed at alt_tr40 (the
        #    value actually reported) so the flag always matches ALT_TR40_m.
        #    Needs a depol file; otherwise left blank.
        if delta_prof is not None and np.isfinite(alt_tr40):
            d_at = float(np.interp(alt_tr40, r_m, delta_prof,
                                   left=np.nan, right=np.nan))
            profile_res["delta_at_ALT"] = d_at
            if not np.isfinite(d_at):
                profile_res["ALT_feature"] = "unknown"
            elif d_at >= 0.35:
                profile_res["ALT_feature"] = "cloud_ice"
            elif d_at >= 0.10:
                profile_res["ALT_feature"] = "dust_smoke"
            else:
                profile_res["ALT_feature"] = "aerosol"
        status = "ok" if np.isfinite(alt_tr40) else selected_res["Analysis_status"].replace("skipped:", "skip_")
        delta_selected = (alt_tr40 - alt_mpl) if (np.isfinite(alt_tr40) and np.isfinite(alt_mpl)) else np.nan
        delta_guided = (guided_alt - alt_mpl) if (np.isfinite(guided_alt) and np.isfinite(alt_mpl)) else np.nan
        delta_profile = (profile_alt - alt_mpl) if (np.isfinite(profile_alt) and np.isfinite(alt_mpl)) else np.nan

        results_rows.append(
            {
                "Time": t_profile,
                "Slot": slot,
                "Time_mapping": time_mapping,
                "Detection_mode": args.detection_mode,
                "ALT_selected_source": selected_label,
                # like-for-like: our detector on the MPL's NRB, and their own product
                "ALT_same_method_MPL_m": float(alt_mpl_same) if np.isfinite(alt_mpl_same) else np.nan,
                "Delta_ALT_ours_minus_MPLdata_m": (float(alt_tr40 - alt_mpl_same)
                                                   if np.isfinite(alt_tr40) and np.isfinite(alt_mpl_same) else np.nan),
                "Status": status,
                "NRB_valid_frac": valid_frac,
                "NRB_valid_bins": valid_bins,

                # New ALT terminology
                "ALT_MPL_m": alt_mpl,
                "ALT_TR40_m": alt_tr40,
                "ALT_guided_m": guided_alt,
                "ALT_guided_pos_m": guided_res["PBL_pos_m"],
                "ALT_guided_neg_m": guided_res["PBL_neg_m"],
                "ALT_guided_chosen_mode": guided_res["Chosen_mode"],
                "ALT_guided_status": guided_res["Analysis_status"],
                "ALT_profile_m": profile_alt,
                "ALT_profile_pos_m": profile_res["PBL_pos_m"],
                "ALT_profile_neg_m": profile_res["PBL_neg_m"],
                "ALT_profile_chosen_mode": profile_res["Chosen_mode"],
                "ALT_profile_status": profile_res["Analysis_status"],
                "ALT_depol_m": profile_res.get("ALT_depol_m", np.nan),
                "depol_confirm": profile_res.get("depol_confirm", "off"),
                "delta_at_ALT": profile_res.get("delta_at_ALT", np.nan),
                "ALT_feature": profile_res.get("ALT_feature", ""),
                "Delta_ALT_selected_minus_MPL_m": delta_selected,
                "Delta_ALT_guided_minus_MPL_m": delta_guided,
                "Delta_ALT_profile_minus_MPL_m": delta_profile,

                # Search windows
                "rmin_m": rmin,
                "rmax_m": rmax,
                "profile_rmin_m": float(args.profile_rmin),
                "profile_rmax_m": float(args.profile_rmax),
                "rminrmax_Time": rr_time,

                # Backward-compatible aliases for older plotting code / old reports
                "PBL_MPL_m": alt_mpl,
                "PBL_TR40_m": alt_tr40,
                "Chosen_mode": selected_res["Chosen_mode"],
                "HWCT_peak_chosen": selected_res["HWCT_peak_chosen"],
                "PBL_pos_m": selected_res["PBL_pos_m"],
                "HWCT_peak_pos": selected_res["HWCT_peak_pos"],
                "PBL_neg_m": selected_res["PBL_neg_m"],
                "HWCT_peak_neg": selected_res["HWCT_peak_neg"],
                "Delta_TR40_minus_MPL_m": delta_selected,

                "NRB_all_nan": bool(selected_res["NRB_all_nan"]),
                "Analysis_status": selected_res["Analysis_status"],
                "Analysis_bins_used": selected_res["Analysis_bins_used"],
                "Analysis_range_max_m": selected_res["Analysis_range_max_m"],
                "Trim_leading_bins": selected_res["Trim_leading_bins"],
                "Trim_trailing_bins": selected_res["Trim_trailing_bins"],
                "Internal_nan_filled": selected_res["Internal_nan_filled"],

                # ── Track A annotations ───────────────────────────────────
                "window_source": profile_res.get("window_source", "fixed_user"),
                "profile_rmin_used_m": profile_res.get("profile_rmin_used_m", float(args.profile_rmin)),
                "profile_rmax_used_m": profile_res.get("profile_rmax_used_m", float(args.profile_rmax)),
                "cloud_screened": bool(profile_res.get("cloud_screened", False)),
            }
        )
        if args.two_layer:      # appended last: the existing columns keep their places and meaning
            results_rows[-1].update({c: profile_res.get(c, False if c == "two_layer" else "none" if c == "ALT_conf"
                                                        else np.nan)
                                     for c in TWO_LAYER_COLS + ["layer_gap_rise"]})

        # ── Track 3: Cloud detection per profile ───────────────────────────
        if args.cloud_detect and nrb_ok:
            try:
                if args.cloud_cap_method == "v2":
                    # Same detector as the ALT cloud cap, so the listed clouds are
                    # the ones that actually capped the search.
                    import layer_classifier as _lc
                    layers = []
                    ys_ = np.asarray(ycol, float)
                    for _c in _lc.detect_clouds(r_m, ycol, None, max_range_m=float(args.cloud_search_rmax)):
                        if _c["base_m"] < float(args.cloud_search_rmin):
                            continue
                        ipk = int(np.argmin(np.abs(np.asarray(r_m, float) - _c["peak_m"])))
                        layers.append({"base_m": _c["base_m"], "top_m": _c["top_m"],
                                       "peak_R_m": _c["peak_m"], "peak_value": float(ys_[ipk]),
                                       "thickness_m": _c["top_m"] - _c["base_m"],
                                       "rough_OD": float("nan")})
                        if len(layers) >= int(args.cloud_max_layers):
                            break
                else:
                    layers = detect_cloud_layers(
                        r_m, ycol,
                        threshold=float(args.cloud_threshold),
                        min_thickness_m=float(args.cloud_min_thickness_m),
                        max_layers=int(args.cloud_max_layers),
                        r_min_m=float(args.cloud_search_rmin),
                        r_max_m=float(args.cloud_search_rmax),
                    )
            except Exception:
                layers = []
            # Annotate ALT row with cloud summary
            results_rows[-1]["cloud_count"] = int(len(layers))
            for li, layer in enumerate(layers):
                k = li + 1
                results_rows[-1][f"cloud_{k}_base_m"] = layer["base_m"]
                results_rows[-1][f"cloud_{k}_top_m"] = layer["top_m"]
                results_rows[-1][f"cloud_{k}_peak_m"] = layer["peak_R_m"]
                results_rows[-1][f"cloud_{k}_peak_nrb"] = layer["peak_value"]
                # Detailed row for Cloud_results sheet
                cloud_rows.append({
                    "Time": t_profile,
                    "Slot": slot,
                    "layer_index": k,
                    "base_m": layer["base_m"],
                    "top_m": layer["top_m"],
                    "peak_R_m": layer["peak_R_m"],
                    "peak_NRB": layer["peak_value"],
                    "thickness_m": layer["thickness_m"],
                    "rough_OD": layer["rough_OD"],
                })

    df_alt = pd.DataFrame(results_rows)
    df_clouds = pd.DataFrame(cloud_rows) if cloud_rows else pd.DataFrame(
        columns=["Time", "Slot", "layer_index", "base_m", "top_m",
                 "peak_R_m", "peak_NRB", "thickness_m", "rough_OD"]
    )

    # ── Track A: temporal smoothing on the SELECTED ALT time series ────────
    if int(args.temporal_smooth_window) > 1 and not df_alt.empty:
        df_alt = df_alt.sort_values("Time").reset_index(drop=True)
        smoothed = temporal_smooth_alt(
            df_alt["ALT_TR40_m"],
            window=int(args.temporal_smooth_window),
            outlier_threshold_m=float(args.temporal_smooth_outlier_m),
        )
        df_alt["ALT_TR40_m_raw"] = df_alt["ALT_TR40_m"]
        df_alt["ALT_TR40_m"] = smoothed
        # Recompute delta vs MPL
        df_alt["Delta_ALT_selected_minus_MPL_m"] = (
            pd.to_numeric(df_alt["ALT_TR40_m"], errors="coerce")
            - pd.to_numeric(df_alt["ALT_MPL_m"], errors="coerce")
        )
        df_alt["Delta_TR40_minus_MPL_m"] = df_alt["Delta_ALT_selected_minus_MPL_m"]
        df_alt["PBL_TR40_m"] = df_alt["ALT_TR40_m"]

    # ── What each layer is + the boundary-layer top (--two_layer; roadmap S5) ──
    if args.two_layer and not df_alt.empty:
        df_alt = apply_layer_rules(df_alt)

    # Summary
    summary = []
    for mode, g in df_alt.groupby("ALT_selected_source"):
        summary.append(
            {
                "ALT_selected_source": mode,
                "count": int(len(g)),
                "ALT_TR40_mean": float(pd.to_numeric(g["ALT_TR40_m"], errors="coerce").mean()),
                "ALT_TR40_std": float(pd.to_numeric(g["ALT_TR40_m"], errors="coerce").std(ddof=1)),
                "Delta_selected_mean": float(pd.to_numeric(g["Delta_ALT_selected_minus_MPL_m"], errors="coerce").mean()),
                "Delta_selected_std": float(pd.to_numeric(g["Delta_ALT_selected_minus_MPL_m"], errors="coerce").std(ddof=1)),
                "ALT_guided_mean": float(pd.to_numeric(g["ALT_guided_m"], errors="coerce").mean()),
                "ALT_profile_mean": float(pd.to_numeric(g["ALT_profile_m"], errors="coerce").mean()),
            }
        )
    df_summary = pd.DataFrame(summary)

    df_status = df_alt["Status"].value_counts(dropna=False).reset_index()
    df_status.columns = ["Status", "count"]

    # Parameters
    params = pd.DataFrame(
        [{
            "Internal_engine_version": PBL_VERSION,
            "Terminology": "ALT = Aerosol Layer Top; old PBL columns are kept only as backward-compatible aliases",
            "profiles": int(mat_raw.shape[1]),
            "dr_m_per_bin": float(dr_global),
            "Detection_mode": args.detection_mode,
            "MPL_guided_window": "Uses rmin/rmax from rmin-rmax sheet",
            "NRB_profile_window_m": f"{float(args.profile_rmin)} to {float(args.profile_rmax)}",
            "FFT_fc_cycles_per_m": float(args.fc),
            "FFT_fc_equiv_wavelength_m": float(1.0 / float(args.fc)) if args.fc != 0 else np.nan,
            "FFT_order": int(args.order),
            "FFT_pad_frac": float(args.pad_frac),
            "HWCT_smooth_win_bins": "disabled (FFT-only smoothing, per Brooks 2003)",
            "HWCT_tol_m": float(args.tol_m),
            "MIN_VALID_FRAC": float(args.min_valid_frac),
            "MIN_VALID_BINS": int(args.min_valid_bins),
            "Time_join": "Slot(HH:MM) exact in engine; GUI pre-aligns nearest time when requested",

            # Track A flags (algorithm improvements for nrb_profile mode)
            "TrackA_adaptive_window": bool(args.adaptive_window),
            "TrackA_peak_anchored": bool(args.peak_anchored),
            "TrackA_cloud_screen_threshold": float(args.cloud_screen_threshold),
            "TrackA_lowest_edge": bool(args.lowest_edge),
            "TrackA_lowest_edge_thr_factor": float(args.lowest_edge_thr_factor),
            "TrackA_temporal_smooth_window": int(args.temporal_smooth_window),
            "TrackA_temporal_smooth_outlier_m": float(args.temporal_smooth_outlier_m),
            "TrackA_adaptive_reference": (
                "Chiang Mai / NARIT — Janta 2020, Pani 2019, Lertusee 2018 typical CBL heights"
            ),

            # Track 3 — Cloud detection
            "Cloud_detect_enabled": bool(args.cloud_detect),
            "Cloud_threshold_NRB": float(args.cloud_threshold),
            "Cloud_min_thickness_m": float(args.cloud_min_thickness_m),
            "Cloud_max_layers": int(args.cloud_max_layers),
            "Cloud_search_rmin_m": float(args.cloud_search_rmin),
            "Cloud_search_rmax_m": float(args.cloud_search_rmax),

            # Depol ALT start + two layer tops (2026-11-30)
            "Depol_ALT_rmin_m": float(args.depol_alt_rmin),
            "Two_layer_enabled": bool(args.two_layer),
            "Two_layer_window_m": f"{TWO_LAYER_RMIN_M:g} to {TWO_LAYER_RMAX_M:g} (SNR + cloud capped)",
            "Two_layer_upper": f"adaptive Haar k {UPPER_K}, {UPPER_AMIN_M:g}-{UPPER_AMAX_M:g} m, fc {UPPER_FC}, highest >= {UPPER_ML}",
            "Two_layer_lower": f"Haar {LOWER_TOL_M:g} m, fc {LOWER_FC}, lowest >= {LOWER_ML}",
            "Two_layer_delta_mol": float(delta_mol_layers) if args.two_layer else np.nan,
            "S5_site_lat_lon": f"{SITE_LAT_DEG:.6f} N, {SITE_LON_DEG:.6f} E, UTC+{SITE_UTC_OFFSET_H:g}",
            "S5_night_until_sunrise_plus_h": NIGHT_UNTIL_SUNRISE_H,
            "S5_two_layer_enter_stay_m": f"{TWO_LAYER_ENTER_M:g} / {TWO_LAYER_STAY_M:g} (3-profile median, gap > {CONT_GAP_MIN:g} min = new run)",
            "ALT_conf_rule": (f"good: share below >= {CONF_SHARE_MIN:g}, aerosol above <= {CONF_ABOVE_MAX:g}, "
                              f"score >= {CONF_MARGIN_MIN:g} x next candidate (edges >= {CONF_ML_MIN:g} of the strongest)"),
            "S5_layer_gap_rel": LAYER_GAP_REL,
            "S5_unmerged_max_drop_m": UNMERGED_MAX_DROP_M,
        }]
    )

    # Write workbook.
    # Keep PBL_results for compatibility with the existing visualizer, and add ALT_results as the correct name.
    out_path = Path(args.out)
    with pd.ExcelWriter(out_path, engine="openpyxl") as xw:
        df_rr.to_excel(xw, index=False, sheet_name="Input_rmin-rmax")
        df_raw.to_excel(xw, index=False, sheet_name="Input_NRB_raw")
        df_den.to_excel(xw, index=False, sheet_name="NRB_Denoised_FFT")
        df_alt.to_excel(xw, index=False, sheet_name="ALT_results")
        df_alt.to_excel(xw, index=False, sheet_name="PBL_results")
        df_summary.to_excel(xw, index=False, sheet_name="Summary")
        df_status.to_excel(xw, index=False, sheet_name="Status_counts")
        if args.cloud_detect:
            df_clouds.to_excel(xw, index=False, sheet_name="Cloud_results")
        params.to_excel(xw, index=False, sheet_name="Parameters")
        _definitions_sheet(args).to_excel(xw, index=False, sheet_name="Definitions")

    print(f"[OK] Saved: {out_path.resolve()}")
    print(df_status.to_string(index=False))


if __name__ == "__main__":
    main()
