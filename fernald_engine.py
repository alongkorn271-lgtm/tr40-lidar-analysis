"""
Fernald / Klett inversion engine for TR40 elastic Mie LiDAR (532 nm).

Takes the NRB profile produced by nrb_engine (already range-corrected,
BG / overlap / afterpulse corrected) and runs a backward Fernald (1984)
or Klett (1981) inversion to retrieve aerosol optical properties.

The inversion is self-calibrating via Rayleigh normalisation: the boundary
condition beta_total(R_ref) = beta_mol(R_ref) (assuming beta_aer ~ 0 at the
reference range) provides the absolute scale, so no separate lidar constant
is needed.  The normalisation by energy and max used inside nrb_engine
cancels algebraically.

Output quantities
-----------------
beta_aer  [m^-1 sr^-1]  Aerosol backscatter coefficient
alpha_aer [m^-1]        Aerosol extinction  = S_a * beta_aer
AOD       [-]           Aerosol optical depth = integral(alpha_aer dR)

References
----------
Fernald F.G. (1984) Appl. Opt. 23(5), 652-653.
Klett J.D.   (1981) Appl. Opt. 20(2), 211-220.
Collis R.T.H., Russell P.B. (1976) in Meteorological Monographs 15(37).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------
_KB = 1.380649e-23           # J K^-1  Boltzmann constant
_SIGMA_MOL_532 = 5.45e-32    # m^2 sr^-1  Rayleigh backscatter XS @ 532 nm
_SA_MOL = 8.0 * np.pi / 3.0  # ~8.378 sr  molecular lidar ratio (Rayleigh)

# US Standard Atmosphere (ISO 2533) — troposphere only
_T0 = 288.15    # K    sea-level temperature
_P0 = 101325.0  # Pa   sea-level pressure
_L  = 0.0065    # K m^-1  temperature lapse rate (6.5 K / km)
_G  = 9.80665   # m s^-2  standard gravity
_RD = 287.05    # J kg^-1 K^-1  dry-air specific gas constant


# ---------------------------------------------------------------------------
# Atmospheric profiles
# ---------------------------------------------------------------------------

def us_standard_atmosphere(R_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    ISO 2533 troposphere temperature and pressure vs range.

    Parameters
    ----------
    R_m : geometric range (treated as altitude above sea level) in metres.

    Returns
    -------
    T_K  : temperature [K]
    P_Pa : pressure    [Pa]
    """
    h = np.clip(np.asarray(R_m, float), 0.0, 11000.0)
    T = _T0 - _L * h
    P = _P0 * (T / _T0) ** (_G / (_L * _RD))
    return T, P


def molecular_backscatter_532(
    R_m: np.ndarray,
    T_K:  Optional[np.ndarray] = None,
    P_Pa: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Rayleigh backscatter coefficient beta_mol(R) [m^-1 sr^-1] at 532 nm.

    Uses US Standard Atmosphere if T_K / P_Pa are not provided.
    """
    R = np.asarray(R_m, float)
    if T_K is None or P_Pa is None:
        T, P = us_standard_atmosphere(R)
    else:
        T = np.broadcast_to(np.asarray(T_K, float), R.shape)
        P = np.broadcast_to(np.asarray(P_Pa, float), R.shape)
    N = P / (_KB * T)           # number density [m^-3]
    return N * _SIGMA_MOL_532   # [m^-1 sr^-1]


def molecular_extinction(beta_mol: np.ndarray) -> np.ndarray:
    """Rayleigh extinction alpha_mol = (8*pi/3) * beta_mol [m^-1]."""
    return _SA_MOL * np.asarray(beta_mol, float)


# ---------------------------------------------------------------------------
# Mass concentration  (Track 1, item 5)
# ---------------------------------------------------------------------------
# Mass extinction efficiency σ_ext [m² g⁻¹] at 532 nm — empirical, particle-type
# dependent. Values from Reid et al. (2005), Hand & Malm (2007), AERONET
# inversion products averaged over Southeast Asia smoke / dust events.
SIGMA_EXT_PRESETS = {
    "Biomass smoke (Chiang Mai, dry season)": 4.0,
    "Urban / industrial pollution":           3.5,
    "Mixed continental (default)":            3.5,
    "Marine":                                 2.0,
    "Mineral dust":                           0.8,
}


def compute_mass_concentration(
    alpha_aer: np.ndarray,
    sigma_ext_m2_per_g: float,
) -> np.ndarray:
    """
    Convert aerosol extinction profile to mass concentration [µg / m³].

    M(R) = α_aer(R) / σ_ext

    Parameters
    ----------
    alpha_aer          : aerosol extinction [m⁻¹] (from Fernald)
    sigma_ext_m2_per_g : mass extinction efficiency [m² g⁻¹] for the assumed
                         particle type — see SIGMA_EXT_PRESETS.

    Returns
    -------
    mass [µg m⁻³] on the same range grid.
    """
    a = np.asarray(alpha_aer, float)
    sig = float(sigma_ext_m2_per_g)
    if not np.isfinite(sig) or sig <= 0.0:
        return np.full_like(a, np.nan)
    # α[1/m] / σ[m²/g] → mass density in g/m³ → ×1e6 → µg/m³
    return a / sig * 1.0e6


# ---------------------------------------------------------------------------
# Inversion — Fernald 1984
# ---------------------------------------------------------------------------

# δ_v → 532 nm aerosol lidar ratio S_a [sr], aligned to depol_engine
# AEROSOL_TYPE_BANDS. Literature-typical for the NARIT / Chiang Mai regime
# (biomass smoke + urban haze dominant). NOTE: low δ is type-AMBIGUOUS (marine
# ~25 vs urban ~60 both low δ) so those bands are best-effort, not a unique
# inversion. TUNE/validate against MPL `lidar_ratio` + AERONET.
LIDAR_RATIO_BANDS = [
    (0.00, 0.05, 55.0),   # spherical urban / hygroscopic haze
    (0.05, 0.10, 60.0),   # mixed / weakly depolarizing
    (0.10, 0.20, 65.0),   # aged biomass smoke (high S_a)
    (0.20, 0.35, 48.0),   # dust / coarse non-spherical (lower S_a)
    # δ >= 0.35 → ice / cloud (not aerosol) → caller's default_sa
]


# Measured 532 nm aerosol lidar ratio for Chiang Mai: Mini-MPL co-pol + 2 cross NRB inverted with Fernald from
# 5 km and constrained to the AERONET AOD (tools/alt_lab/mpl_lidar_ratio.py), WELL-MIXED CASES ONLY: 13-17 h
# local (tools/alt_lab/sa_well_mixed.py, since 2026-12-01).
# Why the afternoon: the solve holds the extinction below the first MPL bin (120 m) at the first-bin value.
# Haze trapped below it by the night/morning stable layer is seen by AERONET but not by the lidar, so the
# solved S_a swings with the boundary layer, not with the aerosol:
# - 7-10 h: 87-107 sr; 10-13 h: ~80; 13-17 h: 55-77; 17-19 h: 67-94 (the evening stable layer);
# - the pattern holds in every month and at every AOD level, while the Angstrom exponent stays at 1.6-1.7.
# Afternoon medians: Jan 65 (829 solutions), Feb 71 (320), Mar 61 (123), Nov 2026 62 (285); all months 66.
# The all-day medians were 77 / 80 / 82 / 75 sr, pulled up by the mornings. April has 5 points, so it is not used.
# The delta-band lookup above gave 50-55 sr from the uncalibrated TR40 delta_v.
# Re-measure each month as AERONET data arrive (the wet season May-Oct is not measured yet).
SA_MEASURED_BY_MONTH = {1: 65.0, 2: 71.0, 3: 61.0, 11: 62.0}
SA_DEFAULT_SR = 66.0


def describe_lidar_ratio_table() -> str:
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    return ", ".join(f"{names[m - 1]} {v:g}" for m, v in sorted(SA_MEASURED_BY_MONTH.items()))


def lidar_ratio_for_month(month: int) -> float:
    """Aerosol lidar ratio S_a [sr] for a calendar month: the measured monthly median, else SA_DEFAULT_SR."""
    return float(SA_MEASURED_BY_MONTH.get(int(month), SA_DEFAULT_SR))


def lidar_ratio_from_delta(delta_v, default_sa: float = 50.0, bands=LIDAR_RATIO_BANDS):
    """Map a δ_v profile to a height-resolved aerosol lidar ratio S_a(R) [sr].

    Each height gets S_a from its δ-classified type band. Where δ is invalid
    (NaN — e.g. cross SNR too low above ~3 km) or ice/cloud (δ >= 0.35, no band),
    `default_sa` is used. This REFINES the S_a assumption (height- and type-aware)
    but does not eliminate it: it is a δ → type → S_a lookup, and low δ is type-
    ambiguous. Returns a float array the shape of `delta_v`.
    """
    d = np.asarray(delta_v, dtype=float)
    sa = np.full(d.shape, float(default_sa), dtype=float)
    for lo, hi, val in bands:
        sa[np.isfinite(d) & (d >= lo) & (d < hi)] = float(val)
    sa[~np.isfinite(d)] = float(default_sa)
    return sa


def fernald_inversion(
    R_m: np.ndarray,
    S_R: np.ndarray,
    R_ref_m: float,
    beta_mol: np.ndarray,
    lidar_ratio_aer=50.0,
    lidar_ratio_mol: float = _SA_MOL,
    beta_aer_ref: float = 0.0,
) -> np.ndarray:
    """
    Fernald (1984) backward inversion separating aerosol from molecular.

    Parameters
    ----------
    R_m           : range array [m], monotonically increasing.
    S_R           : range-corrected signal S(R) = P(R)*R^2 (arbitrary units).
    R_ref_m       : reference range [m] — must be in clean (aerosol-free) air.
    beta_mol      : molecular backscatter [m^-1 sr^-1] on same grid as R_m.
    lidar_ratio_aer : S_a, aerosol extinction-to-backscatter ratio [sr]. Either a
                      scalar (constant profile) OR an array of len(R_m) for a
                      height-resolved S_a(R) (e.g. from lidar_ratio_from_delta).
    lidar_ratio_mol : S_m = 8*pi/3 sr (Rayleigh).
    beta_aer_ref  : assumed beta_aer at R_ref (typically 0).

    Returns
    -------
    beta_aer : aerosol backscatter [m^-1 sr^-1].
    """
    R  = np.asarray(R_m,    float)
    S  = np.asarray(S_R,    float)
    bm = np.asarray(beta_mol, float)
    # Broadcast S_a to a per-bin array so the lidar ratio can vary with height.
    Sa_arr = np.broadcast_to(np.asarray(lidar_ratio_aer, float), R.shape).astype(float)
    Sm = float(lidar_ratio_mol)

    if not (R[0] <= float(R_ref_m) <= R[-1]):
        raise ValueError(
            f"R_ref_m={R_ref_m:.0f} m outside profile range "
            f"[{R[0]:.0f}, {R[-1]:.0f}] m"
        )

    i_ref = int(np.searchsorted(R, float(R_ref_m)))

    beta_total = np.full_like(R, np.nan, float)
    beta_total[i_ref] = float(beta_aer_ref) + float(bm[i_ref])

    for i in range(i_ref - 1, -1, -1):
        Sa    = float(Sa_arr[i])          # local (height-resolved) lidar ratio
        dR    = float(R[i + 1] - R[i])
        A     = (Sa - Sm) * float(bm[i + 1] + bm[i]) * dR
        X_i   = float(S[i])     * np.exp(A)
        X_ip1 = float(S[i + 1])
        bt_ip1 = beta_total[i + 1]
        if not (np.isfinite(bt_ip1) and bt_ip1 > 0.0):
            continue
        denom = (X_ip1 / bt_ip1) + Sa * (X_i + X_ip1) * dR
        if abs(denom) < 1e-300:
            continue
        beta_total[i] = X_i / denom

    return beta_total - bm


# ---------------------------------------------------------------------------
# Inversion — Klett 1981
# ---------------------------------------------------------------------------

def klett_inversion(
    R_m: np.ndarray,
    S_R: np.ndarray,
    R_ref_m: float,
    beta_ref: float = 1e-7,
    k: float = 1.0,
) -> np.ndarray:
    """
    Klett (1981) power-law inversion for total backscatter (no mol. separation).

    beta_ref should equal beta_mol(R_ref) for clean-air Rayleigh normalisation.
    Returns beta_total [m^-1 sr^-1].
    """
    R = np.asarray(R_m, float)
    S = np.asarray(S_R, float)

    if not (R[0] <= float(R_ref_m) <= R[-1]):
        raise ValueError(
            f"R_ref_m={R_ref_m:.0f} m outside profile range "
            f"[{R[0]:.0f}, {R[-1]:.0f}] m"
        )

    i_ref  = int(np.searchsorted(R, float(R_ref_m)))
    S_ref  = float(S[i_ref])
    S_safe = np.where((S > 0) & np.isfinite(S), S, np.nan)
    ref_safe = max(abs(S_ref), 1e-300)

    with np.errstate(invalid="ignore", divide="ignore"):
        integrand = np.exp(np.log(S_safe / ref_safe) / k)

    beta = np.full_like(R, np.nan, float)
    for i in range(len(R)):
        if i > i_ref:
            v = integrand[i]
            beta[i] = float(beta_ref * v) if np.isfinite(v) else np.nan
            continue
        seg   = integrand[i: i_ref + 1]
        seg_r = R[i: i_ref + 1]
        if not np.all(np.isfinite(seg)):
            continue
        integral = float(np.trapezoid(seg, seg_r))
        denom = (1.0 / beta_ref) + (2.0 / k) * integral
        beta[i] = float(integrand[i]) / denom if abs(denom) > 1e-300 else np.nan

    return beta


# ---------------------------------------------------------------------------
# Batch processor — daily NRB profile DataFrame
# ---------------------------------------------------------------------------

# Columns of the one-row AOD table that describe the run rather than hold a profile's AOD;
# readers drop these and treat every other column as a profile time.
AOD_META_COLUMNS = frozenset({"R_ref_m", "lidar_ratio_aer_sr", "S_a_source", "method"})

# Profile screening before the inversion (since 2026-12-01, Nov 2026: 634 profiles):
# - a cloud below the reference (layer_classifier.detect_clouds, the ALT step's detector; it agrees with
#   the Mini-MPL cloud flag on 78 % of profiles) makes the aerosol S_a run through the cloud: all 22
#   profiles with AOD > 1 had one, and 70 of the 91 with AOD ~ 0. Those profiles are left out (NaN,
#   status "cloud"), as in a cloud-screened AOD.
# - a non-positive / masked bin between the profile start and the reference zeroes beta_total there and
#   every bin below it (a single noise bin near 4.5 km gave AOD 0). Gaps up to GAP_FILL_MAX_M are filled
#   log-linearly; a longer gap (e.g. the lowest 1 km masked by day) leaves the profile out ("low_signal").
# - after the inversion, extinction >= ALPHA_CLOUD_PER_M (2 km^-1, smoothed over 60 m) is a cloud the jump
#   test missed: 9 of the 13 Nov profiles where the Mini-MPL saw such a cloud, no false hit. Heavy burning-
#   season smoke reaches ~1-1.5 km^-1, so the limit is kept above it (re-check in March).
GAP_FILL_MAX_M = 150.0
PROFILE_START_M = 150.0      # TR40 profiles start here (nrb_engine.DEFAULT_MIN_RANGE_M)
ALPHA_CLOUD_PER_M = 2.0e-3
ALPHA_SMOOTH_M = 60.0


def _cloud_base_below(R: np.ndarray, S: np.ndarray, r_top: float) -> float:
    """Lowest cloud base (m) below r_top, or NaN (layer_classifier's detector, on the NRB itself)."""
    try:
        import layer_classifier as _lc
    except ImportError:
        return float("nan")
    try:
        cl = _lc.detect_clouds(R, np.where(np.isfinite(S), S, 0.0), None, max_range_m=float(r_top))
    except Exception:
        return float("nan")
    bases = [c["base_m"] for c in cl if c.get("base_m") is not None and c["base_m"] < r_top]
    return float(min(bases)) if bases else float("nan")


def _fill_short_gaps(R: np.ndarray, S: np.ndarray, valid: np.ndarray, lo_m: float, hi_m: float,
                     max_gap_m: float):
    """Fill runs of invalid bins inside [lo_m, hi_m] that are at most max_gap_m long, log-linearly
    between the valid neighbours. Returns (S filled, n bins filled, longest gap left in m)."""
    S = S.copy()
    idx = np.where((R >= lo_m) & (R <= hi_m))[0]
    if idx.size == 0:
        return S, 0, 0.0
    v = valid[idx]
    n_filled, longest = 0, 0.0
    k = 0
    while k < idx.size:
        if v[k]:
            k += 1
            continue
        j = k
        while j < idx.size and not v[j]:
            j += 1
        a, b = idx[k], idx[j - 1]                       # gap = bins a..b
        length = float(R[b] - R[a] + (R[1] - R[0]))
        left, right = a - 1, b + 1
        if (length <= max_gap_m and left >= 0 and right < R.size
                and valid[left] and valid[right]):
            t = (R[a:b + 1] - R[left]) / (R[right] - R[left])
            S[a:b + 1] = np.exp(np.log(S[left]) + t * (np.log(S[right]) - np.log(S[left])))
            n_filled += b - a + 1
        else:
            longest = max(longest, length)
        k = j
    return S, n_filled, longest


def compute_fernald_from_nrb_df(
    df_nrb: pd.DataFrame,
    R_ref_m: float = 5000.0,
    lidar_ratio_aer: float = 50.0,
    method: str = "fernald",
    T_K_scalar: Optional[float] = None,
    P_Pa_scalar: Optional[float] = None,
    sigma_ext_m2_per_g: Optional[float] = None,
    df_delta: Optional[pd.DataFrame] = None,
    screen_profiles: bool = True,
) -> Dict[str, pd.DataFrame]:
    """
    Run Fernald / Klett inversion on every profile column of an NRB DataFrame.

    Parameters
    ----------
    df_nrb          : DataFrame produced by nrb_engine.build_daily_profile_from_folder.
                      Must have a "Range(m)" column followed by timestamp columns.
    R_ref_m         : Reference range [m] in clean (aerosol-free) air.
                      Typical: 4000-8000 m for TR40 nighttime profiles.
    lidar_ratio_aer : Aerosol lidar ratio S_a [sr].
                      Typical 532 nm values: urban ~70, marine ~25, smoke ~80.
    method          : "fernald" (Fernald 1984, recommended) or "klett".
    T_K_scalar      : Uniform temperature [K] for the entire profile (None = Standard Atm).
    P_Pa_scalar     : Uniform pressure [Pa] (None = Standard Atm).
    sigma_ext_m2_per_g : if given (>0), also compute mass concentration profile
                      [µg m⁻³] = α_aer / σ_ext.  See SIGMA_EXT_PRESETS for
                      typical values per particle type.
    screen_profiles : leave out profiles with a cloud below the reference or a signal gap longer than
                      GAP_FILL_MAX_M (NaN), fill shorter gaps (default True; False = the old behaviour).

    Returns
    -------
    dict with DataFrames:
      "beta_aer"  : Range(m) + timestamp columns — aerosol backscatter [m^-1 sr^-1]
      "alpha_aer" : Range(m) + timestamp columns — aerosol extinction  [m^-1]
      "AOD"       : 1-row DataFrame — per-timestamp column-integrated AOD (NaN = screened out)
      "status"    : one row per profile — status (ok / cloud / low_signal / no_signal),
                    cloud_base_m, R_ref_used_m, gap_filled_bins, gap_left_m
      "mass_aer"  : (only when sigma_ext_m2_per_g is given) Range(m) +
                    timestamp columns — aerosol mass concentration [µg m⁻³]
    """
    R = df_nrb["Range(m)"].to_numpy(float)
    ts_cols = [c for c in df_nrb.columns if c != "Range(m)"]

    if len(ts_cols) == 0:
        raise ValueError("df_nrb has no timestamp columns.")

    # Molecular profile (shared — same hardware range grid for all profiles)
    if T_K_scalar is not None and P_Pa_scalar is not None:
        T_arr = np.full_like(R, float(T_K_scalar))
        P_arr = np.full_like(R, float(P_Pa_scalar))
    else:
        T_arr, P_arr = us_standard_atmosphere(R)
    beta_mol = molecular_backscatter_532(R, T_arr, P_arr)

    # Rayleigh beta at reference range (used as beta_ref for Klett)
    i_ref_global = int(np.searchsorted(R, float(R_ref_m)))
    beta_mol_ref = float(beta_mol[min(i_ref_global, len(beta_mol) - 1)])

    # Optional δ_v lookup for a height-resolved S_a(R). Columns are matched to the
    # NRB columns by timestamp name (same when both come from one depol workbook).
    delta_R = None
    delta_map: Dict = {}
    if df_delta is not None and "Range(m)" in getattr(df_delta, "columns", []):
        delta_R = df_delta["Range(m)"].to_numpy(float)
        delta_map = {str(c): df_delta[c].to_numpy(float)
                     for c in df_delta.columns if c != "Range(m)"}

    beta_aer_cols:  Dict = {}
    alpha_aer_cols: Dict = {}
    aod_vals:       Dict = {}
    sa_cols:        Dict = {}   # S_a(R) actually used per column

    ref_snapped = {}   # col -> effective R_ref actually used (when snapped)
    status_rows: List[Dict] = []   # per profile: ok / cloud / low_signal / no_signal
    for col in ts_cols:
        S = df_nrb[col].to_numpy(float)
        # Zero-fill non-positive / non-finite bins before inversion
        valid_S = np.isfinite(S) & (S > 0.0)
        S_in = np.where(valid_S, S, 0.0)
        # Effective reference: the SNR gate masks the signal above the trusted
        # range, so a requested R_ref that lands in that masked/zero region would
        # make the backward Fernald integration hit beta_total=0 and skip the whole
        # boundary layer below (AOD collapses to ~0). Snap R_ref DOWN to the highest
        # bin that still has valid signal ≤ R_ref. Valid (unmasked) cases are
        # unchanged. If nothing is valid at/below R_ref this column stays NaN.
        R_ref_eff = float(R_ref_m)
        i_ref_c = int(np.searchsorted(R, float(R_ref_m)))
        i_ref_c = min(i_ref_c, len(R) - 1)
        if not valid_S[i_ref_c]:
            below = np.where(valid_S[:i_ref_c + 1])[0]
            if below.size:
                R_ref_eff = float(R[below[-1]])
                ref_snapped[col] = R_ref_eff
            else:
                beta_aer_cols[col]  = np.full_like(R, np.nan)
                alpha_aer_cols[col] = np.full_like(R, np.nan)
                aod_vals[col]       = np.nan
                sa_cols[col]        = np.broadcast_to(float(lidar_ratio_aer), R.shape).astype(float)
                status_rows.append({"Time": col, "status": "no_signal", "cloud_base_m": np.nan,
                                    "R_ref_used_m": np.nan, "gap_filled_bins": 0, "gap_left_m": np.nan})
                continue
        # Screening (see GAP_FILL_MAX_M): no cloud below the reference, no long signal gap.
        status, cloud_base, n_fill, gap_left = "ok", float("nan"), 0, 0.0
        if screen_profiles:
            cloud_base = _cloud_base_below(R, S, R_ref_eff)
            if np.isfinite(cloud_base):
                status = "cloud"
            else:
                above = np.where(valid_S & (R >= PROFILE_START_M) & (R <= R_ref_eff))[0]
                if not above.size:
                    gap_left = float(R_ref_eff - PROFILE_START_M)
                else:
                    # gaps inside [first valid bin, R_ref]; a missing start longer than the fill limit
                    # (the lowest part of the profile masked) also leaves the profile out
                    S_fill, n_fill, gap_left = _fill_short_gaps(R, np.where(valid_S, S, np.nan), valid_S,
                                                                float(R[above[0]]), R_ref_eff, GAP_FILL_MAX_M)
                    lead = float(R[above[0]] - PROFILE_START_M)
                    if lead > GAP_FILL_MAX_M:
                        gap_left = max(gap_left, lead)
                    S_in = np.where(np.isfinite(S_fill) & (S_fill > 0), S_fill, 0.0)
                if gap_left > 0:
                    status = "low_signal"
        status_rows.append({"Time": col, "status": status, "cloud_base_m": cloud_base,
                            "R_ref_used_m": R_ref_eff, "gap_filled_bins": int(n_fill),
                            "gap_left_m": gap_left if status == "low_signal" else 0.0})
        if status != "ok":
            beta_aer_cols[col]  = np.full_like(R, np.nan)
            alpha_aer_cols[col] = np.full_like(R, np.nan)
            aod_vals[col]       = np.nan
            sa_cols[col]        = np.broadcast_to(float(lidar_ratio_aer), R.shape).astype(float)
            continue
        # S_a: height-resolved from δ when available for this column, else scalar.
        sa_use = float(lidar_ratio_aer)
        dcol = delta_map.get(str(col))
        if dcol is not None:
            if delta_R is not None and (len(delta_R) != len(R)
                                        or not np.allclose(delta_R, R, atol=1e-6)):
                dcol = np.interp(R, delta_R, dcol, left=np.nan, right=np.nan)
            sa_use = lidar_ratio_from_delta(dcol, default_sa=float(lidar_ratio_aer))
        try:
            if method.lower() == "fernald":
                ba = fernald_inversion(
                    R, S_in, R_ref_eff, beta_mol,
                    lidar_ratio_aer=sa_use,
                )
            else:
                bt = klett_inversion(
                    R, S_in, R_ref_eff,
                    beta_ref=beta_mol_ref,
                )
                ba = bt - beta_mol

            ba = np.where(np.isfinite(ba), np.maximum(ba, 0.0), np.nan)
            aa = sa_use * ba

            valid = np.isfinite(aa)
            aod = float(np.trapezoid(np.where(valid, aa, 0.0), R)) if valid.any() else np.nan

        except Exception:
            ba  = np.full_like(R, np.nan)
            aa  = np.full_like(R, np.nan)
            aod = np.nan

        # A cloud the jump test missed (inside haze, gradual base): extinction that no aerosol reaches.
        if screen_profiles and np.isfinite(aa).any():
            n_s = max(1, int(round(ALPHA_SMOOTH_M / float(np.nanmedian(np.diff(R))))))
            a_s = pd.Series(aa).rolling(n_s, center=True, min_periods=1).mean().to_numpy()
            hit = np.where((a_s >= ALPHA_CLOUD_PER_M) & (R >= PROFILE_START_M) & (R <= R_ref_eff))[0]
            if hit.size:
                status_rows[-1].update(status="cloud", cloud_base_m=float(R[hit[0]]))
                ba = np.full_like(R, np.nan)
                aa = np.full_like(R, np.nan)
                aod = np.nan

        beta_aer_cols[col]  = ba
        alpha_aer_cols[col] = aa
        aod_vals[col]       = aod
        sa_cols[col]        = np.broadcast_to(sa_use, R.shape).astype(float)

    def _frame(cols_dict: Dict) -> pd.DataFrame:
        df = pd.DataFrame({"Range(m)": R})
        for col, arr in cols_dict.items():
            df[col] = arr
        return df

    df_beta  = _frame(beta_aer_cols)
    df_alpha = _frame(alpha_aer_cols)
    df_aod   = pd.DataFrame([{
        "R_ref_m":            R_ref_m,
        "lidar_ratio_aer_sr": lidar_ratio_aer,
        "S_a_source":         "delta_v" if delta_map else "constant",
        "method":             method,
        **aod_vals,
    }])

    out = {"beta_aer": df_beta, "alpha_aer": df_alpha, "AOD": df_aod,
           "lidar_ratio": _frame(sa_cols), "status": pd.DataFrame(status_rows)}

    if sigma_ext_m2_per_g is not None and float(sigma_ext_m2_per_g) > 0:
        mass_cols = {col: compute_mass_concentration(arr, sigma_ext_m2_per_g)
                     for col, arr in alpha_aer_cols.items()}
        out["mass_aer"] = _frame(mass_cols)

    return out


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    R = np.linspace(50, 9000, 2000)
    T_k, P_pa = us_standard_atmosphere(R)
    bm = molecular_backscatter_532(R, T_k, P_pa)

    # Synthetic aerosol layer 500-1500 m
    ba_true = np.zeros_like(R)
    ba_true[(R > 500) & (R < 1500)] = 5e-6

    Sa = 50.0
    alpha_total = _SA_MOL * bm + Sa * ba_true
    tau = np.cumsum(alpha_total) * (R[1] - R[0])
    P = (bm + ba_true) * np.exp(-2 * tau) / R**2
    S = P * R**2

    ba_rec = fernald_inversion(R, S, R_ref_m=7000.0, beta_mol=bm,
                               lidar_ratio_aer=Sa)

    i1000 = int(np.argmin(np.abs(R - 1000)))
    print(f"True beta_aer @ 1000 m : {ba_true[i1000]:.3e} m^-1 sr^-1")
    print(f"Recovered             : {ba_rec[i1000]:.3e} m^-1 sr^-1")
    err = abs(ba_rec[i1000] - ba_true[i1000]) / ba_true[i1000] * 100
    print(f"Relative error        : {err:.1f}%")
