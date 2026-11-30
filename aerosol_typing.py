"""Two-axis aerosol typing for the TR40: calibrated particle depolarization (shape) x attenuated
scattering ratio (amount).

  delta_cal = K * delta_v                       K = delta_MPL / delta_TR40 (cross-calibration on the co-located
                                                Mini-MPL; 3.22 from the Nov 2026 nights, tools/alt_lab/delta_cal.py;
                                                re-measure after any receiver change, e.g. the 0.2 nm filter)
  R_att     = NRB / beta_mol, normalised to 1 at 4.5-5.5 km (no extinction correction: reads ~1.2-1.3x R)
  delta_p   = [(1+dm) dc R - dm (1+dc)] / [(1+dm) R - (1+dc)]     (dc = delta_cal, dm = delta_mol of the receiver)

Classes (codes are stable; thresholds from typical 532 nm values — smoke / urban delta_p 0.02-0.08,
polluted dust 0.1-0.25, dust ~0.3; Burton et al. 2012, Groß et al. 2013 — and checked on the Mini-MPL
year: the burning season is dominated by class 1; TR40 x K and MPL agree on 85 % of shared layers):
  0 clean air            R_att < 1.3 (too little aerosol to type)
  1 dense spherical      delta_p < 0.08 and R_att >= 5        biomass smoke / heavy haze
  2 light spherical      delta_p < 0.08 and 1.3 <= R_att < 5  background / urban haze
  3 mixed                0.08 <= delta_p < 0.20               smoke or haze mixed with dust
  4 dust                 delta_p >= 0.20 and R_att < 100
  5 cloud                R_att >= 100
  6 no type              delta or R_att missing (low SNR, no reference)
The data form a continuum: the class edges (R_att 5 especially) are conventions, not natural gaps.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

K_DEFAULT = 3.22
R_REF_M = (4500.0, 5500.0)
TYPING_RMIN_M = 150.0       # TR40 profiles start here (overlap O ~ 0.99 at 149 m); below = "no type".
                            # Typing below 200 m is fine (user, 2026-11-30), so no higher cut.
R_CLEAN, R_DENSE, R_CLOUD = 1.3, 5.0, 100.0
DP_SPHERICAL, DP_DUST = 0.08, 0.20

CLASS_NAMES = ["clean air", "dense spherical (smoke / heavy haze)", "light spherical (haze)",
               "mixed (smoke/haze + dust)", "dust", "cloud", "no type"]
CLASS_COLORS = ["#e9e7e1", "#eb6834", "#2a78d6", "#e87ba4", "#eda100", "#1baf7a", "#6f6e69"]


def r_att(r_m, nrb, ref_m=R_REF_M) -> np.ndarray:
    """NRB / beta_mol normalised to 1 in the reference window. nrb: (..., n_range) on r_m.
    NaN where the reference window holds no positive signal."""
    from fernald_engine import molecular_backscatter_532
    r = np.asarray(r_m, float)
    att = np.asarray(nrb, float) / molecular_backscatter_532(r)
    ref = (r >= ref_m[0]) & (r <= ref_m[1])
    with np.errstate(invalid="ignore"):
        norm = np.nanmedian(np.where(att[..., ref] > 0, att[..., ref], np.nan), axis=-1, keepdims=True)
    return att / np.where(norm > 0, norm, np.nan)


def delta_p(delta_cal, R, delta_mol) -> np.ndarray:
    """Particle depolarization from the calibrated volume delta and R; NaN where R < 1.3 or the
    denominator is not positive."""
    dc, R = np.asarray(delta_cal, float), np.asarray(R, float)
    dm = float(delta_mol)
    den = (1 + dm) * R - (1 + dc)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = ((1 + dm) * dc * R - dm * (1 + dc)) / den
    return np.where((den > 0) & (R >= R_CLEAN), out, np.nan)


def classify(delta_cal, R, delta_mol) -> np.ndarray:
    """Class codes 0-6 (int8) for calibrated volume delta and R_att of the same shape."""
    dc, R = np.asarray(delta_cal, float), np.asarray(R, float)
    dp = delta_p(dc, R, delta_mol)
    c = np.full(dc.shape, 6, np.int8)
    fin_r = np.isfinite(R)
    c[fin_r & (R < R_CLEAN)] = 0
    ok = np.isfinite(dp) & fin_r & (R >= R_CLEAN) & (R < R_CLOUD)
    c[ok & (dp < DP_SPHERICAL) & (R >= R_DENSE)] = 1
    c[ok & (dp < DP_SPHERICAL) & (R < R_DENSE)] = 2
    c[ok & (dp >= DP_SPHERICAL) & (dp < DP_DUST)] = 3
    c[ok & (dp >= DP_DUST)] = 4
    c[fin_r & (R >= R_CLOUD)] = 5
    return c


def mask_low(r_m, classes, rmin_m: float = TYPING_RMIN_M) -> np.ndarray:
    """Set the classes below rmin_m (below the TR40 profile start) to 6 "no type".
    classes: (n_range, ...) aligned with r_m on axis 0."""
    c = np.array(classes, copy=True)
    c[np.asarray(r_m, float) < rmin_m] = 6
    return c


def describe(k: Optional[float], delta_mol: float) -> str:
    return (f"two-axis typing: delta_cal = {k:g} x delta_v (cross-calibrated on the Mini-MPL), R_att = NRB/beta_mol "
            f"= 1 at {R_REF_M[0]:.0f}-{R_REF_M[1]:.0f} m, delta_p with delta_mol {delta_mol:g}; classes 0 clean "
            f"(R<{R_CLEAN}) · 1 dense spherical (dp<{DP_SPHERICAL}, R>={R_DENSE}) · 2 light spherical · 3 mixed "
            f"(dp {DP_SPHERICAL}-{DP_DUST}) · 4 dust (dp>={DP_DUST}) · 5 cloud (R>={R_CLOUD}) · 6 no type "
            f"(also below {TYPING_RMIN_M:.0f} m, the profile start)")
