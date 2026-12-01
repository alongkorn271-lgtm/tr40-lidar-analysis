"""Two-axis aerosol typing for the TR40: calibrated particle depolarization (shape) x attenuated
scattering ratio (amount).

  delta_cal = K(z) * delta_v                    K = delta_MPL / delta_TR40 (cross-calibration on the co-located
                                                Mini-MPL, Nov 2026 nights): 3.36 in the far field (1.0-1.5 km) and
                                                lower near the ground (1.41 at 180 m -> 3.36 at 900 m), because the
                                                near-field pulse makes the parallel analog undershoot (150-250 m) and
                                                leaves an additive tail in the perpendicular channel (150-700 m), so
                                                the raw delta reads up to 2.3x high there (tools/alt_lab/
                                                nearfield_check.py; leave-one-night-out: delta_cal = MPL within 1-3 %
                                                from 180 m up). Re-measure after any receiver change (0.2 nm filter).
  R_att     = NRB / beta_mol, normalised to 1 at 4.5-5.5 km (no extinction correction: reads ~1.2-1.3x R);
              for the TR40 divided by the near-range parallel shape (PAR_NEAR_TABLE, 0.68 at 180 m) and put
              on the Mini-MPL scale, 1 + (R - 1) x 0.73 (R_SCALE_TR40)
  delta_p   = [(1+dm) dc R - dm (1+dc)] / [(1+dm) R - (1+dc)]     (dc = delta_cal, dm = delta_mol of the receiver)

Classes (codes are stable; thresholds from typical 532 nm values — smoke / urban delta_p 0.02-0.08 (aged
smoke up to ~0.10), polluted dust 0.1-0.25, dust ~0.3; Burton et al. 2012, Groß et al. 2013 — and checked
on the Mini-MPL year: the burning season is dominated by class 1):
  0 clean air            R_att < 1.3 (too little aerosol to type)
  1 dense spherical      delta_p < 0.10 and R_att >= 5        biomass smoke / heavy haze
  2 light spherical      delta_p < 0.10 and 1.3 <= R_att < 5  background / urban haze
  3 mixed                0.10 <= delta_p < 0.20               smoke or haze mixed with dust
The spherical / mixed edge is 0.10 since 2026-12-01 (was 0.08; tools/alt_lab/dp_threshold.py):
- The Nov 2026 haze sits at delta_p 0.062-0.067 (both lidars), and the night-to-night K uncertainty is 15 %.
  At 0.08, layers flipped class on calibration noise.
- At 0.10, TR40 and MPL agree on 92 % of the aerosol layers at night (81 % before; 81 % against 58 % at
  200-500 m).
- The MPL's daily mixed share still follows AERONET's fine-mode fraction (Spearman -0.57).
- AERONET's coarse share is only 7 %.
  4 dust                 delta_p >= 0.20 and R_att < 100
  5 cloud                R_att >= 100
  6 no type              delta or R_att missing (low SNR, no reference)
The data form a continuum: the class edges (R_att 5 especially) are conventions, not natural gaps.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

K_DEFAULT = 3.36            # far-field K (1.0-1.5 km); was 3.22 = the median over 0.5-2.5 km before K(z)
# K(z) near the ground: median delta_MPL/delta_TR40 per 60-m layer, 87 Nov 2026 night profiles / 15 nights.
# Constant below 180 m, K_DEFAULT above 900 m. A user K scales the whole profile (K(z) * K / K_DEFAULT).
K_NEAR_TABLE = ((180.0, 1.41), (240.0, 1.91), (300.0, 2.27), (360.0, 2.55), (420.0, 2.81), (480.0, 2.96),
                (540.0, 3.04), (600.0, 3.15), (660.0, 3.20), (720.0, 3.26), (780.0, 3.25), (840.0, 3.33),
                (900.0, 3.36))
# K(z) when the perpendicular near-field tail has already been subtracted as an A(R) (file
# 'file excel and pdf/afterpulse/NearFieldTail-perp-2026-11/', tools/alt_lab/perp_tail_AR.py): what is
# left follows the parallel undershoot / excess. Leave-one-night-out values, scaled so 900 m = K_DEFAULT.
K_NEAR_TABLE_TAILFREE = ((180.0, 2.33), (240.0, 3.16), (300.0, 3.52), (360.0, 3.72), (420.0, 3.75), (480.0, 3.83),
                         (540.0, 3.72), (600.0, 3.62), (660.0, 3.47), (720.0, 3.40), (780.0, 3.34), (840.0, 3.39),
                         (900.0, 3.36))
# The tail file's A(R) at 200-300 m is ~350-750 MHz; a perpendicular A(R) with at least half of
# PERP_TAIL_REF_MHZ there counts as "tail removed" (the 25-27 Nov test file is ~0).
PERP_TAIL_REF_MHZ = 450.0
R_REF_M = (4500.0, 5500.0)
TYPING_RMIN_M = 150.0       # TR40 profiles start here (overlap O ~ 0.99 at 149 m); below = "no type".
                            # Typing below 200 m is fine (user, 2026-11-30), so no higher cut.
R_CLEAN, R_DENSE, R_CLOUD = 1.3, 5.0, 100.0
DP_SPHERICAL, DP_DUST = 0.10, 0.20       # spherical / mixed edge 0.08 until 2026-12-01 (see the docstring)

CLASS_NAMES = ["clean air", "dense spherical (smoke / heavy haze)", "light spherical (haze)",
               "mixed (smoke/haze + dust)", "dust", "cloud", "no type"]
CLASS_COLORS = ["#e9e7e1", "#eb6834", "#2a78d6", "#e87ba4", "#eda100", "#1baf7a", "#6f6e69"]


# Shape of the TR40 parallel NRB against the Mini-MPL near the ground (median TR40/MPL per 60-m layer,
# 1 = same shape as at 0.6-1.2 km; same 87 night profiles): the parallel analog undershoots after the
# near-field pulse (0.68 at 180 m). R_att of the TR40 is divided by it; 1 above 840 m.
PAR_NEAR_TABLE = ((180.0, 0.68), (240.0, 0.90), (300.0, 1.04), (360.0, 1.10), (420.0, 1.13), (480.0, 1.15),
                  (540.0, 1.10), (600.0, 1.08), (660.0, 1.05), (720.0, 1.02), (780.0, 1.01), (840.0, 1.00))


# TR40 R_att reads high against the Mini-MPL at every height: median (R_MPL - 1)/(R_TR40 - 1) = 0.73 over
# 0.5-2.5 km (1,112 layer pairs; per night 0.58-0.80, so partly the TR40's 4.5-5.5 km reference).
# Leave-one-night-out: same class 47 -> 69 % at 200-500 m, 85 -> 86 % at 1-2.5 km.
R_SCALE_TR40 = 0.73


def par_shape(r_m) -> np.ndarray:
    z = np.array([a for a, _ in PAR_NEAR_TABLE]); v = np.array([b for _, b in PAR_NEAR_TABLE])
    return np.interp(np.asarray(r_m, float), z, v, left=v[0], right=1.0)


def k_of_range(r_m, k_far: float = K_DEFAULT, perp_tail_removed: bool = False) -> np.ndarray:
    """K(z) on r_m: the near-range table (the tail-free one when the perpendicular near-field tail was
    subtracted as an A(R)), K_DEFAULT above 900 m, all scaled by k_far / K_DEFAULT."""
    table = K_NEAR_TABLE_TAILFREE if perp_tail_removed else K_NEAR_TABLE
    z = np.array([a for a, _ in table]); k = np.array([b for _, b in table])
    return np.interp(np.asarray(r_m, float), z, k, left=k[0], right=K_DEFAULT) * (float(k_far) / K_DEFAULT)


def perp_tail_removed(r_m, afterpulse_perp) -> bool:
    """True when the perpendicular A(R) holds the near-field tail (>= half of PERP_TAIL_REF_MHZ at 200-300 m)."""
    if afterpulse_perp is None:
        return False
    a = np.asarray(afterpulse_perp, float)
    m = (np.asarray(r_m, float) >= 200) & (np.asarray(r_m, float) <= 300)
    return bool(m.any() and np.nanmax(a[m]) >= 0.5 * PERP_TAIL_REF_MHZ)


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


def r_att_tr40(r_m, nrb_par, ref_m=R_REF_M) -> np.ndarray:
    """TR40 R_att on the Mini-MPL scale: the near-range parallel shape removed, then (R - 1) x R_SCALE_TR40."""
    return 1.0 + (r_att(r_m, nrb_par, ref_m) / par_shape(r_m) - 1.0) * R_SCALE_TR40


def delta_p(delta_cal, R, delta_mol) -> np.ndarray:
    """Particle depolarization from the calibrated volume delta and R; NaN where R < 1.3 or the
    denominator is not positive."""
    dc, R = np.asarray(delta_cal, float), np.asarray(R, float)
    dm = float(delta_mol)
    den = (1 + dm) * R - (1 + dc)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = ((1 + dm) * dc * R - dm * (1 + dc)) / den
    return np.where((den > 0) & (R >= R_CLEAN), out, np.nan)


def classify(delta_cal, R, delta_mol, dp_spherical: float = DP_SPHERICAL) -> np.ndarray:
    """Class codes 0-6 (int8) for calibrated volume delta and R_att of the same shape.
    dp_spherical: the spherical / mixed edge of delta_p (default DP_SPHERICAL; a test value for studies)."""
    dc, R = np.asarray(delta_cal, float), np.asarray(R, float)
    dp = delta_p(dc, R, delta_mol)
    c = np.full(dc.shape, 6, np.int8)
    fin_r = np.isfinite(R)
    c[fin_r & (R < R_CLEAN)] = 0
    ok = np.isfinite(dp) & fin_r & (R >= R_CLEAN) & (R < R_CLOUD)
    c[ok & (dp < dp_spherical) & (R >= R_DENSE)] = 1
    c[ok & (dp < dp_spherical) & (R < R_DENSE)] = 2
    c[ok & (dp >= dp_spherical) & (dp < DP_DUST)] = 3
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
    return (f"two-axis typing: delta_cal = K(z) x delta_v, K = {k:g} above 900 m and the near-range table below "
            f"({K_NEAR_TABLE[0][1] * k / K_DEFAULT:.2f} at {K_NEAR_TABLE[0][0]:.0f} m; cross-calibrated on the Mini-MPL), "
            f"R_att = NRB/beta_mol (TR40: near-range parallel shape removed, (R-1) x {R_SCALE_TR40}) "
            f"= 1 at {R_REF_M[0]:.0f}-{R_REF_M[1]:.0f} m, delta_p with delta_mol {delta_mol:g}; classes 0 clean "
            f"(R<{R_CLEAN}) · 1 dense spherical (dp<{DP_SPHERICAL}, R>={R_DENSE}) · 2 light spherical · 3 mixed "
            f"(dp {DP_SPHERICAL}-{DP_DUST}) · 4 dust (dp>={DP_DUST}) · 5 cloud (R>={R_CLOUD}) · 6 no type "
            f"(also below {TYPING_RMIN_M:.0f} m, the profile start)")
