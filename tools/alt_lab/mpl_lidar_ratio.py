"""Roadmap S6, step 5: column lidar ratio S_a from the Mini-MPL + AERONET (Jan-May 2026 by default;
--aeronet / --months / --tag for other months, e.g. Nov 2026 from the Auto run day folders).

For each AERONET L1.5 AOD(532) (Chiang Mai Met Station; local = UTC + 7 h): the MPL profiles within
+/-30 min, none with an MPL cloud base below 6 km, are averaged. Total MPL signal = co + 2*cross
(the hybrid linear/circular scheme, Flynn et al. 2007 Eq. 1). Fernald backward from 5.0 km
(beta_aer = 0 there; signal smoothed over 7 bins = 210 m); below the first bin (120 m) the extinction
is held at the first-bin value. S_a (constant with height) is solved so the lidar AOD from the ground
to 5.0 km equals the AERONET AOD. Skipped when the averaged co-pol SNR at 5.0 km is < 3.
Caveats: aerosol above 5.0 km (burning season) and at the reference make S_a too high; the MPL
overlap correction below ~0.3 km matters for a thick, low smoke layer.
Writes results/mpl_lidar_ratio.csv and prints monthly medians (vs MPL's fixed 30 sr, our default 50 sr).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).parent
REPO = H.parents[1]
sys.path.insert(0, str(H))
sys.path.insert(0, str(REPO))
import aeronet_loader as al  # noqa: E402
from fernald_engine import fernald_inversion, molecular_backscatter_532  # noqa: E402

R_REF_M, SMOOTH_BINS, MATCH_MIN, LR_RANGE = 5000.0, 7, 30, (10.0, 150.0)


def load_months(months):
    keys = ("t_lt", "copol_nrb", "crosspol_nrb", "copol_snr", "clouds")
    parts = [np.load(H / "cache_mpl" / f"{m}.npz") for m in months]
    Z = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    Z["r_km"] = parts[0]["r_km"]
    return Z


def lidar_aod(r, S, bm, sa):
    beta = fernald_inversion(r, S, R_REF_M, bm, lidar_ratio_aer=sa)
    i_ref = int(np.searchsorted(r, R_REF_M))
    a = sa * np.where(np.isfinite(beta[:i_ref]), beta[:i_ref], 0.0)
    return float(np.trapezoid(a, r[:i_ref]) + a[0] * r[0])


def solve_sa(r, S, bm, aod):
    lo, hi = LR_RANGE
    f_lo, f_hi = lidar_aod(r, S, bm, lo) - aod, lidar_aod(r, S, bm, hi) - aod
    if not (np.isfinite(f_lo) and np.isfinite(f_hi)) or f_lo * f_hi > 0:
        return np.nan
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        f = lidar_aod(r, S, bm, mid) - aod
        if f_lo * f <= 0:
            hi = mid
        else:
            lo, f_lo = mid, f
        if hi - lo < 0.25:
            break
    return 0.5 * (lo + hi)


def main():
    import argparse
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="column lidar ratio from the Mini-MPL + AERONET")
    ap.add_argument("--aeronet", type=Path,
                    default=REPO / "MPL data" / "AERONET_Chiang_Mai_Met_Sta_2026-Jan-May_L1.5.lev15")
    ap.add_argument("--months", nargs="+", default=["202601", "202602", "202603", "202604", "202605"],
                    help="cache_mpl months (build them first with build_mpl_cache.py)")
    ap.add_argument("--tag", default="", help="writes results/mpl_lidar_ratio_<tag>.csv")
    args = ap.parse_args()
    A = al.load_aeronet_lev(args.aeronet)
    A["t_lt"] = A.Time + pd.Timedelta(hours=7)
    A = A[A.AOD_532nm.notna()].reset_index(drop=True)
    Z = load_months(args.months)
    t = pd.DatetimeIndex(Z["t_lt"])
    r = Z["r_km"].astype(float) * 1000.0
    keep = r <= 6000
    r = r[keep]
    bm = molecular_backscatter_532(r)
    base = np.where(np.isfinite(Z["clouds"][:, :, 0]), Z["clouds"][:, :, 0], np.inf).min(axis=1)
    i_ref = int(np.searchsorted(r, R_REF_M))
    rows = []
    for a in A.itertuples():
        m = np.where(np.abs((t - a.t_lt).total_seconds()) <= MATCH_MIN * 60)[0]
        if m.size < 3 or np.any(base[m] < 6.0):
            continue
        tot = (Z["copol_nrb"][m] + 2.0 * Z["crosspol_nrb"][m])[:, keep].astype(float).mean(axis=0)
        # SNR of the averaged profile ~ single-profile SNR x sqrt(number averaged)
        snr_ref = float(np.nanmedian(Z["copol_snr"][m][:, keep][:, i_ref])) * np.sqrt(m.size)
        if not np.isfinite(snr_ref) or snr_ref < 3:
            continue
        S = pd.Series(tot).rolling(SMOOTH_BINS, center=True, min_periods=1).mean().to_numpy()
        if not (S[i_ref] > 0):
            continue
        sa = solve_sa(r, S, bm, float(a.AOD_532nm))
        rows.append(dict(t_lt=a.t_lt, aod532=a.AOD_532nm, angstrom=a.Angstrom_440_675, n_mpl=m.size,
                         snr_ref=snr_ref, S_a=sa))
    D = pd.DataFrame(rows, columns=["t_lt", "aod532", "angstrom", "n_mpl", "snr_ref", "S_a"])
    D.to_csv(H / "results" / f"mpl_lidar_ratio{'_' + args.tag if args.tag else ''}.csv", index=False, encoding="utf-8-sig")
    ok = D[D.S_a.notna()]
    print(f"AERONET points {len(A)} · matched cloud-free with SNR ok {len(D)} · solved {len(ok)}")
    g = ok.groupby(ok.t_lt.dt.strftime("%Y-%m"))
    print(pd.DataFrame({"n": g.S_a.size(), "S_a median": g.S_a.median(), "S_a p25": g.S_a.quantile(.25),
                        "S_a p75": g.S_a.quantile(.75), "AOD median": g.aod532.median(),
                        "Angstrom median": g.angstrom.median()}).round(2).to_string())
    for lo_, hi_ in ((0, 0.3), (0.3, 0.6), (0.6, 1.0), (1.0, 9)):
        s = ok[(ok.aod532 >= lo_) & (ok.aod532 < hi_)]
        if len(s):
            print(f"  AOD {lo_}-{hi_}: n {len(s)} · S_a median {s.S_a.median():.0f} sr (IQR {s.S_a.quantile(.25):.0f}-{s.S_a.quantile(.75):.0f})")


if __name__ == "__main__":
    main()
