"""Why the TR40 Fernald AOD reads high against AERONET in the afternoon (Nov 2026: TR40/AERONET 0.90 at 7-10 h,
0.96 at 10-14 h, 1.64 at 14-18 h).

Splits the excess into a part common to both lidars (the Mini-MPL + AERONET column lidar ratio itself falls from
87 sr in the morning to 61 sr in the afternoon, results/mpl_lidar_ratio_202611.csv) and a TR40-only part, by
comparing the TR40 with the co-located Mini-MPL directly: both inverted with Fernald from 5 km at the same S_a,
integrated over the same 150 m - 5 km, per layer and per hour. Only TR40 profiles Fernald kept ("ok") and MPL
profiles without a cloud below 5 km within +/-10 min are used.

Reads (read-only) the re-run NRB workbooks (sheet "NRB profile") from the team folder, the Mini-MPL cache
cache_mpl/202611.npz (build_mpl_cache.py 202611 --src ...) and the AERONET L1.5 file.
Writes results/afternoon_aod.csv and prints the tables.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).parent
REPO = H.parents[1]
sys.path.insert(0, str(REPO))
import aeronet_loader as al  # noqa: E402
import fernald_engine as fe  # noqa: E402

ROOT = Path(json.load(open(REPO / "auto_config.local.json", encoding="utf-8"))["root"]) / "November-2026"
AERONET = REPO / "MPL data" / "aeronet_download_2026-11" / "AERONET_Chiang_Mai_Met_Sta_2026-Nov_L1.5.lev15"
SA, R_REF = 75.0, 5000.0
LAYERS = ((150, 500), (500, 1000), (1000, 2000), (2000, 5000))
MPL_WIN_MIN, AER_WIN_MIN = 10, 15
DAYS = ["2026-11-%02d" % d for d in (1, 2, 3, 4, 5, 6, 9, 10, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 24, 30)]


def layer_aod(r, alpha):
    out = {}
    for lo, hi in LAYERS:
        m = (r >= lo) & (r <= hi) & np.isfinite(alpha)
        out[f"{lo}-{hi}"] = float(np.trapezoid(alpha[m], r[m])) if m.sum() > 1 else np.nan
    return out


def mpl_alpha(Z, t, r_m, bm):
    """Mini-MPL extinction at S_a (co + 2 cross, +/-10 min mean, 7-bin smoothing, Fernald from 5 km); None if
    there is a cloud below 5 km in the window or no MPL profile."""
    tt = pd.DatetimeIndex(Z["t_lt"])
    m = np.where(np.abs((tt - t).total_seconds()) <= MPL_WIN_MIN * 60)[0]
    if m.size < 2:
        return None
    base = np.where(np.isfinite(Z["clouds"][m, :, 0]), Z["clouds"][m, :, 0], np.inf).min()
    if base < 5.0:
        return None
    keep = Z["r_km"] * 1000.0 <= 6000
    S = (Z["copol_nrb"][m] + 2.0 * Z["crosspol_nrb"][m])[:, keep].astype(float).mean(axis=0)
    S = pd.Series(S).rolling(7, center=True, min_periods=1).mean().to_numpy()
    if not S[int(np.searchsorted(r_m, R_REF))] > 0:
        return None
    # same rule as fernald_engine: fill gaps up to 150 m, skip the profile when a longer one is left
    valid = np.isfinite(S) & (S > 0)
    S, _, gap_left = fe._fill_short_gaps(r_m, np.where(valid, S, np.nan), valid, 150.0, R_REF, fe.GAP_FILL_MAX_M)
    if gap_left > 0:
        return None
    beta = fe.fernald_inversion(r_m, np.where(np.isfinite(S) & (S > 0), S, 0.0), R_REF, bm, lidar_ratio_aer=SA)
    return SA * np.where(np.isfinite(beta), np.maximum(beta, 0.0), np.nan)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    A = al.load_aeronet_lev(AERONET)
    A["t_lt"] = A.Time + pd.Timedelta(hours=7)
    A = A[A.AOD_532nm.notna()]
    Z = np.load(H / "cache_mpl" / "202611.npz")
    r_mpl = Z["r_km"][Z["r_km"] * 1000.0 <= 6000].astype(float) * 1000.0
    bm_mpl = fe.molecular_backscatter_532(r_mpl)
    rows = []
    for day in DAYS:
        out = ROOT / day / "out"
        df = pd.read_excel(out / f"NRB-{day}.xlsx", sheet_name="NRB profile")
        df = df.rename(columns={df.columns[0]: "Range(m)"})
        r = df["Range(m)"].to_numpy(float)
        res = fe.compute_fernald_from_nrb_df(df, R_ref_m=R_REF, lidar_ratio_aer=SA, method="fernald")
        st = res["status"].set_index("Time")["status"]
        for c in df.columns[1:]:
            if st.get(c) != "ok":
                continue
            t = pd.Timestamp(c)
            a_tr = res["alpha_aer"][c].to_numpy(float)
            row = dict(day=day, t=t, hour=t.hour, tr_aod=float(res["AOD"][c].iloc[0]))
            row.update({f"tr_{k}": v for k, v in layer_aod(r, a_tr).items()})
            a_mp = mpl_alpha(Z, t, r_mpl, bm_mpl)
            if a_mp is not None:
                lm = layer_aod(r_mpl, a_mp)
                row.update({f"mpl_{k}": v for k, v in lm.items()})
                row["mpl_aod"] = float(sum(lm.values())) if all(np.isfinite(list(lm.values()))) else np.nan
            w = A[(A.t_lt >= t - pd.Timedelta(minutes=AER_WIN_MIN)) & (A.t_lt <= t + pd.Timedelta(minutes=AER_WIN_MIN))]
            if len(w):
                row.update(aer_aod=float(w.AOD_532nm.median()), aer_n=len(w), aer_sd=float(w.AOD_532nm.std()))
            rows.append(row)
    D = pd.DataFrame(rows)
    D.to_csv(H / "results" / "afternoon_aod.csv", index=False, encoding="utf-8-sig")

    def grp(name, sel):
        return D[sel].groupby(pd.cut(D[sel].hour, [0, 7, 10, 14, 18, 24], right=False,
                                     labels=["0-7", "7-10", "10-14", "14-18", "18-24"]), observed=True)

    both = D.mpl_aod.notna()
    print(f"TR40 'ok' profiles {len(D)} · with a cloud-free MPL match {int(both.sum())} · with AERONET {int(D.aer_aod.notna().sum())}")
    print("\nTR40 / MPL (same S_a, same 150 m-5 km), median per hour band:")
    g = grp("tm", both)
    print(pd.DataFrame({"n": g.size(), "TR40 AOD": g.tr_aod.median(), "MPL AOD": g.mpl_aod.median(),
                        "TR40/MPL": g.apply(lambda s: np.nanmedian(s.tr_aod / s.mpl_aod))}).round(3).to_string())
    print("\nTR40 / MPL per layer (median of the layer ratio), per hour band:")
    lay = {}
    for lo, hi in LAYERS:
        k = f"{lo}-{hi}"
        lay[k] = g.apply(lambda s, k=k: np.nanmedian(s[f"tr_{k}"] / s[f"mpl_{k}"]))
    print(pd.DataFrame(lay).round(2).to_string())
    print("\nshare of the AOD per layer (TR40 / MPL), per hour band:")
    sh = {}
    for lo, hi in LAYERS:
        k = f"{lo}-{hi}"
        sh[f"TR40 {k}"] = g.apply(lambda s, k=k: np.nanmedian(s[f"tr_{k}"] / s.tr_aod))
        sh[f"MPL {k}"] = g.apply(lambda s, k=k: np.nanmedian(s[f"mpl_{k}"] / s.mpl_aod))
    print((pd.DataFrame(sh) * 100).round(0).to_string())
    m3 = both & D.aer_aod.notna()
    g3 = grp("ta", m3)
    print("\nwith AERONET (daytime): median ratios per hour band")
    print(pd.DataFrame({"n": g3.size(), "TR40/AERONET": g3.apply(lambda s: np.nanmedian(s.tr_aod / s.aer_aod)),
                        "MPL/AERONET": g3.apply(lambda s: np.nanmedian(s.mpl_aod / s.aer_aod)),
                        "TR40/MPL": g3.apply(lambda s: np.nanmedian(s.tr_aod / s.mpl_aod)),
                        "AERONET sd in 30 min": g3.aer_sd.median()}).round(2).to_string())


if __name__ == "__main__":
    main()
