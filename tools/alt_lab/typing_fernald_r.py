"""Aerosol typing with the Fernald backscatter ratio as the amount axis, against the attenuated ratio R_att.

The typing (aerosol_typing.py) uses R_att = NRB / beta_mol (no extinction correction, ~1.2-1.3x the true R)
and, for the TR40, an empirical 0.73 on (R - 1) to land on the Mini-MPL scale. With the measured lidar ratio
and the cloud/gap screening, Fernald now gives R = 1 + beta_aer / beta_mol directly. This compares, for the
same air (Nov 2026 nights 20-05 h, 100-m layers 200-2500 m, MPL within +/-15 min, no MPL cloud below 4 km):

  A  current:        TR40 r_att_tr40 (near-range shape, x0.73)  vs  MPL R_att
  B  Fernald R:      TR40 R_F                                   vs  MPL R_F (co + 2 cross, same S_a, same rule)
  C  Fernald R + s:  TR40 1 + (R_F - 1) s                       vs  MPL R_F, s = TR40->MPL scale, leave-one-night-out

delta: TR40 delta_v x K(z) (tail-free table: cache_pol holds the re-run, tail-removed data), MPL depol (fill dropped).
Reads cache_pol/<day>_pol.npz (build_pol_cache.py) and cache_mpl/202611.npz. Writes results/typing_fernald_r.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).parent
REPO = H.parents[1]
sys.path.insert(0, str(REPO))
import aerosol_typing as at  # noqa: E402
import fernald_engine as fe  # noqa: E402

SA = fe.lidar_ratio_for_month(11)
DMOL_TR40, DMOL_MPL = 0.0042, 0.0058
LAYERS = np.arange(200, 2501, 100)
MATCH_MIN = 15


def fernald_R(r, S_cols, times):
    """Fernald R = 1 + beta_aer/beta_mol per column with the engine's screening; NaN columns when left out."""
    df = pd.DataFrame({"Range(m)": r})
    for k, t in enumerate(times):
        df[str(t)] = S_cols[:, k]
    res = fe.compute_fernald_from_nrb_df(df, R_ref_m=5000.0, lidar_ratio_aer=SA, method="fernald")
    T, P = fe.us_standard_atmosphere(r)
    bm = fe.molecular_backscatter_532(r, T, P)
    B = res["beta_aer"].iloc[:, 1:].to_numpy(float)
    return 1.0 + B / bm[:, None], res["status"]["status"].to_numpy()


def mpl_R_F(rm, S):
    S = pd.Series(S).rolling(7, center=True, min_periods=1).mean().to_numpy()
    if not S[int(np.searchsorted(rm, 5000.0))] > 0:
        return None
    valid = np.isfinite(S) & (S > 0)
    S, _, gap = fe._fill_short_gaps(rm, np.where(valid, S, np.nan), valid, 150.0, 5000.0, fe.GAP_FILL_MAX_M)
    if gap > 0:
        return None
    bm = fe.molecular_backscatter_532(rm)
    beta = fe.fernald_inversion(rm, np.where(np.isfinite(S) & (S > 0), S, 0.0), 5000.0, bm, lidar_ratio_aer=SA)
    return 1.0 + np.where(np.isfinite(beta), beta, np.nan) / bm


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    Z = np.load(H / "cache_mpl" / "202611.npz")
    tm = pd.DatetimeIndex(Z["t_lt"])
    keep = Z["r_km"] * 1000.0 <= 6000
    rm = Z["r_km"][keep].astype(float) * 1000.0
    co_m, cr_m = Z["copol_nrb"][:, keep].astype(float), Z["crosspol_nrb"][:, keep].astype(float)
    dv_m = np.where((Z["crosspol_snr"][:, keep] >= 3) & (Z["depol"][:, keep] > 1e-6), Z["depol"][:, keep], np.nan)
    base_m = np.where(np.isfinite(Z["clouds"][:, :, 0]), Z["clouds"][:, :, 0], np.inf).min(axis=1)
    Ratt_m = at.r_att(rm, co_m)
    rows = []
    for f in sorted((H / "cache_pol").glob("2026-11-*_pol.npz")):
        day = f.name[:10]
        z = np.load(f, allow_pickle=True)
        tt, rt = pd.to_datetime(z["t"]), z["r"].astype(float)
        night = np.array([(t.hour >= 20 or t.hour < 5) for t in tt])
        if not night.any():
            continue
        nrb = z["NRB_co"].astype(float)
        Ratt_t = at.r_att_tr40(rt, nrb.T)                                 # (nt, nr)
        RF_t, st = fernald_R(rt, nrb, tt)                                 # (nr, nt)
        kz = at.k_of_range(rt, perp_tail_removed=True)
        for j, t0 in enumerate(tt):
            if not night[j] or st[j] != "ok":
                continue
            sel = np.abs((tm - t0).total_seconds()) <= MATCH_MIN * 60
            if sel.sum() < 2 or np.any(base_m[sel] < 4.0):
                continue
            RF_m = mpl_R_F(rm, (co_m[sel] + 2.0 * cr_m[sel]).mean(axis=0))
            if RF_m is None:
                continue
            dmm = np.nanmean(dv_m[sel], axis=0)
            Ram = np.nanmean(Ratt_m[sel], axis=0)
            dvt = np.where(z["SNR_cross"][:, j] >= 3, z["Depol_delta_v"][:, j].astype(float), np.nan) * kz
            for a, b in zip(LAYERS[:-1], LAYERS[1:]):
                mm, mt = (rm >= a) & (rm < b), (rt >= a) & (rt < b)
                if np.isfinite(dmm[mm]).sum() < 3 or np.isfinite(dvt[mt]).sum() < 3:
                    continue
                rows.append(dict(day=day, time=t0, z_m=a + 50,
                                 dv_mpl=np.nanmean(dmm[mm]), dv_tr40=np.nanmean(dvt[mt]),
                                 Ratt_mpl=np.nanmean(Ram[mm]), Ratt_tr40=np.nanmean(Ratt_t[j][mt]),
                                 RF_mpl=np.nanmean(RF_m[mm]), RF_tr40=np.nanmean(RF_t[mt, j])))
    P = pd.DataFrame(rows)
    # TR40 -> MPL scale on (R_F - 1), leave-one-night-out (night = the evening's date)
    P["night"] = (P.time - pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%d")
    ok = (P.RF_tr40 - 1 > 0.3) & (P.RF_mpl - 1 > 0.3)
    P["s_loo"] = np.nan
    for n in P.night.unique():
        o = ok & (P.night != n)
        P.loc[P.night == n, "s_loo"] = np.median((P.RF_mpl[o] - 1) / (P.RF_tr40[o] - 1))
    s_all = float(np.median((P.RF_mpl[ok] - 1) / (P.RF_tr40[ok] - 1)))
    P["RFs_tr40"] = 1 + (P.RF_tr40 - 1) * P.s_loo
    variants = {"A current (R_att, x0.73)": ("Ratt_tr40", "Ratt_mpl"),
                "B Fernald R": ("RF_tr40", "RF_mpl"),
                "C Fernald R + scale (LOO)": ("RFs_tr40", "RF_mpl")}
    for name, (ct, cm) in variants.items():
        P[f"cls_tr40_{name[0]}"] = at.classify(P.dv_tr40, P[ct], DMOL_TR40)
        P[f"cls_mpl_{name[0]}"] = at.classify(P.dv_mpl, P[cm], DMOL_MPL)
    P.to_csv(H / "results" / "typing_fernald_r.csv", index=False, encoding="utf-8-sig")

    print(f"Nov 2026 nights: {len(P)} layer pairs from {P.time.nunique()} profiles / {P.night.nunique()} nights · S_a {SA:g} sr")
    print(f"R - 1 ratios (median): R_att MPL/Fernald MPL {np.nanmedian((P.Ratt_mpl - 1) / (P.RF_mpl - 1)):.2f} · "
          f"Fernald TR40/MPL {np.nanmedian((P.RF_tr40[ok] - 1) / (P.RF_mpl[ok] - 1)):.2f} (scale s = {s_all:.2f})")
    print("\nsame class, TR40 vs MPL:")
    print("| variant | all | 200-500 m | 0.5-1 km | 1-2.5 km |")
    for name in variants:
        k = name[0]
        same = P[f"cls_tr40_{k}"] == P[f"cls_mpl_{k}"]
        cells = [f"{same.mean() * 100:.0f} %"]
        for lo, hi in ((200, 500), (500, 1000), (1000, 2500)):
            q = (P.z_m >= lo) & (P.z_m < hi)
            cells.append(f"{same[q].mean() * 100:.0f} %")
        print(f"| {name} | " + " | ".join(cells) + " |")
    print("\nclass shares (TR40 / MPL) per variant, %:")
    tab = {}
    for name in variants:
        k = name[0]
        for who in ("tr40", "mpl"):
            tab[f"{k} {who}"] = (pd.Series(P[f"cls_{who}_{k}"]).value_counts(normalize=True) * 100).round(0)
    print(pd.DataFrame(tab).fillna(0).rename(index=dict(enumerate(at.CLASS_NAMES))).to_string())


if __name__ == "__main__":
    main()
