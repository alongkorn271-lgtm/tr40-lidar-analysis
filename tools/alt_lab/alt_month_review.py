"""November review of our own (MPL-free) upper aerosol top, ALT_upper_m.

The matched particle-type picture of 24 Nov showed the upper top at ~0.9 km from 05:00 to 13:00 while the
haze reached ~1.7 km: a weak upper edge below the "highest edge >= 70 % of the strongest" limit. This counts
how often that happens and tests rule variants, all on the same height-adaptive Haar (continuous window,
k 0.5, a_min 100 m, cap 750 m, fc 0.005) as pbl_engine:

  z_typ    top of the ground-attached aerosol layer from the typing amount axis: R_att (TR40 scale) smoothed
           over 105 m, first height >= 300 m where it stays below 1.3 for 200 m
  missed   ALT_upper_m < z_typ - 500 m (the layer reaches well above our top)

Rules scored against the usable Mini-MPL PBL like the rest of the bench (tune 1-14 / check 16-23 Nov):
  ml 0.7 (engine), ml 0.5, ml 0.3, and "typing-guided": among the edges >= 30 % of the strongest, the one
  nearest z_typ (else the ml 0.7 answer).
Reads the bench cache (build_cache.py, rebuilt after the Dec 2026 re-run). Writes results/alt_month_review.csv.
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
import alt_lab as L  # noqa: E402
import aerosol_typing as at  # noqa: E402

pe = L.pe
FC, K, AMIN, AMAX = 0.005, 0.5, 100.0, 750.0


def edges(p, lo, hi):
    pr = pe.prepare_profile_for_fft(p["r"], p["y"])
    if pr["status"] != "ok" or int(pr["analysis_bins_used"]) < 8 or not hi > lo:
        return np.empty(0), np.empty(0)
    ru, yu = np.asarray(pr["r_use"], float), np.asarray(pr["y_use"], float)
    dr = float(np.nanmedian(np.diff(ru)))
    yd = pe.fft_lowpass_fixed_fc(yu, dr=dr, fc=FC, order=pe.FFT_ORDER, pad_frac=pe.FFT_PAD_FRAC)
    W = pe.hwct_haar_step_adaptive(yd, ru, K, AMIN, AMAX)
    m = np.isfinite(W) & (ru >= lo) & (ru <= hi)
    if m.sum() < 3:
        return np.empty(0), np.empty(0)
    Wm, rm = W[m], ru[m]
    c = (Wm[1:-1] <= Wm[:-2]) & (Wm[1:-1] <= Wm[2:]) & (Wm[1:-1] < 0)
    return rm[1:-1][c], Wm[1:-1][c]


def z_typing(r, y):
    R = at.r_att_tr40(r, y[None, :])[0]
    Rs = pd.Series(R).rolling(int(round(105 / np.nanmedian(np.diff(r)))), center=True, min_periods=5).median().to_numpy()
    nb = int(round(200 / np.nanmedian(np.diff(r))))
    idx = np.where(r >= 300)[0]
    if idx.size == 0 or not np.isfinite(Rs[idx[0]]) or Rs[idx[0]] < 1.3:
        return np.nan
    below = ~(np.nan_to_num(Rs, nan=-1) >= 1.3)
    run = 0
    for i in idx:
        run = run + 1 if below[i] else 0
        if run >= nb:
            return float(r[i - nb + 1])
    return np.nan


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    profs = L.load()
    ref = np.array([np.isfinite(p["mpl"]) and not p["lowcloud"] and 300 <= p["mpl"] <= 3700
                    and not (np.isfinite(p["mpl_spread"]) and p["mpl_spread"] > 500) for p in profs])
    train = ref & np.array([p["day"] <= "2026-11-14" for p in profs])
    test = ref & np.array([p["day"] >= "2026-11-16" for p in profs])
    alt_up = {}
    for day in {p["day"] for p in profs}:
        a = pd.read_csv(L.C / f"{day}_alt.csv", parse_dates=["Time"])
        alt_up[day] = a[["Time", "ALT_upper_m"]] if "ALT_upper_m" in a.columns else None
    N = len(profs)
    rules = {k: np.full(N, np.nan) for k in ("ml 0.7 (engine)", "ml 0.5", "ml 0.3", "typing-guided")}
    rows = []
    for i, p in enumerate(profs):
        lo, hi = L.search_window(p, 300)
        h, w = edges(p, lo, hi)
        zt = z_typing(p["r"], p["y"])
        a = alt_up.get(p["day"])
        up_wb = np.nan
        if a is not None and len(a):
            j = int(np.argmin(np.abs(a.Time - p["t"])))
            up_wb = float(a.ALT_upper_m.iloc[j]) if abs(a.Time.iloc[j] - p["t"]) <= pd.Timedelta("2min") else np.nan
        ratio_top = np.nan
        if h.size:
            for ml, key in ((0.7, "ml 0.7 (engine)"), (0.5, "ml 0.5"), (0.3, "ml 0.3")):
                keep = w <= ml * w.min()
                rules[key][i] = h[keep].max()
            weak = w <= 0.3 * w.min()
            if np.isfinite(zt) and weak.any():
                hh = h[weak]
                rules["typing-guided"][i] = hh[np.argmin(np.abs(hh - zt))]
            else:
                rules["typing-guided"][i] = rules["ml 0.7 (engine)"][i]
            if np.isfinite(zt):
                near = np.abs(h - zt) <= 300
                ratio_top = float(w[near].min() / w.min()) if near.any() else 0.0
        rows.append(dict(day=p["day"], t=p["t"], hour=p["t"].hour, alt_up_wb=up_wb, alt_up_bench=rules["ml 0.7 (engine)"][i],
                         z_typ=zt, mpl=p["mpl"], ref=bool(ref[i]), edge_ratio_at_top=ratio_top))
    D = pd.DataFrame(rows)
    D["missed"] = D.alt_up_wb < D.z_typ - 500
    D.to_csv(H / "results" / "alt_month_review.csv", index=False, encoding="utf-8-sig")

    ok = D.alt_up_wb.notna() & D.z_typ.notna()
    print(f"profiles {len(D)} · with our upper top and a typing top {int(ok.sum())} · bench = workbook upper top in "
          f"{np.mean(np.abs(D.alt_up_bench - D.alt_up_wb)[ok] < 1) * 100:.0f} %")
    print(f"missed upper layer (ALT_upper < typing top - 500 m): {int(D.missed[ok].sum())} of {int(ok.sum())} "
          f"({D.missed[ok].mean() * 100:.0f} %)")
    band = pd.cut(D.hour, [0, 7, 10, 14, 18, 24], right=False, labels=["0-7", "7-10", "10-14", "14-18", "18-24"])
    print("  by local time:", D[ok].groupby(band[ok], observed=True).missed.mean().mul(100).round(0).to_dict())
    print("  by day:", D[ok].groupby("day").missed.mean().mul(100).round(0).to_dict())
    m = ok & D.missed
    print(f"  in the missed cases: typing top median {D.z_typ[m].median():.0f} m, our top {D.alt_up_wb[m].median():.0f} m; "
          f"edge strength near the typing top / strongest edge: median {D.edge_ratio_at_top[m].median():.2f} "
          f"(share 0.3-0.7: {np.mean((D.edge_ratio_at_top[m] >= 0.3) & (D.edge_ratio_at_top[m] < 0.7)) * 100:.0f} %, "
          f"no edge there: {np.mean(D.edge_ratio_at_top[m] == 0) * 100:.0f} %)")
    q = m & D.ref
    if q.any():
        print(f"  where the MPL reference is usable ({int(q.sum())}): MPL PBL median {D.mpl[q].median():.0f} m · "
              f"our top − MPL {np.median(D.alt_up_wb[q] - D.mpl[q]):+.0f} m · typing top − MPL {np.median(D.z_typ[q] - D.mpl[q]):+.0f} m")
    print("\nrules against the usable MPL PBL (median |Δ|, m):")
    print("| rule | tune 1-14 | check 16-23 | bias (check) | missed (all profiles) |")
    for k, alt in rules.items():
        cells = []
        for msk in (train, test):
            d = (alt - D.mpl.to_numpy())[msk]
            d = d[np.isfinite(d)]
            cells.append(f"{np.median(np.abs(d)):.0f}" if d.size else "-")
        d = (alt - D.mpl.to_numpy())[test]
        d = d[np.isfinite(d)]
        miss = np.mean((alt < D.z_typ.to_numpy() - 500)[ok.to_numpy()]) * 100
        print(f"| {k} | {cells[0]} | {cells[1]} | {np.median(d):+.0f} | {miss:.0f} % |")


if __name__ == "__main__":
    main()
