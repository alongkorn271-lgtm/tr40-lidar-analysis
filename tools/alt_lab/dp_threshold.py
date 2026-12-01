"""Where to put the spherical / mixed edge of the particle depolarization (aerosol_typing.DP_SPHERICAL = 0.08).

The Nov 2026 haze sits at delta_p ~0.062-0.067 (both lidars, nights), just under 0.08, so classes flip across
the edge. For several edges this reports:
  - TR40 vs MPL same class (nights, 100-m layers; results/typing_fernald_r.csv, R_att variant),
  - the "mixed + dust" share of typed bins (TR40 / MPL),
  - per day (9-17 h, 0.5-2.5 km), the MPL mixed + dust share against AERONET's fine-mode fraction and
    coarse share (results/typing_vs_aeronet.csv days; the TR40 daytime classes are noise-limited).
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

EDGES = (0.06, 0.08, 0.10, 0.12, 0.15)


def classify_edge(dc, R, dm, dp_sph):
    dc, R = np.asarray(dc, float), np.asarray(R, float)
    dp = at.delta_p(dc, R, dm)
    c = np.full(dc.shape, 6, np.int8)
    fin = np.isfinite(R)
    c[fin & (R < at.R_CLEAN)] = 0
    ok = np.isfinite(dp) & fin & (R >= at.R_CLEAN) & (R < at.R_CLOUD)
    c[ok & (dp < dp_sph) & (R >= at.R_DENSE)] = 1
    c[ok & (dp < dp_sph) & (R < at.R_DENSE)] = 2
    c[ok & (dp >= dp_sph) & (dp < at.DP_DUST)] = 3
    c[ok & (dp >= at.DP_DUST)] = 4
    c[fin & (R >= at.R_CLOUD)] = 5
    return c


def mixdust(c):
    typed = c[np.isin(c, (1, 2, 3, 4))]
    return np.mean(np.isin(typed, (3, 4))) * 100 if typed.size else np.nan


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    P = pd.read_csv(H / "results" / "typing_fernald_r.csv")
    A = pd.read_csv(H / "results" / "typing_vs_aeronet.csv")
    Z = np.load(H / "cache_mpl" / "202611.npz")
    tm = pd.DatetimeIndex(Z["t_lt"])
    r = Z["r_km"].astype(float) * 1000.0
    dv = np.where((Z["crosspol_snr"] >= 3) & (Z["depol"] > 1e-6), Z["depol"], np.nan).astype(float)
    Rm = at.r_att(r, Z["copol_nrb"].astype(float))
    band = (r >= 500) & (r <= 2500)
    day_mask = {d: (tm.strftime("%Y-%m-%d") == d) & (tm.hour >= 9) & (tm.hour < 17) for d in A.day}
    print("| δ_p edge | same class (all / 200-500 m / 0.5-1 / 1-2.5 km) | mixed+dust TR40 / MPL (nights) | "
          "MPL daily mixed+dust vs AERONET FMF / coarse (Spearman) |")
    print("|---|---|---|---|")
    for e in EDGES:
        ct = classify_edge(P.dv_tr40, P.Ratt_tr40, 0.0042, e)
        cm = classify_edge(P.dv_mpl, P.Ratt_mpl, 0.0058, e)
        same = ct == cm
        bands = [same[(P.z_m >= lo) & (P.z_m < hi)].mean() * 100 for lo, hi in ((200, 500), (500, 1000), (1000, 2500))]
        daily = []
        for d in A.day:
            m = day_mask[d]
            daily.append(mixdust(classify_edge(dv[m][:, band], Rm[m][:, band], 0.0058, e).ravel()) if m.any() else np.nan)
        A["mpl_md"] = daily
        q1, q2 = A[["mpl_md", "fmf"]].dropna(), A[["mpl_md", "coarse"]].dropna()
        s1 = q1.mpl_md.corr(q1.fmf, method="spearman") if len(q1) >= 5 else np.nan
        s2 = q2.mpl_md.corr(q2.coarse, method="spearman") if len(q2) >= 5 else np.nan
        print(f"| {e:.2f}{' (now)' if abs(e - at.DP_SPHERICAL) < 1e-9 else ''} | {same.mean() * 100:.0f} % / "
              + " / ".join(f"{b:.0f} %" for b in bands)
              + f" | {mixdust(ct):.0f} % / {mixdust(cm):.0f} % | {s1:+.2f} (n {len(q1)}) / {s2:+.2f} (n {len(q2)}) |")
    print(f"\nAERONET Nov: coarse share of AOD(440) median {A.coarse.median() * 100:.0f} % · FMF median {A.fmf.median():.2f}")
    dpt = at.delta_p(P.dv_tr40, P.Ratt_tr40, 0.0042)
    dpm = at.delta_p(P.dv_mpl, P.Ratt_mpl, 0.0058)
    print("layer δ_p percentiles p25 / p50 / p75 / p90: TR40 "
          + " / ".join(f"{np.nanpercentile(dpt, q):.3f}" for q in (25, 50, 75, 90))
          + " · MPL " + " / ".join(f"{np.nanpercentile(dpm, q):.3f}" for q in (25, 50, 75, 90)))


if __name__ == "__main__":
    main()
