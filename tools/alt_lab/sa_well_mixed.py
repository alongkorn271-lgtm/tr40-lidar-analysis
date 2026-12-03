"""Column lidar ratio from well-mixed cases only.

The MPL + AERONET solve (mpl_lidar_ratio.py) holds the extinction below the first MPL bin (120 m) at the
first-bin value. When dense haze sits near the ground (mornings, shallow boundary layer) the lidar misses
part of the column that AERONET sees, and the solved S_a comes out too high (Nov 2026: 87 sr in the morning,
61 sr in the afternoon at a constant Angstrom exponent; afternoon_aod.py). This keeps the cases where the
near-ground signal is not building up toward the ground and reports S_a per month for several definitions.

  near_ratio = mean(co + 2 cross, 120-250 m) / mean(co + 2 cross, 250-500 m), +/-30 min, as in the solve
  pbl_km     = median MPL pbls (first layer) in +/-30 min

Reads results/mpl_lidar_ratio.csv (Jan-May 2026) and every results/mpl_lidar_ratio_<YYYYMM>.csv, and cache_mpl/.
Writes results/sa_well_mixed.csv and prints the tables.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).parent
MATCH_S = 1800


def attach(D: pd.DataFrame, month: str) -> pd.DataFrame:
    Z = np.load(H / "cache_mpl" / f"{month}.npz")
    t = pd.DatetimeIndex(Z["t_lt"])
    r = Z["r_km"].astype(float)
    tot = Z["copol_nrb"].astype(float) + 2.0 * Z["crosspol_nrb"].astype(float)
    p = Z["pbls"][:, 0].astype(float)
    p[(p <= 0) | (p > 10)] = np.nan
    a, b = (r >= 0.12) & (r <= 0.25), (r > 0.25) & (r <= 0.5)
    sel = D.t_lt.dt.strftime("%Y%m") == month
    near, pbl = [], []
    for x in D.loc[sel, "t_lt"]:
        m = np.abs((t - x).total_seconds()) <= MATCH_S
        prof = np.nanmean(tot[m], axis=0)
        near.append(np.nanmean(prof[a]) / np.nanmean(prof[b]))
        pbl.append(np.nanmedian(p[m]))
    D.loc[sel, "near_ratio"] = near
    D.loc[sel, "pbl_km"] = pbl
    return D


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    files = [H / "results" / "mpl_lidar_ratio.csv"] + sorted((H / "results").glob("mpl_lidar_ratio_2[0-9][0-9][0-9][0-9][0-9].csv"))
    parts = [pd.read_csv(f, parse_dates=["t_lt"]) for f in files if f.exists()]
    D = pd.concat(parts, ignore_index=True)
    D = D[D.S_a.notna()].reset_index(drop=True)
    D["near_ratio"], D["pbl_km"] = np.nan, np.nan
    for month in sorted(D.t_lt.dt.strftime("%Y%m").unique()):
        if (H / "cache_mpl" / f"{month}.npz").exists():
            D = attach(D, month)
    D["month"] = D.t_lt.dt.strftime("%Y-%m")
    D["hour"] = D.t_lt.dt.hour
    D.to_csv(H / "results" / "sa_well_mixed.csv", index=False, encoding="utf-8-sig")

    print("Spearman with S_a: near_ratio", round(D.S_a.corr(D.near_ratio, method="spearman"), 2),
          "· PBL", round(D.S_a.corr(D.pbl_km, method="spearman"), 2),
          "· AOD", round(D.S_a.corr(D.aod532, method="spearman"), 2),
          "· Angstrom", round(D.S_a.corr(D.angstrom, method="spearman"), 2))
    print("\nS_a by near_ratio band (all months):")
    for lo, hi in ((0, 0.9), (0.9, 1.0), (1.0, 1.1), (1.1, 1.3), (1.3, 9)):
        s = D[(D.near_ratio >= lo) & (D.near_ratio < hi)]
        if len(s):
            print(f"  {lo}-{hi}: n {len(s):4d} · S_a {s.S_a.median():5.1f} sr · AOD {s.aod532.median():.2f} · "
                  f"Angstrom {s.angstrom.median():.2f} · morning share {np.mean(s.hour < 11) * 100:.0f} %")

    subsets = {
        "all": np.ones(len(D), bool),
        "near_ratio <= 1.0": D.near_ratio <= 1.0,
        "near_ratio <= 0.95": D.near_ratio <= 0.95,
        "13-17 h": (D.hour >= 13) & (D.hour < 17),
        "PBL >= 1.2 km": D.pbl_km >= 1.2,
        "near <= 1.0 & PBL >= 1.2": (D.near_ratio <= 1.0) & (D.pbl_km >= 1.2),
    }
    rows = []
    for name, m in subsets.items():
        g = D[m].groupby("month")
        row = {"subset": name, "n": int(m.sum())}
        for mo, s in g:
            row[mo] = f"{s.S_a.median():.0f} ({len(s)})"
        row["all months"] = f"{D[m].S_a.median():.0f}"
        rows.append(row)
    print("\nS_a median (n) per month and subset:")
    print(pd.DataFrame(rows).set_index("subset").to_string())


if __name__ == "__main__":
    main()
