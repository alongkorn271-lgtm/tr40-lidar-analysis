"""Aerosol typing against AERONET (independent of the lidars), Nov 2026.

AERONET almucantar inversions (L1.5) give a column lidar ratio, a particle linear depolarization ratio
(spheroid model), the sphericity fraction and the fine/coarse split; SDA gives the fine-mode fraction at
500 nm. 532 nm values are log-interpolated between 440 and 675 nm.

  1. column S_a(532) and delta_p(532) from AERONET vs our S_a table and our layer delta_p
     (typing_fernald_r.csv: variant A = R_att x0.73, B = Fernald R);
  2. per day: AERONET fine-mode fraction / sphericity / coarse share vs the share of "mixed" + "dust" in the
     TR40 Aerosol_class sheet (pipeline output, 0.5-2.5 km, 9-17 h) and in the Mini-MPL two-axis classes.

Reads the AERONET files in "MPL data/aeronet_download_2026-11/" (downloaded 2026-12-01), the team folder's
NRB workbooks (read-only), cache_mpl/202611.npz and results/typing_fernald_r.csv.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).parent
REPO = H.parents[1]
sys.path.insert(0, str(REPO))
import aerosol_typing as at  # noqa: E402

AER = REPO / "MPL data" / "aeronet_download_2026-11"
ROOT = Path(json.load(open(REPO / "auto_config.local.json", encoding="utf-8"))["root"]) / "November-2026"
DAYS = ["2026-11-%02d" % d for d in (1, 2, 3, 4, 5, 6, 9, 10, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 24, 30)]


def read_aeronet(path: Path) -> pd.DataFrame:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    h = next(i for i, l in enumerate(lines) if l.startswith("AERONET_Site,"))
    df = pd.read_csv(io.StringIO("\n".join(lines[h:])), na_values=[-999, -999.0])
    dcol = [c for c in df.columns if c.startswith("Date")][0]
    tcol = [c for c in df.columns if c.startswith("Time")][0]
    df["t_lt"] = pd.to_datetime(df[dcol] + " " + df[tcol], format="%d:%m:%Y %H:%M:%S") + pd.Timedelta(hours=7)
    df["day"] = df.t_lt.dt.strftime("%Y-%m-%d")
    return df


def at532(a440, a675):
    w = np.log(532 / 440) / np.log(675 / 440)
    return np.exp(np.log(a440) + w * (np.log(a675) - np.log(a440)))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    inv = read_aeronet(AER / "AERONET_Chiang_Mai_Met_Sta_2026-Nov_INV_ALM_L1.5_ALL.txt")
    sda = read_aeronet(AER / "AERONET_Chiang_Mai_Met_Sta_2026-Nov_SDA_L1.5.ONEILL_lev15")
    inv["S532"] = at532(inv["Lidar_Ratio[440nm]"], inv["Lidar_Ratio[675nm]"])
    inv["dp532"] = at532(inv["Depolarization_Ratio[440nm]"].clip(lower=1e-4), inv["Depolarization_Ratio[675nm]"].clip(lower=1e-4))
    inv["coarse_share"] = inv["AOD_Extinction-Coarse[440nm]"] / inv["AOD_Extinction-Total[440nm]"]
    fmf = [c for c in sda.columns if c.startswith("FineModeFraction_500nm")][0]

    print(f"AERONET inversions: {len(inv)} on {inv.day.nunique()} days · SDA: {len(sda)} on {sda.day.nunique()} days")
    print(f"  column S_a(532) median {inv.S532.median():.0f} sr (IQR {inv.S532.quantile(.25):.0f}-{inv.S532.quantile(.75):.0f})"
          f"   [ours: Nov {at.__name__ and 62} sr from MPL+AERONET 13-17 h]")
    print(f"  delta_p(532) median {inv.dp532.median():.3f} (p90 {inv.dp532.quantile(.9):.3f}) · sphericity "
          f"{inv['Sphericity_Factor(%)'].median():.0f} % · coarse share of AOD(440) {inv.coarse_share.median() * 100:.0f} % · "
          f"SSA(440) {inv['Single_Scattering_Albedo[440nm]'].median():.2f} · fine-mode fraction (SDA) {sda[fmf].median():.2f}")

    P = pd.read_csv(H / "results" / "typing_fernald_r.csv")
    for name, (ct, cm) in {"A R_att x0.73": ("Ratt_tr40", "Ratt_mpl"), "B Fernald R": ("RF_tr40", "RF_mpl")}.items():
        dpt = at.delta_p(P.dv_tr40 , P[ct], 0.0042)
        dpm = at.delta_p(P.dv_mpl, P[cm], 0.0058)
        print(f"  our layer delta_p ({name}, nights, 0.2-2.5 km): TR40 median {np.nanmedian(dpt):.3f} · MPL {np.nanmedian(dpm):.3f}"
              f" · share >= 0.08 (mixed/dust): TR40 {np.mean(dpt[np.isfinite(dpt)] >= 0.08) * 100:.0f} %, "
              f"MPL {np.mean(dpm[np.isfinite(dpm)] >= 0.08) * 100:.0f} %")

    # per day: TR40 pipeline classes (variant A as written), 0.5-2.5 km, 9-17 h
    rows = []
    for day in DAYS:
        f = ROOT / day / "out" / f"NRB-{day}.xlsx"
        try:
            C = pd.read_excel(f, sheet_name="Aerosol_class")
        except Exception:
            continue
        z = C.iloc[:, 0].to_numpy(float)
        cols = [c for c in C.columns[1:] if 9 <= pd.Timestamp(c).hour < 17]
        if not cols:
            continue
        v = C.loc[(z >= 500) & (z <= 2500), cols].to_numpy(float).ravel()
        typed = v[np.isin(v, (1, 2, 3, 4))]
        rows.append(dict(day=day, tr40_mixdust=np.mean(np.isin(typed, (3, 4))) * 100 if typed.size else np.nan,
                         tr40_n=typed.size))
    T = pd.DataFrame(rows)
    # Mini-MPL two-axis classes, same hours and heights
    Z = np.load(H / "cache_mpl" / "202611.npz")
    tm = pd.DatetimeIndex(Z["t_lt"])
    r = Z["r_km"].astype(float) * 1000.0
    dv = np.where((Z["crosspol_snr"] >= 3) & (Z["depol"] > 1e-6), Z["depol"], np.nan).astype(float)
    R = at.r_att(r, Z["copol_nrb"].astype(float))
    cl = at.classify(dv, R, 0.0058)
    band = (r >= 500) & (r <= 2500)
    mrows = []
    for day in T.day:
        m = (tm.strftime("%Y-%m-%d") == day) & (tm.hour >= 9) & (tm.hour < 17)
        v = cl[m][:, band].ravel()
        typed = v[np.isin(v, (1, 2, 3, 4))]
        mrows.append(np.mean(np.isin(typed, (3, 4))) * 100 if typed.size else np.nan)
    T["mpl_mixdust"] = mrows
    g_inv = inv.groupby("day").agg(sph=("Sphericity_Factor(%)", "median"), coarse=("coarse_share", "median"),
                                   dp532=("dp532", "median"), S532=("S532", "median"), n_inv=("S532", "size"))
    g_sda = sda.groupby("day").agg(fmf=(fmf, "median"), n_sda=(fmf, "size"))
    T = T.merge(g_sda, on="day", how="left").merge(g_inv, on="day", how="left")
    T.to_csv(H / "results" / "typing_vs_aeronet.csv", index=False, encoding="utf-8-sig")
    print("\nper day (9-17 h, 0.5-2.5 km): mixed + dust share of typed bins vs AERONET")
    print(T.round(3).to_string(index=False))
    for who in ("tr40_mixdust", "mpl_mixdust"):
        for ref in ("fmf", "sph", "coarse"):
            q = T[[who, ref]].dropna()
            if len(q) >= 5:
                print(f"  Spearman {who} vs {ref}: {q[who].corr(q[ref], method='spearman'):+.2f} (n {len(q)} days)")


if __name__ == "__main__":
    main()
