"""S3: particle depolarization delta_p of each layer (two_top.py tops), to separate aerosol TYPE
from aerosol AMOUNT (delta_v rises with the backscatter ratio even for one particle type).

  delta_p = [(1+dm)*dv*R - dm*(1+dv)] / [(1+dm)*R - (1+dv)]      (Biele et al. / Freudenthaler)
  R       = 1 + beta_aer / beta_mol    (Fernald beta_aer, the same beta_mol the Fernald step uses)

Also R_att: the attenuated scattering ratio straight from the NRB (normalised to 1 at 4.5-5.5 km),
to see whether pbl_engine (which runs before Fernald) can use it instead.
Two calibration scenarios, because the absolute delta is ~3.3x below the MPL's:
  A  as calibrated: dm = 0.0042 (1 nm filter Cabannes), delta_v as stored
  B  "broad-band" : dm = 0.0144 and delta_v x 0.0144/0.0042 (what the MPL gap would imply)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).parent
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import fernald_engine as fe  # noqa: E402

T = pd.read_csv(H / "results" / "two_top.csv", parse_dates=["time"])
SC = {"A": (0.0042, 1.0), "B": (0.0144, 0.0144 / 0.0042)}
R_MIN, D_MIN = 1.3, 450.0
cache = {}


def day_data(day):
    if day not in cache:
        z = np.load(H / "cache_pol" / f"{day}_pol.npz")
        f = np.load(H / "cache_pol" / f"{day}_fern.npz")
        cache[day] = dict(t=pd.to_datetime(z["t"]), r=z["r"], dv=z["Depol_delta_v"], sx=z["SNR_cross"], co=z["NRB_co"],
                          tf=pd.to_datetime(f["t"]), ba=f["beta_aer"], bm=fe.molecular_backscatter_532(z["r"]))
    return cache[day]


def dp(dv, R, dm):
    return ((1 + dm) * dv * R - dm * (1 + dv)) / ((1 + dm) * R - (1 + dv))


rows = []
for _, s in T.iterrows():
    D = day_data(s.day)
    k = int(np.argmin(np.abs(D["t"] - s.time)))
    kf = int(np.argmin(np.abs(D["tf"] - s.time)))
    if abs(D["t"][k] - s.time) > pd.Timedelta("2min") or abs(D["tf"][kf] - s.time) > pd.Timedelta("2min"):
        continue
    r, dv, sx = D["r"], D["dv"][:, k], D["sx"][:, k]
    Rf = 1 + D["ba"][:, kf] / D["bm"]
    att = D["co"][:, k] / D["bm"]
    ref = (r >= 4500) & (r <= 5500) & np.isfinite(att)
    Ra = att / np.nanmedian(att[ref]) if ref.sum() > 20 else np.full_like(r, np.nan)
    two = bool(s.two_layer)
    bounds = {"L1": (D_MIN, (s.lower if two else s.upper) - 100), "L2": (s.lower + 100, s.upper - 100) if two else (np.nan, np.nan)}
    out = dict(day=s.day, time=s.time, part=s.part, two_layer=two)
    for name, (a, b) in bounds.items():
        m = (r >= a) & (r <= b) & np.isfinite(dv) & (sx >= 3) & np.isfinite(Rf) & (Rf >= R_MIN)
        out[f"{name}_n"] = int(m.sum())
        if m.sum() < 10:
            continue
        out[f"{name}_R"] = float(np.median(Rf[m]))
        out[f"{name}_Ratt"] = float(np.nanmedian(Ra[m]))
        out[f"{name}_dv"] = float(np.median(dv[m]))
        for sc, (dm, g) in SC.items():
            out[f"{name}_dp{sc}"] = float(np.median(dp(dv[m] * g, Rf[m], dm)))
            out[f"{name}_dp{sc}_att"] = float(np.median(dp(dv[m] * g, Ra[m], dm))) if np.isfinite(Ra[m]).all() else np.nan
    rows.append(out)
P = pd.DataFrame(rows)
P.to_csv(H / "results" / "delta_p.csv", index=False, encoding="utf-8-sig")

order = ["morning 07-11", "midday 11-16", "evening 16-20", "night 20-07"]
print(f"profiles with Fernald + depol: {len(P)} · bins kept: SNR_perp >= 3, R >= {R_MIN}, above {D_MIN:.0f} m\n")
print("== two-layer profiles: amount (R) and type (delta_p) of each layer")
for part in order:
    g = P[(P.part == part) & P.two_layer & P.L1_dpA.notna() & P.L2_dpA.notna()]
    if not len(g):
        print(f"  {part:14s} none"); continue
    print(f"  {part:14s} n {len(g):3d} | R L1 {g.L1_R.median():.2f} L2 {g.L2_R.median():.2f} | dv L1/L2 {np.median(g.L1_dv / g.L2_dv):.2f} | "
          f"dp(A) L1 {g.L1_dpA.median():+.4f} L2 {g.L2_dpA.median():+.4f} | dp(B) L1 {g.L1_dpB.median():+.4f} L2 {g.L2_dpB.median():+.4f}")
g = P[P.two_layer & P.L1_dpA.notna() & P.L2_dpA.notna()]
for sc in ("A", "B"):
    d = g[f"L1_dp{sc}"] - g[f"L2_dp{sc}"]
    print(f"  scenario {sc}: dp L1 - L2 median {d.median():+.4f} (IQR {d.quantile(.25):+.4f} … {d.quantile(.75):+.4f}); "
          f"dv L1 - L2 median {(g.L1_dv - g.L2_dv).median() * SC[sc][1]:+.4f}")
print("\n== can pbl_engine use the NRB-only ratio R_att instead of Fernald R?")
for lay in ("L1", "L2"):
    q = P[P[f"{lay}_R"].notna() & P[f"{lay}_Ratt"].notna()]
    print(f"  {lay}: R_att / R_fernald median {np.median(q[f'{lay}_Ratt'] / q[f'{lay}_R']):.2f} (IQR "
          f"{(q[f'{lay}_Ratt'] / q[f'{lay}_R']).quantile(.25):.2f}-{(q[f'{lay}_Ratt'] / q[f'{lay}_R']).quantile(.75):.2f}) · "
          f"dp(A) with R_att - with R: median {np.median(q[f'{lay}_dpA_att'] - q[f'{lay}_dpA']):+.4f}")
