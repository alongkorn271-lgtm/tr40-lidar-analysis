"""Near-range anomaly of the TR40 (open since Sep 2026): where does the TR40 differ from the co-located
Mini-MPL below ~500 m, in which channel, and is the difference additive (a fixed extra signal, e.g. the
tail of the huge near-field pulse) or multiplicative (a gain / overlap shape)?

TR40: cache_pol/<day>_pol.npz (NRB_co, NRB_cross, Depol_delta_v, SNR; Nov 2026, 2-PMT).
MPL : <root>/<Month-YYYY>/<day>/mpl/*.nc, read-only. MPL parallel = copol_nrb, MPL perpendicular =
      delta_v x copol_nrb (delta_v = perp/par, linear volume ratio).
Nights 20:00-04:59, MPL files within +/-15 min, no MPL cloud below 4 km. 60-m layers 150-1530 m.
Per profile and layer: r_par = TR40_par / MPL_par and r_perp, each divided by its median over 600-1200 m
(1 = same shape as the MPL there); K(z) = delta_MPL / delta_TR40; and the excess
  e = TR40 - a * MPL   (a = the 600-1200 m ratio)  in TR40 NRB units,  e / R^2 ~ raw-signal units.
Additive test: in each low layer, does r grow when the air is dim (e fixed) or stay put (gain)?
Writes results/nearfield_check.csv and results/nearfield_check.png.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).parent
REPO = H.parents[1]
EDGES = np.arange(150, 1531, 60)          # 60-m layers: two MPL bins (30 m) in each
NORM = (600, 1200)
MATCH_MIN = 15


def mpl_day_full(root: Path, day: str):
    import netCDF4
    d = pd.Timestamp(day)
    rows, r = [], None
    for f in sorted((root / f"{d:%B-%Y}" / day / "mpl").glob("*.nc")):
        m = re.search(r"_(\d{12})\.nc$", f.name)
        if not m:
            continue
        try:
            with netCDF4.Dataset(f) as ds:
                ds.set_auto_mask(False)
                rn = np.asarray(ds["range_nrb"][:], float)
                if r is None:
                    r = rn
                if rn.shape != r.shape:
                    continue
                raw = np.asarray(ds["range_raw"][:], float)
                co = np.asarray(ds["copol_nrb"][0], float)
                dv = np.asarray(ds["depolarization_ratio"][0], float)
                sx = np.interp(rn, raw, np.asarray(ds["crosspol_snr"][0], float), left=np.nan, right=np.nan)
                cl = np.asarray(ds["clouds"][0], float)[:, 0]
        except Exception:
            continue
        dv = np.where((dv > 1e-6) & (sx >= 3), dv, np.nan)
        rows.append((pd.Timestamp(m.group(1)) + pd.Timedelta(hours=7), co, dv,
                     np.nanmin(np.where(np.isfinite(cl), cl, np.inf))))
    if not rows:
        return None
    t = pd.DatetimeIndex([x[0] for x in rows])
    return t, r * 1000.0, np.vstack([x[1] for x in rows]), np.vstack([x[2] for x in rows]), np.array([x[3] for x in rows])


def layers(r, x):
    out = np.full(len(EDGES) - 1, np.nan)
    for k, (a, b) in enumerate(zip(EDGES[:-1], EDGES[1:])):
        m = (r >= a) & (r < b) & np.isfinite(x)
        if m.sum() >= 2:
            out[k] = np.mean(x[m])
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    root = Path(json.load(open(REPO / "auto_config.local.json", encoding="utf-8"))["root"])
    zc = 0.5 * (EDGES[:-1] + EDGES[1:])
    nrm = (zc >= NORM[0]) & (zc <= NORM[1])
    rows = []
    for f in sorted((H / "cache_pol").glob("*_pol.npz")):
        day = f.name[:10]
        z = np.load(f, allow_pickle=True)
        tt, rt = pd.to_datetime(z["t"]), z["r"].astype(float)
        M = mpl_day_full(root, day)
        if M is None:
            continue
        tm, rm, com, dvm, basem = M
        for j, t0 in enumerate(tt):
            if not (t0.hour >= 20 or t0.hour < 5):
                continue
            sel = np.abs((tm - t0).total_seconds()) <= MATCH_MIN * 60
            if sel.sum() < 2 or np.any(basem[sel] < 4.0):
                continue
            mpar = np.nanmean(com[sel], axis=0)
            mdv = np.nanmean(dvm[sel], axis=0)
            Mpar, Mdv = layers(rm, mpar), layers(rm, mdv)
            Mperp = layers(rm, mpar * mdv)
            Tpar = layers(rt, z["NRB_co"][:, j].astype(float))
            Tperp = layers(rt, z["NRB_cross"][:, j].astype(float))
            Tdv = layers(rt, np.where(z["SNR_cross"][:, j] >= 3, z["Depol_delta_v"][:, j].astype(float), np.nan))
            a_par = np.nanmedian((Tpar / Mpar)[nrm])
            a_perp = np.nanmedian((Tperp / Mperp)[nrm])
            if not (np.isfinite(a_par) and np.isfinite(a_perp) and a_par > 0 and a_perp > 0):
                continue
            bright = np.nanmean(Mpar[(zc >= 450) & (zc <= 900)])
            for k in range(len(zc)):
                rows.append(dict(day=day, time=t0, z_m=zc[k], r_par=Tpar[k] / Mpar[k] / a_par,
                                 r_perp=Tperp[k] / Mperp[k] / a_perp, K=Mdv[k] / Tdv[k] if Tdv[k] > 0 else np.nan,
                                 e_par=Tpar[k] - a_par * Mpar[k], e_perp=Tperp[k] - a_perp * Mperp[k],
                                 T_par=Tpar[k], T_perp=Tperp[k], bright=bright))
    P = pd.DataFrame(rows)
    P.to_csv(H / "results" / "nearfield_check.csv", index=False, encoding="utf-8-sig")
    n_prof, n_night = P.time.nunique(), P.day.nunique()
    print(f"profiles {n_prof} · nights {n_night}")
    g = P.groupby("z_m")
    S = pd.DataFrame({"r_par": g.r_par.median(), "r_perp": g.r_perp.median(), "K": g.K.median(),
                      "r_par_p25": g.r_par.quantile(.25), "r_par_p75": g.r_par.quantile(.75),
                      "r_perp_p25": g.r_perp.quantile(.25), "r_perp_p75": g.r_perp.quantile(.75)})
    print("\nshape vs MPL (1 = same as at 600-1200 m) and K(z), medians:")
    print("  z (m)  : " + " ".join(f"{z:5.0f}" for z in S.index[:14]))
    for c in ("r_par", "r_perp", "K"):
        print(f"  {c:7s}: " + " ".join(f"{v:5.2f}" for v in S[c].to_numpy()[:14]))
    # additive or multiplicative? within each low layer: corr of r with brightness (additive -> negative)
    from scipy.stats import spearmanr
    print("\nadditive test (Spearman rho of r vs air brightness at 450-900 m; additive -> clearly negative):")
    for zz in (180, 240, 300, 360, 420, 480):
        q = P[P.z_m == zz]
        for ch in ("par", "perp"):
            ok = q[f"r_{ch}"].notna() & q.bright.notna()
            if ok.sum() > 20:
                rho, p = spearmanr(q.bright[ok], q[f"r_{ch}"][ok])
                print(f"  {zz:4.0f} m {ch:4s}: rho {rho:+.2f} (p {p:.1g}) · excess e/R² median {np.nanmedian(q[f'e_{ch}'] / zz ** 2):.3g} "
                      f"· night-to-night CV of e/R² {q.groupby('day')[f'e_{ch}'].median().div(zz ** 2).std() / abs(q.groupby('day')[f'e_{ch}'].median().div(zz ** 2).mean()) * 100:.0f} %")
    S.to_csv(H / "results" / "nearfield_check_profile.csv", encoding="utf-8-sig")
    plot(P, S)


def plot(P, S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, MUTED, GRID, BLUE, ORANGE = "#0b0b0b", "#52514e", "#898781", "#e4e2dc", "#2a78d6", "#eb6834"
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "axes.labelcolor": INK2,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.2, 1, 1.1]})
    z = S.index.to_numpy() / 1000
    for c, col, lab in (("r_par", BLUE, "TR40 ∥ / MPL ∥"), ("r_perp", ORANGE, "TR40 ⊥ / MPL ⊥")):
        a1.fill_betweenx(z, S[f"{c}_p25"], S[f"{c}_p75"], color=col, alpha=0.18, lw=0)
        a1.plot(S[c], z, color=col, lw=2, label=lab)
    a1.axvline(1, color=INK, lw=1, ls=(0, (4, 2)))
    a1.set_xlim(0.4, 2.6); a1.set_ylim(0.15, 1.5); a1.set_xlabel("shape ratio (1 = same as at 0.6–1.2 km)")
    a1.set_ylabel("height (km)"); a1.legend(frameon=False, loc="upper right")
    a1.set_title("Which channel departs from the MPL near the ground", loc="left", fontsize=10, fontweight="bold")
    a2.plot(S.K, z, color=INK, lw=2)
    a2.axvline(np.nanmedian(S.K[(S.index >= 600) & (S.index <= 1500)]), color=MUTED, lw=1, ls=(0, (4, 2)))
    a2.set_ylim(0.15, 1.5); a2.set_xlabel("K(z) = δ_MPL / δ_TR40"); a2.set_title("δ calibration factor by height",
                                                                                 loc="left", fontsize=10, fontweight="bold")
    q = P[P.z_m == 240]
    a3.scatter(q.bright, q.r_perp, s=10, color=ORANGE, alpha=0.6, label="⊥ at 210–270 m")
    a3.scatter(q.bright, q.r_par, s=10, color=BLUE, alpha=0.6, label="∥ at 210–270 m")
    a3.set_xscale("log"); a3.set_xlabel("air brightness: MPL ∥ NRB at 450–900 m"); a3.set_ylabel("shape ratio")
    a3.legend(frameon=False); a3.set_title("Additive extra signal → bigger ratio in dim air", loc="left",
                                           fontsize=10, fontweight="bold")
    for a in (a1, a2, a3):
        a.grid(color=GRID, lw=0.8)
        for sp in a.spines.values():
            sp.set_visible(False)
    fig.suptitle(f"TR40 near range vs co-located Mini-MPL · Nov 2026 nights ({P.time.nunique()} profiles, {P.day.nunique()} nights)",
                 x=0.01, y=1.02, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(H / "results" / "nearfield_check.png", dpi=140, bbox_inches="tight")
    print("figure:", H / "results" / "nearfield_check.png")


if __name__ == "__main__":
    main()
