"""Empirical A(R) for the TR40 perpendicular channel: the additive tail of the near-field pulse.

nearfield_check.py showed the perpendicular NRB has an additive excess near the ground (1.6x the MPL
shape at 150-300 m, gone by ~800 m; brighter air -> smaller ratio). The pipeline subtracts an A(R) in
MHz right after the background (nrb_engine: NRB = (glued - bg - A)/O * R^2 / E), so the tail can be
removed there, in every sheet, like an afterpulse.

Per Nov 2026 night profile matched to the Mini-MPL (+/-15 min, no MPL cloud below 4 km):
  at each MPL bin (30 m, 150-1500 m): T = TR40 NRB_cross (mean within +/-15 m), M = MPL perpendicular
  = delta_v x copol_nrb, a = median(T/M) over 600-1200 m, excess e = T - a*M,
  A = e / (f * R^2) with f = NRB_cross / ((Glued_perp - bg_perp) * R^2) of that day's workbook (= 1/E).
A(R) = median over profiles, then a smooth decay fitted on 165-1000 m (sum of two exponentials, least
squares in log space), zero beyond where it falls below 0.5 % of A(200 m).
Leave-one-night-out check: the held-out night's perpendicular shape vs the MPL after subtracting the
A(R) of the other nights, and the new K(z) = delta_MPL / delta_TR40 for the tail-free delta.
Writes the CSV + README into 'file excel and pdf/afterpulse/NearFieldTail-perp-2026-11/' and
results/perp_tail_AR.png. Read-only on the team folder.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).parent
REPO = H.parents[1]
sys.path.insert(0, str(H))
from nearfield_check import mpl_day_full, MATCH_MIN  # noqa: E402

OUT_DIR = REPO / "file excel and pdf" / "afterpulse" / "NearFieldTail-perp-2026-11"
NORM = (600.0, 1200.0)
FIT = (165.0, 1000.0)


def day_factor(root: Path, day: str) -> float:
    d = pd.Timestamp(day)
    wb = root / f"{d:%B-%Y}" / day / "out" / f"NRB-{day}.xlsx"
    xl = pd.ExcelFile(wb)
    nc, gp, qc = pd.read_excel(xl, "NRB_cross"), pd.read_excel(xl, "Glued_perp"), pd.read_excel(xl, "QC_calibration")
    r = nc.iloc[:, 0].to_numpy(float)
    fs = []
    for k, col in enumerate(nc.columns[1:]):
        if col not in gp or k >= len(qc):
            continue
        bg = float(qc["bg_perp_mhz"].iloc[k])
        m = (r >= 300) & (r <= 3000)
        f = nc[col].to_numpy(float)[m] / ((gp[col].to_numpy(float)[m] - bg) * r[m] ** 2)
        if np.isfinite(f).any():
            fs.append(np.nanmedian(f))
    return float(np.nanmedian(fs)) if fs else np.nan


def collect():
    root = Path(json.load(open(REPO / "auto_config.local.json", encoding="utf-8"))["root"])
    rows = []
    for fpath in sorted((H / "cache_pol").glob("*_pol.npz")):
        day = fpath.name[:10]
        z = np.load(fpath, allow_pickle=True)
        tt, rt = pd.to_datetime(z["t"]), z["r"].astype(float)
        M = mpl_day_full(root, day)
        if M is None:
            continue
        f_day = day_factor(root, day)
        tm, rm, com, dvm, basem = M
        bins = rm[(rm >= 150) & (rm <= 1500)]
        nrm = (bins >= NORM[0]) & (bins <= NORM[1])
        for j, t0 in enumerate(tt):
            if not (t0.hour >= 20 or t0.hour < 5):
                continue
            sel = np.abs((tm - t0).total_seconds()) <= MATCH_MIN * 60
            if sel.sum() < 2 or np.any(basem[sel] < 4.0):
                continue
            mpar = np.nanmean(com[sel], axis=0)
            mperp = mpar * np.nanmean(dvm[sel], axis=0)
            Mp = np.interp(bins, rm, mperp)
            tc = z["NRB_cross"][:, j].astype(float)
            tco = z["NRB_co"][:, j].astype(float)
            tdv = np.where(z["SNR_cross"][:, j] >= 3, z["Depol_delta_v"][:, j].astype(float), np.nan)
            T = np.array([np.nanmean(tc[(rt >= b - 15) & (rt < b + 15)]) for b in bins])
            Tco = np.array([np.nanmean(tco[(rt >= b - 15) & (rt < b + 15)]) for b in bins])
            Tdv = np.array([np.nanmean(tdv[(rt >= b - 15) & (rt < b + 15)]) for b in bins])
            Mdv = np.interp(bins, rm, np.nanmean(dvm[sel], axis=0))
            a = np.nanmedian((T / Mp)[nrm])
            if not (np.isfinite(a) and a > 0):
                continue
            e = T - a * Mp
            for k, b in enumerate(bins):
                rows.append(dict(day=day, time=t0, z_m=b, T=T[k], M=Mp[k], a=a, e=e[k], f=f_day,
                                 A_mhz=e[k] / (f_day * b ** 2), T_co=Tco[k], dv_tr40=Tdv[k], dv_mpl=Mdv[k]))
        print(f"{day}: f {f_day:.4g}", flush=True)
    return pd.DataFrame(rows)


def fit_decay(z, A):
    """Smooth A(R) without a model: 3-bin running median of the per-bin medians, interpolated in log
    space over 180-720 m; below 180 m the 180-270 m log slope continues (constant under 150 m), above
    720 m the 480-720 m log slope continues. Returns (function, description)."""
    z = np.asarray(z, float)
    A = pd.Series(np.asarray(A, float)).rolling(3, center=True, min_periods=1).median().to_numpy()
    ok = np.isfinite(A) & (A > 0) & (z >= 180) & (z <= 720)
    zk, lk = z[ok], np.log(A[ok])
    s_lo = np.polyfit(zk[zk <= 270], lk[zk <= 270], 1)[0]
    s_hi = np.polyfit(zk[zk >= 480], lk[zk >= 480], 1)[0]

    def f(x):
        x = np.atleast_1d(np.asarray(x, float))
        y = np.interp(x, zk, lk)
        lo, hi = x < zk[0], x > zk[-1]
        y[lo] = lk[0] + s_lo * (np.maximum(x[lo], 150.0) - zk[0])
        y[hi] = lk[-1] + s_hi * (x[hi] - zk[-1])
        return np.exp(y)
    desc = (f"3-bin running median, log-interpolated over {zk[0]:.0f}-{zk[-1]:.0f} m; below that the measured "
            f"e-folding {-1 / s_lo:.0f} m continues (constant under 150 m); above, e-folding {-1 / s_hi:.0f} m")
    return f, desc


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    P = collect()
    P.to_csv(H / "results" / "perp_tail_pairs.csv", index=False, encoding="utf-8-sig")
    days = sorted(P.day.unique())
    print(f"\nprofiles {P.time.nunique()} · nights {len(days)}")
    med = P.groupby("z_m").A_mhz.median()
    z = med.index.to_numpy()
    A_fun, par = fit_decay(z, med.to_numpy())
    print("A(R) median (MHz): " + " ".join(f"{zz:.0f}:{v:.0f}" for zz, v in med.items() if zz <= 900))
    print("smoothed:", par, "· A at 150/180/240/300/390/480/600 m:", np.round(A_fun([150, 180, 240, 300, 390, 480, 600]), 0))
    # leave-one-night-out
    rows = []
    for d in days:
        tr, te = P[P.day != d], P[P.day == d].copy()
        m2 = tr.groupby("z_m").A_mhz.median()
        f2, _ = fit_decay(m2.index.to_numpy(), m2.to_numpy())
        te["T_corr"] = te["T"] - te["f"] * f2(te.z_m) * te.z_m ** 2
        te["r_before"] = te["T"] / (te["a"] * te["M"])
        te["r_after"] = te["T_corr"] / (te["a"] * te["M"])
        te["dv_corr"] = te.dv_tr40 * te.T_corr / te["T"]
        rows.append(te)
    L = pd.concat(rows)
    L["K_before"] = L.dv_mpl / L.dv_tr40
    L["K_after"] = L.dv_mpl / L.dv_corr
    g = L.groupby(pd.cut(L.z_m, [150, 210, 270, 330, 390, 450, 540, 660, 780, 900, 1200, 1500]), observed=True)
    S = pd.DataFrame({"perp shape before": g.r_before.median(), "after (LONO)": g.r_after.median(),
                      "K before": g.K_before.median(), "K after (LONO)": g.K_after.median()})
    print("\nleave-one-night-out (perp shape vs MPL: 1 = same; K = delta_MPL / delta_TR40):")
    print(S.round(2).to_string())
    # tail-free K(z) table on the 60-m grid of aerosol_typing (all nights)
    zt = np.arange(180, 901, 60)
    Kt = [np.nanmedian(L.K_after[(L.z_m >= zz - 30) & (L.z_m < zz + 30)]) for zz in zt]
    print("\nK(z) for the tail-free delta (60-m layers): " + " ".join(f"{zz}:{k:.2f}" for zz, k in zip(zt, Kt)))
    write(A_fun, med, par, P, S, zt, Kt)


def write(A_fun, med, par, P, S, zt, Kt):
    r = np.arange(1, 8001) * 3.75
    A = np.where(r >= 150, A_fun(r), float(A_fun(150.0)[0]))
    cut = A < 0.005 * float(A_fun(200.0)[0])
    first = np.argmax(cut & (r > 200)) if (cut & (r > 200)).any() else len(r)
    A[first:] = 0.0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv = OUT_DIR / "AfterpulseA_R-perp-nearfieldtail-2026-11.csv"
    pd.DataFrame({"range_m": r, "afterpulse_MHz": np.round(A, 6)}).to_csv(csv, index=False)
    zero = r[first] if first < len(r) else np.nan
    (OUT_DIR / "README.md").write_text(
        "# Near-field tail A(R), TR40 perpendicular channel (Nov 2026)\n\n"
        "`AfterpulseA_R-perp-nearfieldtail-2026-11.csv`: columns `range_m`, `afterpulse_MHz`, on the 3.75 m TR40 grid. "
        "Load it as the perpendicular afterpulse file: GUI Depolarization page → Afterpulse ⊥, or Auto run config "
        "`afterpulse.perp`.\n\n"
        "**What it is.** The near-field pulse (the parallel analog at the 500 mV rail up to ~116 m) leaves an additive "
        "tail in the perpendicular signal. Against the co-located Mini-MPL the perpendicular NRB reads 1.6× its shape at "
        "150–300 m, fading by ~800 m. The raw δ read up to 2.3× high near the ground because of this tail together with "
        "the parallel undershoot. See `tools/alt_lab/nearfield_check.py`.\n\n"
        f"**How it was made** (`tools/alt_lab/perp_tail_AR.py`): {P.time.nunique()} night profiles over {P.day.nunique()} "
        "nights (1–23 Nov 2026), each matched to the MPL within ±15 min, with no MPL cloud below 4 km. At each MPL bin "
        "the perpendicular excess is excess = TR40 − a·MPL⊥, where MPL⊥ = δ_v·copol and a is the 600–1200 m ratio. It "
        "is converted to MHz with f = NRB/((glued − bg)·R²) = 1/E, and the median is taken over profiles. Smoothing: "
        f"{par}. Above {zero:.0f} m it is zero.\n\n"
        f"Values: A(200 m) ≈ {float(A_fun(200.0)[0]):.0f} MHz, A(300 m) ≈ {float(A_fun(300.0)[0]):.0f} MHz, A(500 m) ≈ {float(A_fun(500.0)[0]):.0f} MHz "
        "(glued, photon-equivalent).\n\n"
        "**Check (leave-one-night-out)**: each night is corrected with the A(R) of the other nights.\n\n"
        + "| height (m) | ⊥ shape before | after (LONO) | K before | K after (LONO) |\n|---|---|---|---|---|\n"
        + "".join(f"| {iv.left:.0f}–{iv.right:.0f} | {v[0]:.2f} | {v[1]:.2f} | {v[2]:.2f} | {v[3]:.2f} |\n"
                  for iv, v in zip(S.index, S.to_numpy())) + "\n"
        "**Limits.**\n"
        "- The tail scales with the near-field pulse. Night to night it varies about 25–55 %, so single nights keep a residual.\n"
        "- It is valid for the current receiver and HV only. Re-derive it after any change, e.g. the 0.2 nm filter.\n"
        "- The parallel undershoot is not additive, so the parallel channel gets no A(R).\n"
        "- When this file is used, aerosol_typing switches to the tail-free K(z) table.\n",
        encoding="utf-8")
    print("written:", csv, "| zero above", zero, "m")
    plot(med, A_fun, S)


def plot(med, A_fun, S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, MUTED, GRID, ORANGE, BLUE = "#0b0b0b", "#52514e", "#898781", "#e4e2dc", "#eb6834", "#2a78d6"
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "axes.labelcolor": INK2, "xtick.color": MUTED,
                         "ytick.color": MUTED})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    z = med.index.to_numpy()
    a1.semilogy(z, np.clip(med.to_numpy(), 1e-2, None), "o", ms=3, color=ORANGE, label="median excess, MHz")
    zz = np.linspace(150, 1500, 300)
    az = A_fun(zz)
    az = np.where(az >= 0.005 * float(A_fun(200.0)[0]), az, np.nan)       # the file is 0 beyond this
    a1.semilogy(zz, az, color=INK, lw=1.8, label="smoothed A(R) (the file; 0 beyond)")
    a1.set_xlabel("range (m)"); a1.set_ylabel("A(R), glued MHz"); a1.legend(frameon=False)
    a1.set_title("Perpendicular near-field tail, Nov 2026 nights", loc="left", fontsize=10, fontweight="bold")
    mid = [iv.mid / 1000 for iv in S.index]
    a2.plot(S["perp shape before"], mid, color=ORANGE, lw=2, label="perpendicular shape vs MPL, before")
    a2.plot(S["after (LONO)"], mid, color=BLUE, lw=2, label="after A(R) (leave-one-night-out)")
    a2.axvline(1, color=INK, lw=1, ls=(0, (4, 2)))
    a2.set_xlabel("TR40 perp / MPL perp (1 = same shape)"); a2.set_ylabel("height (km)"); a2.legend(frameon=False)
    a2.set_title("Does subtracting it fix the shape?", loc="left", fontsize=10, fontweight="bold")
    for a in (a1, a2):
        a.grid(color=GRID, lw=0.8)
        for sp in a.spines.values():
            sp.set_visible(False)
    fig.tight_layout()
    fig.savefig(H / "results" / "perp_tail_AR.png", dpi=140, bbox_inches="tight")
    print("figure:", H / "results" / "perp_tail_AR.png")


if __name__ == "__main__":
    main()
