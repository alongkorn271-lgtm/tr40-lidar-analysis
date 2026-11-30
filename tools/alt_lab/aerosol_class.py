"""Two-axis aerosol typing: particle depolarization delta_p (type) x attenuated scattering ratio R_att
(amount). Meant for the TR40 once its delta is calibrated (K = delta_MPL / delta_TR40, delta_cal.py),
tested here on the Mini-MPL year and on TR40 vs MPL for the same air.

  R_att = NRB / beta_mol, normalised to 1 at 4.5-5.5 km (no extinction correction: reads ~1.2-1.3x R)
  delta_p = [(1+dm) dv R - dm (1+dv)] / [(1+dm) R - (1+dv)]      (R = R_att, dm = delta_mol)

Classes (thresholds from typical 532 nm values: smoke / urban delta_p 0.02-0.08, polluted dust
0.1-0.25, dust ~0.3; Burton et al. 2012, Groß et al. 2013):
  0 clean air            R_att < 1.3 (too little aerosol to type)
  1 dense spherical      delta_p < 0.08 and R_att >= 5     (biomass smoke, heavy haze)
  2 light spherical      delta_p < 0.08 and 1.3 <= R_att < 5 (background / urban haze)
  3 mixed                0.08 <= delta_p < 0.20            (smoke or haze + dust, aged)
  4 dust                 delta_p >= 0.20 and R_att < 100
  5 cloud                R_att >= 100
  6 no type              delta missing (below noise, MPL fill)

  python tools/alt_lab/aerosol_class.py    MPL year (nights) + TR40-vs-MPL agreement (Nov 2026)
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
sys.path.insert(0, str(REPO))

CLASSES = ["clean air", "dense spherical (smoke / heavy haze)", "light spherical (haze)", "mixed (smoke/haze + dust)",
           "dust", "cloud", "no type"]
COLORS = ["#e9e7e1", "#eb6834", "#2a78d6", "#e87ba4", "#eda100", "#1baf7a", "#6f6e69"]
R_CLEAN, R_DENSE, R_CLOUD = 1.3, 5.0, 100.0
DP_SPH, DP_DUST = 0.08, 0.20
K_TR40, DMOL_TR40, DMOL_MPL = 3.22, 0.0042, 0.0058


def r_att(r_m, nrb):
    from fernald_engine import molecular_backscatter_532
    att = np.asarray(nrb, float) / molecular_backscatter_532(np.asarray(r_m, float))
    ref = (r_m >= 4500) & (r_m <= 5500)
    norm = np.nanmedian(att[..., ref], axis=-1, keepdims=True)
    return att / np.where(norm > 0, norm, np.nan)


def delta_p(dv, R, dm):
    dv, R = np.asarray(dv, float), np.asarray(R, float)
    den = (1 + dm) * R - (1 + dv)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = ((1 + dm) * dv * R - dm * (1 + dv)) / den
    return np.where((den > 0) & (R >= R_CLEAN), out, np.nan)


def classify(dv, R, dm) -> np.ndarray:
    dv, R = np.asarray(dv, float), np.asarray(R, float)
    dp = delta_p(dv, R, dm)
    c = np.full(dv.shape, 6, np.int8)
    c[np.isfinite(R) & (R < R_CLEAN)] = 0
    ok = np.isfinite(dp) & np.isfinite(R) & (R >= R_CLEAN) & (R < R_CLOUD)
    c[ok & (dp < DP_SPH) & (R >= R_DENSE)] = 1
    c[ok & (dp < DP_SPH) & (R < R_DENSE)] = 2
    c[ok & (dp >= DP_SPH) & (dp < DP_DUST)] = 3
    c[ok & (dp >= DP_DUST)] = 4
    c[np.isfinite(R) & (R >= R_CLOUD)] = 5
    return c


def mpl_year():
    import mpl_layers as ML
    Z = ML.load()
    t = pd.DatetimeIndex(Z["t_lt"])
    r = Z["r_km"].astype(float) * 1000.0
    night = (t.hour >= 20) | (t.hour < 5)
    idx = np.where(night)[0]
    R = r_att(r, Z["copol_nrb"][idx])
    band = (r >= 300) & (r <= 4000)
    dv = np.where(Z["crosspol_snr"][idx] >= 3, Z["depol"][idx], np.nan)
    C = classify(dv[:, band], R[:, band], DMOL_MPL)
    S = pd.read_csv(H / "results" / "mpl_layers_night.csv")          # per night profile: i, tops, two_layer_kept
    pos = {i: k for k, i in enumerate(idx)}
    rb = r[band]
    comp = []
    seas = t[idx].month.map(ML.SEASON).to_numpy()
    for row in S.itertuples():
        k = pos.get(row.i)
        if k is None:
            continue
        two = bool(row.two_layer_kept)
        top1 = row.ALT_lower_m if two else row.ALT_upper_m
        spans = {"layer 1": (450, top1 - 100), "layer 2": (row.ALT_lower_m + 100, row.ALT_upper_m - 100) if two else (np.nan, np.nan),
                 "above": (row.ALT_upper_m + 200, row.ALT_upper_m + 700)}
        for name, (a, b) in spans.items():
            if not (np.isfinite(a) and np.isfinite(b) and b - a >= 60):
                continue
            m = (rb >= a) & (rb <= b)
            cc = np.bincount(C[k, m], minlength=7)
            comp.append({"season": seas[k], "layer": name, **{CLASSES[j]: cc[j] for j in range(7)}})
    D = pd.DataFrame(comp).groupby(["season", "layer"]).sum()
    D = D.div(D.sum(axis=1), axis=0) * 100
    D.to_csv(H / "results" / "aerosol_class_mpl_layers.csv", encoding="utf-8-sig")
    print("MPL nights, two-axis classes, % of the layer's bins:")
    print(D.round(1).to_string())
    # what the MPL's own class becomes in the two-axis scheme
    pt = Z["particle_type"][idx][:, band]
    names = ["WaterCloud", "MixedCloud", "Ice/dust/ash", "Rain/Dust", "Molecular", "CleanAerosol", "PollutedAerosol", "Undetected"]
    X = pd.crosstab(pd.Series(np.array(names)[np.clip(pt.ravel(), 0, 7)], name="MPL class"),
                    pd.Series(np.array(CLASSES)[C.ravel()], name="two-axis class"), normalize="index") * 100
    print("\nMPL class -> two-axis class (% of the MPL class's bins):")
    print(X.round(0).to_string())
    np.savez_compressed(H / "results" / "aerosol_class_sample.npz", dp=delta_p(dv[:, band], R[:, band], DMOL_MPL).ravel()[::25],
                        R=R[:, band].ravel()[::25], seas=np.repeat(seas, band.sum())[::25])
    return D


def tr40_vs_mpl():
    """Same 100-m layers as delta_cal.py; R_att and delta per instrument -> class -> agreement."""
    from delta_cal import mpl_day, LAYERS, MATCH_MIN
    import netCDF4
    import re
    root = Path(json.load(open(REPO / "auto_config.local.json", encoding="utf-8"))["root"])
    rows = []
    for f in sorted((H / "cache_pol").glob("*_pol.npz")):
        day = f.name[:10]
        z = np.load(f, allow_pickle=True)
        tt, rt = pd.to_datetime(z["t"]), z["r"].astype(float)
        M = mpl_day(root, day)
        if M is None:
            continue
        tm, rm, dvm, sxm, basem = M
        # MPL co-pol NRB for R_att (mpl_day keeps only delta): read once per day
        d = pd.Timestamp(day)
        files = sorted((root / f"{d:%B-%Y}" / day / "mpl").glob("*.nc"))
        nrb_m = []
        for ff in files:
            if not re.search(r"_(\d{12})\.nc$", ff.name):
                continue
            try:
                with netCDF4.Dataset(ff) as ds:
                    ds.set_auto_mask(False)
                    nrb_m.append(np.asarray(ds["copol_nrb"][0], float))
            except Exception:
                continue
        if len(nrb_m) != len(tm):
            continue
        Rm_all = r_att(rm, np.vstack(nrb_m))
        Rt_all = r_att(rt, z["NRB_co"].T.astype(float))
        for j, t0 in enumerate(tt):
            if not (t0.hour >= 20 or t0.hour < 5):
                continue
            sel = np.abs((tm - t0).total_seconds()) <= MATCH_MIN * 60
            if sel.sum() < 2 or np.any(basem[sel] < 4.0):
                continue
            dmm = np.nanmean(np.where(sxm[sel] >= 3, dvm[sel], np.nan), axis=0)
            Rmm = np.nanmean(Rm_all[sel], axis=0)
            dvt = np.where(z["SNR_cross"][:, j] >= 3, z["Depol_delta_v"][:, j].astype(float), np.nan) * K_TR40
            for a, b in zip(LAYERS[:-1], LAYERS[1:]):
                mm, mt = (rm >= a) & (rm < b), (rt >= a) & (rt < b)
                if np.isfinite(dmm[mm]).sum() < 3 or np.isfinite(dvt[mt]).sum() < 3:
                    continue
                rows.append(dict(day=day, time=t0, z_m=a + 50, dv_mpl=np.nanmean(dmm[mm]), R_mpl=np.nanmean(Rmm[mm]),
                                 dv_tr40=np.nanmean(dvt[mt]), R_tr40=np.nanmean(Rt_all[j][mt])))
    P = pd.DataFrame(rows)
    P["class_mpl"] = classify(P.dv_mpl, P.R_mpl, DMOL_MPL)
    P["class_tr40"] = classify(P.dv_tr40, P.R_tr40, DMOL_TR40)
    P.to_csv(H / "results" / "aerosol_class_tr40_vs_mpl.csv", index=False, encoding="utf-8-sig")
    agree = (P.class_mpl == P.class_tr40).mean() * 100
    print(f"\nTR40 (δ × K {K_TR40}) vs MPL, same 100-m layers, Nov 2026 nights: {len(P)} pairs · same class {agree:.0f} %")
    print(f"R_att TR40 / MPL median {np.nanmedian(P.R_tr40 / P.R_mpl):.2f}")
    print(pd.crosstab(pd.Series(np.array(CLASSES)[P.class_mpl], name="MPL"),
                      pd.Series(np.array(CLASSES)[P.class_tr40], name="TR40")).to_string())
    return P


def plot(D, P):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle
    INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e4e2dc"
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "axes.labelcolor": INK2,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    z = np.load(H / "results" / "aerosol_class_sample.npz")
    fig = plt.figure(figsize=(13, 8.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1], hspace=0.45, wspace=0.08)
    ax = fig.add_subplot(gs[0, :2])
    for (x0, x1, y0, y1, k) in ((R_CLEAN, R_DENSE, -0.05, DP_SPH, 2), (R_DENSE, R_CLOUD, -0.05, DP_SPH, 1),
                                (R_CLEAN, R_CLOUD, DP_SPH, DP_DUST, 3), (R_CLEAN, R_CLOUD, DP_DUST, 0.6, 4),
                                (0.5, R_CLEAN, -0.05, 0.6, 0), (R_CLOUD, 400, -0.05, 0.6, 5)):
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color=COLORS[k], alpha=0.55, lw=0))
    ok = np.isfinite(z["dp"]) & np.isfinite(z["R"]) & (z["R"] > 0)
    xe, ye = np.linspace(np.log10(0.8), np.log10(400), 80), np.linspace(-0.02, 0.4, 85)
    Hh = np.histogram2d(np.log10(np.clip(z["R"][ok], 0.8, 399)), np.clip(z["dp"][ok], -0.02, 0.399), bins=[xe, ye])[0]
    from scipy.ndimage import gaussian_filter
    Lg = np.log10(gaussian_filter(Hh, 1.0) + 1e-3)
    lv = np.linspace(np.log10(5), Lg.max(), 6)
    ax.contour(10 ** (0.5 * (xe[1:] + xe[:-1])), 0.5 * (ye[1:] + ye[:-1]), Lg.T, levels=lv, colors=INK, linewidths=0.8)
    ax.set_xscale("log"); ax.set_xlim(0.8, 400); ax.set_ylim(-0.02, 0.4)
    ax.set_xlabel("R_att (amount of aerosol; = 1 in clean air at 4.5–5.5 km)"); ax.set_ylabel("particle depolarization δp (shape)")
    ax.set_title("Two-axis typing on the Mini-MPL year (night bins 0.3–4 km; black contours = where the data are)", loc="left",
                 fontsize=10.5, fontweight="bold")
    ax.legend(handles=[Patch(color=c, alpha=0.8, label=n) for n, c in zip(CLASSES[:6], COLORS[:6])], loc="upper left",
              bbox_to_anchor=(1.01, 1.0), fontsize=9, frameon=False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    # composition per season and layer
    for col, s_ in enumerate(("cool-dry", "hot-burning", "wet")):
        a2 = fig.add_subplot(gs[1, col])
        g = D.loc[s_].reindex(["layer 1", "layer 2", "above"])
        left = np.zeros(len(g))
        for j, name in enumerate(CLASSES):
            v = g[name].fillna(0).to_numpy()
            a2.barh(g.index, v, left=left, color=COLORS[j], height=0.62, edgecolor="white", linewidth=1.2)
            for k, (x0, w) in enumerate(zip(left, v)):
                if w >= 10:
                    a2.text(x0 + w / 2, k, f"{w:.0f}", ha="center", va="center", fontsize=8,
                            color=INK if j in (0, 2, 4) else "white")
            left += v
        a2.invert_yaxis(); a2.set_xlim(0, 100); a2.set_title(s_, loc="left", fontsize=10, fontweight="bold")
        a2.set_xlabel("% of the layer's bins")
        if col:
            a2.set_yticklabels([])
        for sp in a2.spines.values():
            sp.set_visible(False)
    agree = (P.class_mpl == P.class_tr40).mean() * 100 if len(P) else np.nan
    fig.suptitle(f"Two-axis aerosol typing (δp × R_att) · TR40 (δ × {K_TR40}) and MPL give the same class in {agree:.0f} % of shared layers",
                 x=0.01, y=0.995, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.savefig(H / "results" / "aerosol_class.png", dpi=140, bbox_inches="tight")
    print("figure:", H / "results" / "aerosol_class.png")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:] == ["plot"]:          # redraw from the saved results
        D = pd.read_csv(H / "results" / "aerosol_class_mpl_layers.csv").set_index(["season", "layer"])
        plot(D, pd.read_csv(H / "results" / "aerosol_class_tr40_vs_mpl.csv"))
    else:
        D = mpl_year()
        P = tr40_vs_mpl()
        plot(D, P)
