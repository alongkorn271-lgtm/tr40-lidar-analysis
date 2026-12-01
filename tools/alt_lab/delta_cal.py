"""TR40 depolarization against the co-located Mini-MPL: calibration factor K = delta_MPL / delta_TR40.

Both are the volume linear depolarization ratio (MPL: cross/(cross+co) from its linear/circular scheme =
our cross/co; memory mpl_depol_definition). Nights only (20:00-04:59): the MPL writes a 1e-7 fill by
day and our perpendicular channel is noisy by day.
TR40: cache_pol/<day>_pol.npz (Depol_delta_v, SNR_cross; built from the team's NRB workbooks).
MPL: <root>/<Month-YYYY>/<day>/mpl/*.nc read read-only (netCDF4), file name UTC -> local +7 h.
Per TR40 profile: the MPL files within +/-15 min (none with an MPL cloud base below 4 km) are averaged;
both are averaged in 100-m layers from 0.5 to 2.5 km using bins with cross SNR >= 3 (TR40) and the MPL
fill removed; each layer gives one pair. K per pair, per profile (median), per night; and a straight
line delta_MPL = a * delta_TR40 + b over all pairs (b soaks up the molecular / offset difference).
Writes results/delta_cal_pairs.csv and results/delta_cal.png.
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
LAYERS = np.arange(500, 2501, 100)          # layer edges (m)
MATCH_MIN = 15


def mpl_day(root: Path, day: str):
    import netCDF4
    d = pd.Timestamp(day)
    folder = root / f"{d:%B-%Y}" / day / "mpl"
    files = sorted(folder.glob("*.nc"))
    t, dv, sx, base, r = [], [], [], [], None
    for f in files:
        m = re.search(r"_(\d{12})\.nc$", f.name)
        if not m:
            continue
        try:
            with netCDF4.Dataset(f) as ds:
                ds.set_auto_mask(False)
                rn = np.asarray(ds["range_nrb"][:], float)
                rr = np.asarray(ds["range_raw"][:], float)
                if r is None:
                    r = rn
                if rn.shape != r.shape:
                    continue
                d_ = np.asarray(ds["depolarization_ratio"][0], float)
                s_ = np.interp(rn, rr, np.asarray(ds["crosspol_snr"][0], float), left=np.nan, right=np.nan)
                cl = np.asarray(ds["clouds"][0], float)[:, 0]
        except Exception:
            continue
        t.append(pd.Timestamp(m.group(1)) + pd.Timedelta(hours=7))
        dv.append(np.where(d_ > 1e-6, d_, np.nan))
        sx.append(s_)
        base.append(np.nanmin(np.where(np.isfinite(cl), cl, np.inf)))
    if not t:
        return None
    return pd.DatetimeIndex(t), r * 1000.0, np.vstack(dv), np.vstack(sx), np.array(base)


def layer_means(r_m, x, ok):
    out = np.full(len(LAYERS) - 1, np.nan)
    for k, (a, b) in enumerate(zip(LAYERS[:-1], LAYERS[1:])):
        m = (r_m >= a) & (r_m < b) & ok & np.isfinite(x)
        if m.sum() >= 3:
            out[k] = np.mean(x[m])
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    root = Path(json.load(open(REPO / "auto_config.local.json", encoding="utf-8"))["root"])
    rows = []
    for f in sorted((H / "cache_pol").glob("*_pol.npz")):
        day = f.name[:10]
        z = np.load(f, allow_pickle=True)
        tt, rt = pd.to_datetime(z["t"]), z["r"].astype(float)
        M = mpl_day(root, day)
        if M is None:
            print(day, "no MPL files"); continue
        tm, rm, dvm, sxm, basem = M
        n_pairs = 0
        for j, t0 in enumerate(tt):
            if not (t0.hour >= 20 or t0.hour < 5):
                continue
            sel = np.abs((tm - t0).total_seconds()) <= MATCH_MIN * 60
            if sel.sum() < 2 or np.any(basem[sel] < 4.0):
                continue
            mm = np.nanmean(np.where(sxm[sel] >= 3, dvm[sel], np.nan), axis=0)
            lm = layer_means(rm, mm, np.isfinite(mm))
            lt = layer_means(rt, z["Depol_delta_v"][:, j].astype(float), z["SNR_cross"][:, j] >= 3)
            for k in range(len(lm)):
                if np.isfinite(lm[k]) and np.isfinite(lt[k]) and lt[k] > 0:
                    rows.append(dict(day=day, time=t0, z_m=LAYERS[k] + 50, d_mpl=lm[k], d_tr40=lt[k]))
                    n_pairs += 1
        print(f"{day}: {n_pairs} layer pairs", flush=True)
    P = pd.DataFrame(rows)
    P["K"] = P.d_mpl / P.d_tr40
    P.to_csv(H / "results" / "delta_cal_pairs.csv", index=False, encoding="utf-8-sig")
    prof = P.groupby("time").K.median()
    night = P.groupby("day").K.median()
    a, b = np.polyfit(P.d_tr40, P.d_mpl, 1)
    rr = np.corrcoef(P.d_tr40, P.d_mpl)[0, 1]
    print(f"\npairs {len(P)} · profiles {prof.size} · nights {night.size}")
    print(f"K = δ_MPL / δ_TR40: all pairs median {P.K.median():.2f} (IQR {P.K.quantile(.25):.2f}–{P.K.quantile(.75):.2f}) · "
          f"per-profile median {prof.median():.2f} · per-night median {night.median():.2f} "
          f"(night-to-night spread: IQR {night.quantile(.25):.2f}–{night.quantile(.75):.2f}, CV {night.std() / night.mean() * 100:.0f} %)")
    print(f"line: δ_MPL = {a:.2f} · δ_TR40 + {b:+.4f}   (r = {rr:.2f})")
    print("K by height (km):", " ".join(f"{z / 1000:.2f}:{v:.2f}" for z, v in P.groupby("z_m").K.median().items()))
    print("K by night:", " ".join(f"{d[5:]}:{v:.2f}" for d, v in night.items()))
    plot(P, a, b, rr, night)


def plot(P, a, b, rr, night):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, MUTED, GRID, BLUE, ORANGE = "#0b0b0b", "#52514e", "#898781", "#e4e2dc", "#2a78d6", "#eb6834"
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "axes.labelcolor": INK2,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.1, 1]})
    ax.hexbin(P.d_tr40, P.d_mpl, gridsize=45, bins="log", cmap="Blues", mincnt=1)
    x = np.linspace(0, P.d_tr40.quantile(0.99), 50)
    ax.plot(x, a * x + b, color=ORANGE, lw=2, label=f"fit: δ_MPL = {a:.2f}·δ_TR40 {b:+.3f} (r {rr:.2f})")
    ax.plot(x, np.median(P.K) * x, color=INK, lw=1.2, ls=(0, (4, 2)), label=f"median K = {np.median(P.K):.2f}")
    ax.set_xlim(0, P.d_tr40.quantile(0.99)); ax.set_ylim(0, P.d_mpl.quantile(0.99))
    ax.set_xlabel("TR40 δv (100-m layer, night)"); ax.set_ylabel("Mini-MPL δv (same layer, ±15 min)")
    ax.legend(frameon=False, loc="upper left"); ax.grid(color=GRID, lw=0.8)
    ax.set_title("Same air, both lidars (0.5–2.5 km, cross SNR ≥ 3, no MPL cloud < 4 km)", loc="left", fontsize=10, fontweight="bold")
    ax2.bar(range(len(night)), night.to_numpy(), color=BLUE, width=0.7)
    ax2.axhline(np.median(P.K), color=INK, lw=1.2, ls=(0, (4, 2)))
    ax2.set_xticks(range(len(night))); ax2.set_xticklabels([d[5:] for d in night.index], rotation=90, fontsize=8)
    ax2.set_ylabel("K per night (median)"); ax2.grid(axis="y", color=GRID, lw=0.8); ax2.set_axisbelow(True)
    ax2.set_title("Is K stable from night to night?", loc="left", fontsize=10, fontweight="bold")
    for a_ in (ax, ax2):
        for sp in a_.spines.values():
            sp.set_visible(False)
    fig.tight_layout()
    fig.savefig(H / "results" / "delta_cal.png", dpi=140, bbox_inches="tight")
    print("figure:", H / "results" / "delta_cal.png")


if __name__ == "__main__":
    main()
