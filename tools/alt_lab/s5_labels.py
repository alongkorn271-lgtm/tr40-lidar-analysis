"""Roadmap S5: name the layers by time of day, keep the two-layer state steady, pick the PBL.

Uses the rules in pbl_engine (day_period, two_layer_continuity, layer_gap_rise, label_layers,
apply_layer_rules) on the bench tops in results/two_top.csv (run two_top.py first), so the
bench and the engine run the same code. Prints:
  1. how much the continuity rule steadies the two-layer state
  2. how often each label shows up, by period
  3. PBL_m / RL_top_m / the upper top against the usable Mini-MPL PBL, by period
  4. whether detached ('elevated') layers also differ more in delta_p (delta_p.csv)
and draws results/s5_labels_rti.png.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.patheffects as pe_  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

H = Path(__file__).parent
sys.path.insert(0, str(H))
import alt_lab as L  # noqa: E402
pe = L.pe
R = H / "results"
DAYS = sys.argv[1:] or ["2026-11-02", "2026-11-18", "2026-11-22"]

P = L.load()
T = pd.read_csv(R / "two_top.csv", parse_dates=["time"])
assert len(T) == len(P) and all(abs(T.time[i] - P[i]["t"]) < pd.Timedelta("1s") for i in range(len(P)))
T["layer_gap_rise"] = [pe.layer_gap_rise(p["r"], p["y"], lo, up) for p, lo, up in zip(P, T.lower, T.upper)]
parts = []
for day, g in T.groupby("day"):
    d = g.rename(columns={"time": "Time", "lower": "ALT_lower_m", "upper": "ALT_upper_m"})
    parts.append(pe.apply_layer_rules(d))
S = pd.concat(parts, ignore_index=True)
S.to_csv(R / "s5_labels.csv", index=False, encoding="utf-8-sig")
ORDER = ["night", "morning", "afternoon"]


def flips(state, t):
    s, t = np.asarray(state), pd.to_datetime(t).to_numpy()
    ok = (np.diff(t) <= np.timedelta64(40, "m"))
    return float(np.mean(s[1:][ok] != s[:-1][ok])) if ok.any() else np.nan


found = S.ALT_upper_m.notna() | S.ALT_lower_m.notna()
fl_raw = np.nanmean([flips(g.two_layer, g.Time) for _, g in S[found].groupby("day")])
fl_new = np.nanmean([flips(g.two_layer_kept, g.Time) for _, g in S[found].groupby("day")])
print("== 1. continuity")
print(f"  two layers: per profile {S.two_layer[found].mean() * 100:.0f} % → with continuity "
      f"{S.two_layer_kept[found].mean() * 100:.0f} % · state flips between neighbouring profiles "
      f"{fl_raw * 100:.0f} % → {fl_new * 100:.0f} %")

print("\n== 2. labels by period (share of the period's profiles with a top)")
for per in ORDER:
    g = S[found & (S.day_period == per)]
    print(f"  {per:9s} n {len(g):3d} · rules: " +
          " · ".join(f"{k} {v * 100:.0f} %" for k, v in g.PBL_rule.value_counts(normalize=True).items()))

print("\n== 3. against the usable Mini-MPL PBL (median |Δ| m, n) — MPL is a reference, not the truth")
S["ref"] = S.ref.astype(bool)
for per in ORDER + ["all"]:
    g = S[S.ref] if per == "all" else S[S.ref & (S.day_period == per)]
    out = []
    for name, col in (("upper top (S1)", "ALT_upper_m"), ("PBL_m (S5)", "PBL_m"), ("RL_top_m", "RL_top_m")):
        m = g[col].notna()
        if m.sum():
            out.append(f"{name} {np.median(np.abs(g[col][m] - g.mpl[m])):4.0f} ({m.sum()})")
    print(f"  {per:9s} " + " · ".join(out))
for split, sel in (("tuning 1-14 Nov", S.day <= "2026-11-14"), ("check 16-23 Nov", S.day >= "2026-11-16")):
    g = S[S.ref & sel & S.PBL_m.notna()]
    u = S[S.ref & sel & S.ALT_upper_m.notna()]
    print(f"  {split}: PBL_m {np.median(np.abs(g.PBL_m - g.mpl)):.0f} m ({len(g)}) · "
          f"upper {np.median(np.abs(u.ALT_upper_m - u.mpl)):.0f} m ({len(u)})")
c = S[(S.day == "2026-11-02") & S.Time.dt.hour.between(10, 11)]
print("  2 Nov 10-11 h (growing layer under a residual layer): " +
      " · ".join(f"{r.Time:%H:%M} PBL {r.PBL_m:.0f} / upper {r.ALT_upper_m:.0f} / MPL {r.mpl:.0f}"
                 for r in c.itertuples()))


def jump(col):
    v = []
    for _, g in S.groupby("day"):
        x, t = g[col].to_numpy(float), g.Time.to_numpy()
        ok = (np.diff(t) <= np.timedelta64(40, "m")) & np.isfinite(x[1:]) & np.isfinite(x[:-1])
        v += list(np.abs(np.diff(x))[ok])
    return np.median(v)


g = S[S.ref & S.PBL_m.notna()]
print("  by rule: " + " · ".join(f"{k} {np.median(np.abs(x.PBL_m - x.mpl)):.0f} m / upper {np.median(np.abs(x.ALT_upper_m - x.mpl)):.0f} m ({len(x)})"
                                 for k, x in g.groupby("PBL_rule") if len(x) >= 5))
print(f"  jump between neighbouring profiles: PBL_m {jump('PBL_m'):.0f} m · upper {jump('ALT_upper_m'):.0f} m")

print("\n== 4. delta_p of detached ('elevated') vs attached upper layers (layer 1 − layer 2, NRB-only R)")
D = pd.read_csv(R / "delta_p.csv", parse_dates=["time"])[["time", "L1_dpA_att", "L2_dpA_att"]]
M = S.merge(D, left_on="Time", right_on="time", how="left")
M["dd"] = M.L1_dpA_att - M.L2_dpA_att
for name, sel in (("elevated", M.layer2_label == "elevated"), ("residual", M.layer2_label == "residual"),
                  ("mixed (afternoon)", M.layer2_label == "mixed")):
    g = M[sel & M.dd.notna()]
    if len(g):
        print(f"  {name:17s} n {len(g):3d} · median {g.dd.median():+.4f} · |Δ| median {g.dd.abs().median():.4f}")
from scipy.stats import mannwhitneyu  # noqa: E402
a, b = M[(M.layer2_label == "residual") & M.dd.notna()].dd, M[(M.layer2_label == "mixed") & M.dd.notna()].dd
print(f"  residual vs afternoon-mixed: Mann-Whitney p = {mannwhitneyu(a, b).pvalue:.2g}")

# ---------------------------------------------------------------- figure
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e4e2dc"
ORANGE, AQUA, BLUE, VIOLET = "#eb6834", "#1baf7a", "#2a78d6", "#8a5cd1"
PER_COL = {"night": "#3d3c39", "morning": "#f2c14e", "afternoon": "#eb6834"}
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "axes.labelcolor": INK2,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK})
halo = [pe_.withStroke(linewidth=3.2, foreground="white")]
fig, axes = plt.subplots(len(DAYS), 1, figsize=(12, 3.5 * len(DAYS) + 0.6))
for ax, day in zip(np.atleast_1d(axes), DAYS):
    z = np.load(L.C / f"{day}.npz")
    r, Y, t = z["r"], z["Y"], pd.to_datetime(z["t"])
    keep = (r >= 150) & (r <= 4000)
    Z = np.log10(np.where(Y[keep] > 0, Y[keep], np.nan))
    Z = Z - np.nanpercentile(Z, 98, axis=0, keepdims=True)
    lo, hi = np.nanpercentile(Z, [4, 99.5])
    rk = r[keep] / 1000
    redge = np.concatenate([[rk[0] - (rk[1] - rk[0]) / 2], (rk[1:] + rk[:-1]) / 2, [rk[-1] + (rk[-1] - rk[-2]) / 2]])
    for j in range(len(t)):
        ax.pcolormesh([t[j] - pd.Timedelta("15min"), t[j] + pd.Timedelta("15min")], redge, Z[:, j:j + 1],
                      cmap="Greys", vmin=lo, vmax=hi, shading="flat", rasterized=True)
    d0 = pd.Timestamp(day)
    rise, noon, sset = pe.sun_times(d0)
    for a, b, per in ((d0, rise + pd.Timedelta(hours=pe.NIGHT_UNTIL_SUNRISE_H), "night"),
                      (rise + pd.Timedelta(hours=pe.NIGHT_UNTIL_SUNRISE_H), noon, "morning"),
                      (noon, sset, "afternoon"), (sset, d0 + pd.Timedelta("24h"), "night")):
        ax.axvspan(a, b, ymin=0.965, ymax=1.0, color=PER_COL[per], lw=0)
    f = L.C / f"{day}_mpl.csv"
    if f.exists():
        m = pd.read_csv(f, parse_dates=["Time"])
        s = m.set_index("Time")["PBL from MPL (m)"].astype(float) / 1000
        seg = (s.index.to_series().diff() > pd.Timedelta("15min")).cumsum().values
        for _, g in s.groupby(seg):
            ax.plot(g.index, g.values, color=BLUE, lw=1.3, path_effects=halo, zorder=3)
    g = S[S.day == day]
    e = g[g.layer2_label == "elevated"]
    ax.scatter(g.Time, g.RL_top_m / 1000, s=30, marker="D", color=AQUA, edgecolors="white", lw=0.8, zorder=5)
    ax.scatter(e.Time, e.ALT_upper_m / 1000, s=40, marker="^", color=VIOLET, edgecolors="white", lw=0.8, zorder=5)
    ax.scatter(g.Time, g.PBL_m / 1000, s=40, color=ORANGE, edgecolors="white", lw=0.9, zorder=6)
    nn = g[g.PBL_rule == "night_one_layer"]
    ax.scatter(nn.Time, np.full(len(nn), 0.22), s=22, marker="v", color=INK2, zorder=6)
    ax.set_xlim(d0, d0 + pd.Timedelta("24h")); ax.set_ylim(0.15, 4.0)
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 25, 3)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_ylabel("height (km AGL)")
    ax.set_title(f"{d0:%a %d %b %Y}   sunrise {rise:%H:%M} · solar noon {noon:%H:%M} · sunset {sset:%H:%M}",
                 loc="left", fontsize=10, fontweight="bold", pad=8)
    for sp in ax.spines.values():
        sp.set_visible(False)
np.atleast_1d(axes)[-1].set_xlabel("local time")
fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=7, color=ORANGE, mec="white", label="PBL_m (S5)"),
                    Line2D([], [], ls="", marker="D", ms=6, color=AQUA, mec="white", label="residual-layer top"),
                    Line2D([], [], ls="", marker="^", ms=7, color=VIOLET, mec="white", label="detached (elevated) layer top"),
                    Line2D([], [], ls="", marker="v", ms=6, color=INK2, label="night, one layer: PBL not seen"),
                    Line2D([], [], color=BLUE, lw=1.8, label="Mini-MPL PBL")],
           loc="upper left", ncol=5, frameon=False, bbox_to_anchor=(0.01, 1.0), fontsize=9)
fig.legend(handles=[Patch(color=PER_COL[k], label=k) for k in ORDER], title="strip on top = period",
           loc="upper right", ncol=3, frameon=False, bbox_to_anchor=(0.99, 1.0), fontsize=9, title_fontsize=9)
fig.suptitle("S5: which layer is the boundary layer, by time of day (our parallel-channel NRB underneath)",
             x=0.01, y=1.035, ha="left", fontsize=12, fontweight="bold", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.965))
fig.savefig(R / "s5_labels_rti.png", dpi=140, bbox_inches="tight")
print("\n" + str(R / "s5_labels_rti.png"))
