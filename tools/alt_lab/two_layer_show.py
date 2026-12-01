"""How often two layer tops show up (Nov 2026), and what they look like.

Reads results/two_top.csv (run two_top.py first) and the cached NRB (cache/<day>.npz).
Writes three figures to results/:
  two_layer_freq.png      one row per day, one cell per profile: two layers / one layer / no top;
                          % per day; spacing of the two tops
  two_layer_rti.png       RTI of chosen days with both tops on top (and the Mini-MPL PBL)
  two_layer_profiles.png  single profiles: a clear two-layer case, a borderline one and a one-layer one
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
C, R = H / "cache", H / "results"
DAYS = sys.argv[1:] or ["2026-11-04", "2026-11-18", "2026-11-22"]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e4e2dc"
ORANGE, AQUA, BLUE = "#eb6834", "#1baf7a", "#2a78d6"
TWO, ONE, NONE = ORANGE, BLUE, "#c9c7c1"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "axes.labelcolor": INK2,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK,
                     "axes.edgecolor": GRID})
halo = [pe_.withStroke(linewidth=3.2, foreground="white")]

T = pd.read_csv(R / "two_top.csv", parse_dates=["time"])
T["state"] = np.where(T.two_layer, "two", np.where(T.upper.notna() | T.lower.notna(), "one", "none"))
T["top"] = np.where(T.two_layer, T.upper, T.upper.fillna(T.lower))   # the one top of a one-layer profile
T["sep"] = T.upper - T.lower


def clean(ax):
    for sp in ax.spines.values():
        sp.set_visible(False)


# ---------------------------------------------------------------- 1. how often
days = sorted(T.day.unique())
fig = plt.figure(figsize=(13, 8.2))
gs = fig.add_gridspec(2, 2, width_ratios=[4.2, 1], height_ratios=[3.2, 1.15], hspace=0.42, wspace=0.05)
ax, axp, axh = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
col = {"two": TWO, "one": ONE, "none": NONE}
for y, day in enumerate(days):
    g = T[T.day == day]
    d0 = pd.Timestamp(day)
    for _, p in g.iterrows():
        x = (p.time - d0) / pd.Timedelta("1h")
        ax.add_patch(plt.Rectangle((x - 0.24, y - 0.36), 0.48, 0.72, color=col[p.state], lw=0))
    pct = g.two_layer.mean() * 100
    axp.barh(y, pct, height=0.62, color=TWO, lw=0)
    axp.text(pct + 2, y, f"{pct:.0f} %  ({len(g)})", va="center", fontsize=8.5, color=INK2)
ax.set_xlim(0, 24); ax.set_ylim(len(days) - 0.5, -0.5)
ax.set_xticks(range(0, 25, 3)); ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 3)])
ax.set_yticks(range(len(days))); ax.set_yticklabels([pd.Timestamp(d).strftime("%a %d %b") for d in days])
ax.set_xlabel("local time (one cell = one 30-min profile; blank = no data)")
ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True); clean(ax)
axp.set_ylim(len(days) - 0.5, -0.5); axp.set_xlim(0, 135); axp.set_yticks([])
axp.set_xticks([0, 50, 100]); axp.set_xticklabels(["0", "50", "100 %"])
axp.set_title("two layers, % of the day's profiles (n)", loc="left", fontsize=9, color=INK2)
axp.grid(axis="x", color=GRID, lw=0.8); axp.set_axisbelow(True); clean(axp)

d = T[T.two_layer]
bins = np.arange(300, 2101, 100)
axh.hist(d.sep.clip(upper=2050), bins=bins, color=TWO, rwidth=0.86)
axh.axvline(500, color=INK2, lw=1, ls=(0, (3, 3)))
small = (d.sep < 500).mean() * 100
axh.text(505, axh.get_ylim()[1] * 0.92, f"{small:.0f} % of two-layer profiles have the tops < 500 m apart "
         "(borderline, may flip to one layer in the next profile)", fontsize=8.5, color=INK2, va="top")
axh.set_xlabel("distance between the two tops, upper − lower (m; ≥ 300 m counts as two layers)")
axh.set_ylabel("profiles"); axh.set_xlim(300, 2100)
axh.grid(axis="y", color=GRID, lw=0.8); axh.set_axisbelow(True); clean(axh)

n_found = (T.state != "none").sum()
fig.legend(handles=[Patch(color=TWO, label="two layers (tops > 300 m apart)"),
                    Patch(color=ONE, label="one layer"), Patch(color=NONE, label="no top found")],
           loc="upper left", ncol=3, frameon=False, bbox_to_anchor=(0.005, 0.965), fontsize=9.5)
fig.suptitle(f"Two layer tops in November 2026: {T.two_layer.sum()} of {n_found} profiles "
             f"({T.two_layer.sum() / n_found * 100:.0f} %), every hour of the day, 0–88 % per day",
             x=0.01, y=1.0, ha="left", fontsize=12.5, fontweight="bold", color=INK)
fig.savefig(R / "two_layer_freq.png", dpi=140, bbox_inches="tight")
plt.close(fig)


# ---------------------------------------------------------------- 2. RTI with both tops
def rti(ax, day):
    z = np.load(C / f"{day}.npz")
    r, Y, t = z["r"], z["Y"], pd.to_datetime(z["t"])
    keep = (r >= 150) & (r <= 4000)
    Z = np.log10(np.where(Y[keep] > 0, Y[keep], np.nan))
    Z = Z - np.nanpercentile(Z, 98, axis=0, keepdims=True)
    lo, hi = np.nanpercentile(Z, [4, 99.5])
    rk = r[keep] / 1000
    redge = np.concatenate([[rk[0] - (rk[1] - rk[0]) / 2], (rk[1:] + rk[:-1]) / 2,
                            [rk[-1] + (rk[-1] - rk[-2]) / 2]])
    for j in range(len(t)):
        ax.pcolormesh([t[j] - pd.Timedelta("15min"), t[j] + pd.Timedelta("15min")], redge, Z[:, j:j + 1],
                      cmap="Greys", vmin=lo, vmax=hi, shading="flat", rasterized=True)
    f = C / f"{day}_mpl.csv"
    if f.exists():
        m = pd.read_csv(f, parse_dates=["Time"])
        if len(m):
            s = m.set_index("Time")["PBL from MPL (m)"].astype(float) / 1000
            seg = (s.index.to_series().diff() > pd.Timedelta("15min")).cumsum().values
            for _, g in s.groupby(seg):
                ax.plot(g.index, g.values, color=BLUE, lw=1.4, path_effects=halo, zorder=3)
    g = T[T.day == day]
    two, one = g[g.two_layer], g[g.state == "one"]
    ax.vlines(two.time, two.lower / 1000, two.upper / 1000, color="white", lw=2.6, zorder=4)
    ax.vlines(two.time, two.lower / 1000, two.upper / 1000, color=ORANGE, lw=1.0, alpha=0.7, zorder=4)
    ax.scatter(two.time, two.lower / 1000, s=36, facecolors="white", edgecolors=ORANGE, lw=1.7, zorder=5)
    ax.scatter(two.time, two.upper / 1000, s=30, marker="D", color=ORANGE, edgecolors="white", lw=0.8, zorder=5)
    ax.scatter(one.time, one.top / 1000, s=26, marker="s", color=AQUA, edgecolors="white", lw=0.8, zorder=5)
    d0 = pd.Timestamp(day)
    ax.set_xlim(d0, d0 + pd.Timedelta("24h")); ax.set_ylim(0.15, 4.0)
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 25, 3)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_ylabel("height (km AGL)")
    ax.set_title(f"{d0:%a %d %b %Y}: two layers in {g.two_layer.mean() * 100:.0f} % of profiles",
                 loc="left", fontsize=10, fontweight="bold", pad=4)
    clean(ax)


fig, axes = plt.subplots(len(DAYS), 1, figsize=(12, 3.3 * len(DAYS) + 0.6))
for ax, day in zip(np.atleast_1d(axes), DAYS):
    rti(ax, day)
np.atleast_1d(axes)[-1].set_xlabel("local time")
fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=7, mfc="white", mec=ORANGE, mew=1.7, label="lower top"),
                    Line2D([], [], ls="", marker="D", ms=6, color=ORANGE, mec="white", label="upper top"),
                    Line2D([], [], ls="", marker="s", ms=6, color=AQUA, mec="white", label="one layer: its top"),
                    Line2D([], [], color=BLUE, lw=1.8, label="Mini-MPL PBL")],
           loc="upper left", ncol=4, frameon=False, bbox_to_anchor=(0.01, 0.995), fontsize=9.5)
fig.suptitle("What two layers look like: our parallel-channel NRB (darker = more backscatter; log, each profile scaled to itself)",
             x=0.01, y=1.03, ha="left", fontsize=12, fontweight="bold", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.975))
fig.savefig(R / "two_layer_rti.png", dpi=140, bbox_inches="tight")
plt.close(fig)


# ---------------------------------------------------------------- 3. single profiles
def pick(mask, target):
    g = T[mask & T.ref]
    return g.iloc[int(np.argmin(np.abs(g.sep - target)))] if len(g) else None


cases = [("clear two layers", pick(T.two_layer & (T.sep > 900), 1100)),
         ("borderline two layers (tops ~400 m apart)", pick(T.two_layer, 400)),
         ("one layer", pick(T.state.eq("one") & (T.sep.abs() < 120), 0))]
fig, axes = plt.subplots(1, 3, figsize=(12.5, 5.2), sharey=True)
for ax, (name, p) in zip(axes, cases):
    if p is None:
        continue
    z = np.load(C / f"{p.day}.npz")
    r, Y, t = z["r"], z["Y"], pd.to_datetime(z["t"])
    k = int(np.argmin(np.abs(t - p.time)))
    m = (r >= 150) & (r <= 4000)
    y = pd.Series(Y[m, k]).rolling(15, center=True, min_periods=1).mean().values
    ax.plot(y / np.nanmax(y[r[m] >= 300]), r[m] / 1000, color=INK2, lw=1.2)
    if p.two_layer:
        ax.axhspan(0.15, p.lower / 1000, color=ORANGE, alpha=0.10, lw=0)
        ax.axhspan(p.lower / 1000, p.upper / 1000, color=ORANGE, alpha=0.04, lw=0)
        ax.axhline(p.lower / 1000, color=ORANGE, lw=1.6, ls=(0, (4, 2)))
        ax.axhline(p.upper / 1000, color=ORANGE, lw=1.6)
        ax.text(1.02, p.lower / 1000, f" lower {p.lower:.0f} m", color=INK, va="bottom", fontsize=9)
        ax.text(1.02, p.upper / 1000, f" upper {p.upper:.0f} m", color=INK, va="bottom", fontsize=9)
        ax.text(0.03, (0.15 + p.lower / 1000) / 2, "layer 1", color=INK2, fontsize=9)
        ax.text(0.03, (p.lower + p.upper) / 2000, "layer 2", color=INK2, fontsize=9)
    else:
        ax.axhspan(0.15, p.top / 1000, color=AQUA, alpha=0.10, lw=0)
        ax.axhline(p.top / 1000, color=AQUA, lw=1.6)
        ax.text(1.02, p.top / 1000, f" top {p.top:.0f} m", color=INK, va="bottom", fontsize=9)
    if np.isfinite(p.mpl):
        ax.axhline(p.mpl / 1000, color=BLUE, lw=1.4, ls=(0, (1, 2)))
    ax.set_xlim(0, 1.45); ax.set_ylim(0.15, 3.5)
    ax.set_xlabel("NRB parallel (scaled, 1 = max above 300 m)")
    ax.set_title(f"{name}\n{p.time:%d %b %H:%M}", loc="left", fontsize=10, fontweight="bold")
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True); clean(ax)
axes[0].set_ylabel("height (km AGL)")
fig.suptitle("Single profiles: where the lower and upper tops sit on the backscatter profile",
             x=0.01, y=1.06, ha="left", fontsize=12, fontweight="bold", color=INK)
fig.legend(handles=[Line2D([], [], color=ORANGE, lw=1.6, ls=(0, (4, 2)), label="lower top"),
                    Line2D([], [], color=ORANGE, lw=1.6, label="upper top"),
                    Line2D([], [], color=AQUA, lw=1.6, label="one layer: its top"),
                    Line2D([], [], color=BLUE, lw=1.4, ls=(0, (1, 2)), label="Mini-MPL PBL")],
           loc="upper left", ncol=4, frameon=False, bbox_to_anchor=(0.01, 1.02), fontsize=9.5)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(R / "two_layer_profiles.png", dpi=140, bbox_inches="tight")
plt.close(fig)
for f in ("two_layer_freq.png", "two_layer_rti.png", "two_layer_profiles.png"):
    print(R / f)
