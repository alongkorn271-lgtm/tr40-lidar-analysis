"""November 2026: Mini-MPL's own PBL vs our ALT (reported = MPL-guided, and unguided)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

H = Path(__file__).parent
A = pd.read_csv(H / "results" / "alt.csv", parse_dates=["Time"])
M = pd.read_csv(H / "results" / "mpl_pbl.csv", parse_dates=["Time"]).sort_values("Time")

# palette: reference palette slots 1-2 (validated all-pairs) + neutral ink for the MPL reference
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, MPLC, CLOUD = "#2a78d6", "#eb6834", "#52514e", "#ecebe6"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.titlecolor": INK, "figure.facecolor": "white", "axes.facecolor": "white"})

LOWCLOUD = 3000.0
M["lowcloud"] = M["Cloud1 base (m)"] < LOWCLOUD
A = A.sort_values("Time")
# nearest MPL record within 5 min of each TR40 profile
J = pd.merge_asof(A, M[["Time", "PBL from MPL (m)", "Cloud1 base (m)", "lowcloud"]].rename(columns={"Time": "mpl_time"}),
                  left_on="Time", right_on="mpl_time", direction="nearest", tolerance=pd.Timedelta("5min"))
J["mpl_pbl"] = J["PBL from MPL (m)"]
J["d_rep"] = J["ALT_TR40_m"] - J["mpl_pbl"]
J["d_ung"] = J["ALT_profile_m"] - J["mpl_pbl"]
J["clear"] = ~J["lowcloud"].fillna(False).astype(bool)
J.to_csv(H / "results" / "pbl_matched.csv", index=False, encoding="utf-8-sig")


def stats(d, ok):
    d = d[ok].dropna()
    if not len(d):
        return dict(n=0)
    return dict(n=len(d), bias=d.median(), mad=d.abs().median(), w400=(d.abs() <= 400).mean() * 100,
                rmse=float(np.sqrt((d ** 2).mean())))


# ---------------------------------------------------------------- figure 1: one panel per day
days = sorted(A["day"].unique())
ncol = 4
nrow = int(np.ceil(len(days) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(15, 2.55 * nrow + 1.0), sharex=False, sharey=True)
axes = axes.ravel()
for ax, day in zip(axes, days):
    d0 = pd.Timestamp(day)
    m = M[M.day == day]
    a = J[J.day == day]
    # low cloud (MPL cloud base < 3 km): light bands
    if len(m):
        lc = m[m.lowcloud]
        for t in lc["Time"]:
            ax.axvspan(t - pd.Timedelta("2.5min"), t + pd.Timedelta("2.5min"), color=CLOUD, lw=0, zorder=0)
        mm = m.set_index("Time")["PBL from MPL (m)"] / 1000
        gaps = mm.index.to_series().diff() > pd.Timedelta("15min")
        seg = gaps.cumsum()
        for _, s in mm.groupby(seg.values):
            ax.plot(s.index, s.values, color=MPLC, lw=1.4, zorder=2, solid_capstyle="round")
    ax.scatter(a["Time"], a["ALT_profile_m"] / 1000, s=22, facecolors="white", edgecolors=ORANGE, lw=1.2, zorder=3)
    ax.scatter(a["Time"], a["ALT_TR40_m"] / 1000, s=16, color=BLUE, edgecolors="white", lw=0.6, zorder=4)
    ax.set_xlim(d0, d0 + pd.Timedelta("24h"))
    ax.set_ylim(0, 4)
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 25, 6)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H"))
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    sr = stats(a["d_rep"], a["clear"])
    su = stats(a["d_ung"], a["clear"])
    title = f"{d0:%a %d %b}"
    if not len(m):
        title += "   (no MPL yet)"
    elif day == "2026-11-20":
        title += "   (MPL to 07:00 only)"
    ax.set_title(title, loc="left", fontsize=9.5, fontweight="bold", pad=3)
    if sr.get("n"):
        ax.text(0.99, 0.97, f"median |Δ|  reported {sr['mad']:.0f} m · unguided {su['mad']:.0f} m",
                transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=INK2, zorder=6,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9))
for ax in axes[len(days):]:
    ax.axis("off")
for i in range(0, len(days), ncol):
    axes[i].set_ylabel("height (km AGL)")
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
handles = [Line2D([], [], color=MPLC, lw=1.6, label="Mini-MPL PBL (its own, every 5 min)"),
           Line2D([], [], ls="", marker="o", ms=5.5, color=BLUE, mec="white", label="Our ALT, as reported (searched within MPL PBL ± 300 m)"),
           Line2D([], [], ls="", marker="o", ms=6, mfc="white", mec=ORANGE, mew=1.3, label="Our ALT, unguided (TR40 signal only, 0–4 km)"),
           Patch(color=CLOUD, label="MPL saw cloud below 3 km")]
fig.legend(handles=handles, loc="upper left", ncol=4, frameon=False, bbox_to_anchor=(0.01, 0.995), fontsize=9)
fig.suptitle("Layer height, November 2026 — TR40 ALT vs Mini-MPL PBL (local time, hours on x)",
             x=0.01, y=1.025, ha="left", fontsize=12, fontweight="bold", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.975))
fig.savefig(H / "results" / "pbl_nov_daily.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- figure 2: scatter + daily bias
fig = plt.figure(figsize=(15, 5.2))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.35], wspace=0.28)
ok = J["mpl_pbl"].notna()
for k, (col, dcol, colr, lab) in enumerate([("ALT_TR40_m", "d_rep", BLUE, "Our ALT, as reported (MPL-guided)"),
                                             ("ALT_profile_m", "d_ung", ORANGE, "Our ALT, unguided (TR40 only)")]):
    ax = fig.add_subplot(gs[0, k])
    c = J[ok & J.clear]
    cl = J[ok & ~J.clear]
    ax.fill_between([0, 4], [-0.4, 3.6], [0.4, 4.4], color=GRID, alpha=0.55, lw=0, zorder=0)
    ax.plot([0, 4], [0, 4], color=AXIS, lw=1, zorder=1)
    ax.scatter(cl["mpl_pbl"] / 1000, cl[col] / 1000, s=14, facecolors="none", edgecolors=MUTED, lw=0.7,
               zorder=2, label="under low cloud (< 3 km)")
    if k == 0:
        ax.scatter(c["mpl_pbl"] / 1000, c[col] / 1000, s=16, color=colr, edgecolors="white", lw=0.5, zorder=3,
                   label="no low cloud")
    else:
        ax.scatter(c["mpl_pbl"] / 1000, c[col] / 1000, s=18, facecolors="white", edgecolors=colr, lw=1.1, zorder=3,
                   label="no low cloud")
    s = stats(J[dcol], ok & J.clear)
    r = c["mpl_pbl"].corr(c[col])
    ax.text(0.03, 0.97, f"no low cloud: n = {s['n']}\nbias (median Δ) {s['bias']:+.0f} m\n"
                        f"median |Δ| {s['mad']:.0f} m · RMSE {s['rmse']:.0f} m\nwithin ±400 m {s['w400']:.0f} % · r {r:.2f}",
            transform=ax.transAxes, va="top", fontsize=8.5, color=INK, linespacing=1.4)
    if k == 0:
        ax.text(0.97, 0.30, "searched only within\nMPL PBL ± 300 m, so this\nagreement is partly built in",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=INK2, style="italic")
    ax.set_xlim(0, 4); ax.set_ylim(0, 4); ax.set_aspect("equal")
    ax.set_xlabel("Mini-MPL PBL (km)"); ax.set_ylabel(f"{lab.split(',')[0]} (km)")
    ax.set_title(lab, loc="left", fontsize=10, fontweight="bold")
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(loc="lower right", frameon=False, fontsize=8)

ax = fig.add_subplot(gs[0, 2])
g = J[ok & J.clear].groupby("day")
daily = pd.DataFrame({"rep": g["d_rep"].median(), "ung": g["d_ung"].median(), "n": g.size()})
daily.index = pd.to_datetime(daily.index)
ax.axhline(0, color=AXIS, lw=1)
ax.axhspan(-400, 400, color=GRID, alpha=0.45, lw=0)
ax.plot(daily.index, daily["rep"], color=BLUE, lw=2, marker="o", ms=5, mec="white", label="reported (MPL-guided)")
ax.plot(daily.index, daily["ung"], color=ORANGE, lw=2, marker="o", ms=5.5, mfc="white", mec=ORANGE, mew=1.3,
        label="unguided (TR40 only)")
ax.set_ylabel("daily median of (ours − MPL PBL), m")
ax.set_title("Daily bias, profiles without low cloud", loc="left", fontsize=10, fontweight="bold")
ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.legend(loc="lower left", frameon=False, fontsize=8.5)
LO = -1000
ax.set_ylim(LO, 500)
for t, v in daily["ung"].items():               # off-scale days: pin to the floor and label
    if v < LO:
        ax.annotate(f"{t:%d %b}: {v:.0f} m\n(MPL only to 07:00)", xy=(t, LO + 15), xytext=(t, LO + 260),
                    ha="right", fontsize=8, color=INK2,
                    arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.9))
fig.suptitle("TR40 ALT vs Mini-MPL PBL, November 2026 (grey band = ±400 m)", x=0.01, ha="left",
             fontsize=12, fontweight="bold", color=INK, y=1.0)
fig.savefig(H / "results" / "pbl_nov_scatter.png", dpi=150, bbox_inches="tight")
plt.close(fig)

print(daily.round(0).to_string())
for k, dcol in (("reported", "d_rep"), ("unguided", "d_ung")):
    print(k, "clear", {a: round(b, 1) for a, b in stats(J[dcol], ok & J.clear).items()},
          "| cloud", {a: round(b, 1) for a, b in stats(J[dcol], ok & ~J.clear).items()})
