"""Current unguided ALT vs a proposed rule (highest strong falling edge) vs Mini-MPL PBL, Nov 2026."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

H = Path(__file__).parent
sys.path.insert(0, str(H))
import alt_lab as L  # noqa: E402

INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
ORANGE, AQUA, MPLC, CLOUD = "#eb6834", "#1baf7a", "#52514e", "#ecebe6"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.titlecolor": INK, "figure.facecolor": "white", "axes.facecolor": "white"})

PROPOSED = dict(fc=0.010, tol=250, rmin=300, ml=0.7, rule="highest", cont=0)
profs = L.load()
new = L.run(profs, PROPOSED, {"win": {}, "W": {}})
cur = np.array([p["cur_profile"] for p in profs])
T = pd.DataFrame([dict(day=p["day"], t=p["t"], mpl=p["mpl"], spread=p["mpl_spread"], lowcloud=p["lowcloud"])
                  for p in profs])
T["cur"], T["new"] = cur, new
T["ref"] = (T.mpl.notna() & ~T.lowcloud & T.mpl.between(300, 3700) & ~(T.spread > 500))
T["test"] = T.day >= "2026-11-16"
T.to_csv(H / "results" / "alt_proposal_profiles.csv", index=False, encoding="utf-8-sig")


def st(d):
    d = d.dropna()
    return dict(n=len(d), bias=d.median(), mad=d.abs().median(), w400=(d.abs() <= 400).mean() * 100)


# ---------------------------------------------------------------- scatter: current vs proposed
fig, axes = plt.subplots(1, 2, figsize=(11, 5.4))
R = T[T.ref]
for ax, col, colr, title, hollow in ((axes[0], "cur", ORANGE, "Now: strongest edge, 0–4 km", True),
                                      (axes[1], "new", AQUA, "Proposed: highest strong edge, 0.3–4 km", False)):
    ax.fill_between([0, 4], [-0.4, 3.6], [0.4, 4.4], color=GRID, alpha=0.55, lw=0, zorder=0)
    ax.plot([0, 4], [0, 4], color=AXIS, lw=1, zorder=1)
    kw = dict(facecolors="white", edgecolors=colr, lw=1.1) if hollow else dict(color=colr, edgecolors="white", lw=0.5)
    ax.scatter(R.mpl / 1000, R[col] / 1000, s=20, marker="o" if hollow else "D", zorder=3, **kw)
    a, b = st(R[~R.test][col] - R[~R.test].mpl), st(R[R.test][col] - R[R.test].mpl)
    ax.text(0.03, 0.97, f"1–14 Nov (n {a['n']}): median |Δ| {a['mad']:.0f} m · ±400 m {a['w400']:.0f} %\n"
                        f"16–23 Nov (n {b['n']}): median |Δ| {b['mad']:.0f} m · ±400 m {b['w400']:.0f} %",
            transform=ax.transAxes, va="top", fontsize=8.5, color=INK, linespacing=1.5)
    ax.set_xlim(0, 4); ax.set_ylim(0, 4); ax.set_aspect("equal")
    ax.set_xlabel("Mini-MPL PBL (km)"); ax.set_ylabel("our ALT, TR40 signal only (km)")
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
fig.suptitle("Unguided ALT vs Mini-MPL PBL — profiles with a usable MPL reference (grey band ±400 m)",
             x=0.01, ha="left", fontsize=11.5, fontweight="bold", color=INK)
fig.text(0.01, -0.02, "Usable reference: no MPL cloud below 3 km, MPL PBL steady within 500 m over the acquisition, "
         "and not stuck at the ends of its range (< 300 m or ≥ 3.7 km). Rule tuned on 1–14 Nov, checked on 16–23 Nov.",
         fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(H / "results" / "alt_proposal_scatter.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- whole month, one panel per day
M = pd.concat([pd.read_csv(f, parse_dates=["Time"]).assign(day=f.stem[:10])
               for f in sorted(L.C.glob("2026-11-*_mpl.csv"))], ignore_index=True)
M["pbl"] = pd.to_numeric(M["PBL from MPL (m)"], errors="coerce")
M["cb"] = pd.to_numeric(M["Cloud1 base (m)"], errors="coerce")
days = sorted(T.day.unique())
ncol = 4
nrow = int(np.ceil(len(days) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(15, 2.55 * nrow + 1.0), sharey=True)
axes = axes.ravel()
for ax, day in zip(axes, days):
    d0 = pd.Timestamp(day)
    m = M[M.day == day].sort_values("Time")
    a = T[T.day == day]
    for t in m.loc[m.cb < 3000, "Time"]:
        ax.axvspan(t - pd.Timedelta("2.5min"), t + pd.Timedelta("2.5min"), color=CLOUD, lw=0, zorder=0)
    if len(m):
        s = m.set_index("Time")["pbl"] / 1000
        seg = (s.index.to_series().diff() > pd.Timedelta("15min")).cumsum().values
        for _, g in s.groupby(seg):
            ax.plot(g.index, g.values, color=MPLC, lw=1.3, zorder=2)
        top = m[m.pbl >= 3700]
        ax.scatter(top.Time, top.pbl / 1000, marker="x", s=10, color=MUTED, lw=0.8, zorder=2)
    ax.scatter(a.t, a.cur / 1000, s=22, facecolors="white", edgecolors=ORANGE, lw=1.1, zorder=3)
    ax.scatter(a.t, a.new / 1000, s=16, marker="D", color=AQUA, edgecolors="white", lw=0.5, zorder=4)
    ax.set_xlim(d0, d0 + pd.Timedelta("24h")); ax.set_ylim(0, 4.1)
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 25, 6)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H"))
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ttl = f"{d0:%a %d %b}" + ("   (MPL to 07:00 only)" if day == "2026-11-23" else "")
    ax.set_title(ttl, loc="left", fontsize=9.5, fontweight="bold", pad=3)
    r = a[a.ref]
    if len(r):
        ax.text(0.99, 0.97, f"median |Δ|  now {np.nanmedian(np.abs(r.cur - r.mpl)):.0f} m · proposed "
                            f"{np.nanmedian(np.abs(r.new - r.mpl)):.0f} m  (n {len(r)})",
                transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=INK2, zorder=6,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9))
for ax in axes[len(days):]:
    ax.axis("off")
for i in range(0, len(days), ncol):
    axes[i].set_ylabel("height (km AGL)")
handles = [Line2D([], [], color=MPLC, lw=1.5, label="Mini-MPL PBL (5 min)"),
           Line2D([], [], ls="", marker="x", ms=5, color=MUTED, label="MPL PBL at its 4 km limit"),
           Line2D([], [], ls="", marker="o", ms=6, mfc="white", mec=ORANGE, mew=1.2, label="Our ALT now (strongest edge)"),
           Line2D([], [], ls="", marker="D", ms=5, color=AQUA, mec="white", label="Our ALT, proposed (highest strong edge)"),
           Patch(color=CLOUD, label="MPL cloud below 3 km")]
fig.legend(handles=handles, loc="upper left", ncol=5, frameon=False, bbox_to_anchor=(0.01, 0.995), fontsize=9)
fig.suptitle("Unguided ALT, November 2026 — now vs proposed rule, against Mini-MPL PBL (local time)",
             x=0.01, y=1.025, ha="left", fontsize=12, fontweight="bold", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.975))
fig.savefig(H / "results" / "alt_proposal_daily.png", dpi=150, bbox_inches="tight")
plt.close(fig)

for nm, sub in (("1-14 Nov", R[~R.test]), ("16-23 Nov", R[R.test])):
    hrs = sub.t.dt.hour
    for part, msk in (("all", hrs >= 0), ("day 10-17", (hrs >= 10) & (hrs < 17)), ("night 19-07", (hrs >= 19) | (hrs < 7))):
        s0, s1 = st(sub[msk].cur - sub[msk].mpl), st(sub[msk].new - sub[msk].mpl)
        print(f"{nm:9s} {part:11s} n {s0['n']:3d} | now bias {s0['bias']:+5.0f} mad {s0['mad']:4.0f} w400 {s0['w400']:3.0f} % "
              f"| proposed bias {s1['bias']:+5.0f} mad {s1['mad']:4.0f} w400 {s1['w400']:3.0f} %")
