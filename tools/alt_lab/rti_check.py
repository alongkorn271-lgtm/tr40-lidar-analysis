"""RTI of our ∥ NRB with the ALT from two window sizes and the Mini-MPL PBL on top,
so a person can judge by eye which one follows the visible aerosol-layer top."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.patheffects as pe_
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
H = Path(__file__).parent
sys.path.insert(0, str(H))
import alt_lab as L  # noqa: E402

DAYS = sys.argv[1:] or ["2026-11-16", "2026-11-21", "2026-11-22"]
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
ORANGE, AQUA, BLUE = "#eb6834", "#1baf7a", "#2a78d6"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "axes.labelcolor": INK2,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK})

profs = [p for p in L.load() if p["day"] in DAYS]
cache = {"win": {}, "W": {}}
a250 = L.run(profs, dict(fc=0.010, tol=250, rmin=300, ml=0.7, rule="highest", cont=0), cache)
a1000 = L.run(profs, dict(fc=0.0015, tol=1000, rmin=300, ml=0.7, rule="highest", cont=0), cache)

fig, axes = plt.subplots(len(DAYS), 1, figsize=(12, 3.3 * len(DAYS) + 0.6), sharex=False)
axes = np.atleast_1d(axes)
halo = [pe_.withStroke(linewidth=3.2, foreground="white")]
for ax, day in zip(axes, DAYS):
    z = np.load(L.C / f"{day}.npz")
    r, Y, t = z["r"], z["Y"], pd.to_datetime(z["t"])
    keep = (r >= 150) & (r <= 4000)
    Z = np.log10(np.where(Y[keep] > 0, Y[keep], np.nan))
    Z = Z - np.nanpercentile(Z, 98, axis=0, keepdims=True)   # each profile on its own scale
    lo, hi = np.nanpercentile(Z, [4, 99.5])
    # one column per 30-min profile; leave real gaps (> 45 min) empty
    edges = list(t - pd.Timedelta("15min")) + [t[-1] + pd.Timedelta("15min")]
    rk = r[keep] / 1000
    redge = np.concatenate([[rk[0] - (rk[1] - rk[0]) / 2], (rk[1:] + rk[:-1]) / 2, [rk[-1] + (rk[-1] - rk[-2]) / 2]])
    for j in range(len(t)):
        ax.pcolormesh([edges[j], edges[j + 1]], redge, Z[:, j:j + 1], cmap="Greys",
                      vmin=lo, vmax=hi, shading="flat", rasterized=True)
    m = pd.read_csv(L.C / f"{day}_mpl.csv", parse_dates=["Time"]) if (L.C / f"{day}_mpl.csv").exists() else None
    if m is not None and len(m):
        s = m.set_index("Time")["PBL from MPL (m)"].astype(float) / 1000
        seg = (s.index.to_series().diff() > pd.Timedelta("15min")).cumsum().values
        for _, g in s.groupby(seg):
            ax.plot(g.index, g.values, color=BLUE, lw=1.4, path_effects=halo, zorder=3)
    idx = [i for i, p in enumerate(profs) if p["day"] == day]
    tt = [profs[i]["t"] for i in idx]
    ax.scatter(tt, a250[idx] / 1000, s=34, facecolors="white", edgecolors=ORANGE, lw=1.6, zorder=4)
    ax.scatter(tt, a1000[idx] / 1000, s=26, marker="D", color=AQUA, edgecolors="white", lw=0.8, zorder=5)
    d0 = pd.Timestamp(day)
    ax.set_xlim(d0, d0 + pd.Timedelta("24h")); ax.set_ylim(0.15, 4.0)
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 25, 3)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_ylabel("height (km AGL)")
    ax.set_title(f"{d0:%a %d %b %Y}", loc="left", fontsize=10, fontweight="bold", pad=4)
    for sp in ax.spines.values():
        sp.set_visible(False)
axes[-1].set_xlabel("local time")
handles = [Line2D([], [], color=BLUE, lw=1.8, label="Mini-MPL PBL"),
           Line2D([], [], ls="", marker="o", ms=7, mfc="white", mec=ORANGE, mew=1.6, label="our ALT, Haar 250 m"),
           Line2D([], [], ls="", marker="D", ms=6, color=AQUA, mec="white", label="our ALT, Haar 1000 m")]
fig.legend(handles=handles, loc="upper left", ncol=3, frameon=False, bbox_to_anchor=(0.01, 0.995), fontsize=9.5)
fig.suptitle("Check by eye: our parallel-channel NRB (darker = more backscatter; log, each profile scaled to itself) with each ALT on top",
             x=0.01, y=1.03, ha="left", fontsize=12, fontweight="bold", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.975))
out = H / "results" / "rti_check.png"
fig.savefig(out, dpi=140, bbox_inches="tight")
print(out)
