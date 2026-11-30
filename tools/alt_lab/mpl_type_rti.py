"""Prototype display: Mini-MPL particle type as an RTI (like SigmaMPL's "Particle Types" tab), from
cache_mpl/. Classes grouped as in mpl_layers_report (clean / polluted / cloud / dust-ash-rain /
molecular / undetected), MPL pbls on top. Bins where SigmaMPL forced the depol to its 1e-7 fill are
"undetected" (dark grey).
  python tools/alt_lab/mpl_type_rti.py 2026-03-20 2026-01-03 2025-07-15
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

H = Path(__file__).parent
DAYS = sys.argv[1:] or ["2026-03-20", "2026-01-03", "2025-07-15"]
GROUPS = [("Clean aerosol (δv 0.01–0.03)", "#2a78d6"), ("Polluted aerosol (δv 0.03–0.10)", "#eb6834"),
          ("Cloud", "#1baf7a"), ("Dust / ash / rain (δv > 0.10)", "#eda100"), ("Molecular", "#e9e7e1"),
          ("Undetected / below noise", "#6f6e69")]
CODE_GROUP = np.array([2, 2, 3, 3, 4, 0, 1, 5])            # MPL codes 0-7 -> group
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "axes.labelcolor": INK2,
                     "xtick.color": MUTED, "ytick.color": MUTED})


def day_slice(day):
    d0 = pd.Timestamp(day)
    for f in (H / "cache_mpl" / f"{d0:%Y%m}.npz",):
        z = np.load(f)
        t = pd.DatetimeIndex(z["t_lt"])
        m = (t >= d0) & (t < d0 + pd.Timedelta("1D"))
        return t[m], z["r_km"], z["particle_type"][m], z["depol"][m], z["pbls"][m, 0]


fig, axes = plt.subplots(len(DAYS), 1, figsize=(12, 3.0 * len(DAYS) + 0.7))
cmap = ListedColormap([c for _, c in GROUPS])
for ax, day in zip(np.atleast_1d(axes), DAYS):
    t, r, pt, dv, pbls = day_slice(day)
    g = CODE_GROUP[np.clip(pt.astype(int), 0, 7)].astype(float)
    g[dv <= 1e-6] = 5                                       # depol fill = below noise
    ax.pcolormesh(t, r, g.T, cmap=cmap, vmin=-0.5, vmax=5.5, shading="nearest", rasterized=True)
    ok = np.isfinite(pbls)
    ax.plot(t[ok], pbls[ok], color=INK, lw=0.9, alpha=0.85)
    d0 = pd.Timestamp(day)
    ax.set_xlim(d0, d0 + pd.Timedelta("1D")); ax.set_ylim(0.1, 6.0)
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 25, 3)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_ylabel("height (km AGL)")
    ax.set_title(f"{d0:%a %d %b %Y}", loc="left", fontsize=10, fontweight="bold", pad=4)
    for sp in ax.spines.values():
        sp.set_visible(False)
np.atleast_1d(axes)[-1].set_xlabel("local time · black line = MPL pbls")
fig.legend(handles=[Patch(color=c, label=n) for n, c in GROUPS], loc="upper left", ncol=3, frameon=False,
           bbox_to_anchor=(0.01, 1.0), fontsize=9)
fig.suptitle("Mini-MPL particle type (SigmaMPL classes, grouped) — prototype for a display tab",
             x=0.01, y=1.04, ha="left", fontsize=12, fontweight="bold", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.95))
out = H / "results" / "mpl_type_rti.png"
fig.savefig(out, dpi=140, bbox_inches="tight")
print(out)
