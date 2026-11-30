"""Why do 20-23 Nov nights disagree? Show the search window caps and candidate edges."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).parent
sys.path.insert(0, str(H))
import alt_lab as L  # noqa: E402

days = sys.argv[1:] or ["2026-11-22", "2026-11-23"]
profs = [p for p in L.load() if p["day"] in days]
for p in profs:
    if not (p["t"].hour >= 19 or p["t"].hour < 7):
        continue
    lo0, hi_snr = L.search_window(p, 300, snr_cap=True, cloud_cap=False)
    lo1, hi_all = L.search_window(p, 300, snr_cap=True, cloud_cap=True)
    ru, W = L.haar(p, 0.010, 250)
    c_all = L.pe.falling_edges(W, ru, 300, L.RMAX, multilayer_limit=0.6)
    c_cap = L.pe.falling_edges(W, ru, lo1, hi_all, multilayer_limit=0.6)
    y = p["y"]; r = p["r"]
    prof = {h: float(np.nanmedian(y[(r > h - 50) & (r < h + 50)])) for h in (500, 1000, 1500, 2000, 2500, 3000, 3500)}
    print(f"{p['t']:%d %H:%M} MPL {p['mpl']:5.0f}  snr-top {hi_snr:5.0f}  after cloud cap {hi_all:5.0f} | "
          f"edges 0.3-4 km {[int(c[0]) for c in c_all]} | in window {[int(c[0]) for c in c_cap]} | "
          f"NRB " + " ".join(f"{k/1000:.1f}:{v:.2f}" for k, v in prof.items()))
