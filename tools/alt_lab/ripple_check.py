"""The height-adaptive Haar window rounds its half-window to whole bins, a(h) -> round(a/dr) bins.
The window grows by one bin every 2*dr of height (7.5 m on the TR40, 60 m on the MPL), so W(h)
gets a saw-tooth that makes false local minima on flat stretches. Those stop where the window
reaches its cap (0.5*h = 750 m -> h = 1500 m), so the "highest strong edge" rule piles up just
below 1500 m (TR40 Nov: 76 of 550 at 1495 m; MPL Apr: 1482 of 4386 at 1470 m).

Fix tested here: a continuous half-window — the cumulative sum is interpolated at fractional bin
positions, so W(h) changes smoothly with h. Scores against the usable Mini-MPL PBL as in adapt_lab.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).parent
sys.path.insert(0, str(H))
import adapt_lab as A  # noqa: E402


def haar_frac(ru, yd, dr, k, amin, amax, full=False):
    """As adapt_lab.haar_var but the half-window is a fractional number of bins."""
    n = yd.size
    i = np.arange(n, dtype=float)
    nb = np.clip(k * ru, amin, amax) / dr
    fit = np.minimum(nb, np.minimum(i, n - i))
    cs = np.concatenate([[0.0], np.cumsum(yd)])
    C = lambda x: np.interp(x, np.arange(n + 1, dtype=float), cs)
    W = np.full(n, np.nan)
    ok = (fit >= nb - 1e-9) if full else (fit >= max(2.0, amin / dr / 2))
    ii, ff = i[ok], fit[ok]
    W[ok] = (C(ii + ff) - C(ii)) / ff - (C(ii) - C(ii - ff)) / ff
    return W


def run_with(haar, fc, k, amin, amax, ml=0.7):
    alt = np.full(len(A.profs), np.nan)
    for i, q in enumerate(A.PREP[fc]):
        lo, hi = A.WIN[i]
        if q is None or not hi > lo:
            continue
        W = haar(q[0], q[1], q[2], k, amin, amax)
        h, w = A.minima(W, q[0], lo, hi)
        if not h.size:
            continue
        keep = w <= ml * w.min()
        alt[i] = h[keep].max()
    return alt


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    rows = []
    for name, haar in (("integer bins (now)", A.haar_var), ("continuous window", haar_frac)):
        for cap in (600, 750, 1000, 1250, 1500):
            alt = run_with(haar, 0.005, 0.5, 100, cap)
            s = A.score(alt)
            edge = 2 * cap
            pile = np.isfinite(alt) & (alt >= edge - 25) & (alt <= edge + 5)
            rows.append({"window": name, "cap m": cap, "1-14 all": s["1-14 all"], "16-23 all": s["16-23 all"],
                         "16-23 day": s["16-23 day"], "16-23 night": s["16-23 night"], "bias": s["bias"],
                         f"at cap edge %": pile.sum() / np.isfinite(alt).sum() * 100,
                         "found %": s["found all %"], "<800m %": s["<800m %"], "jump": s["jump"]})
    T = pd.DataFrame(rows)
    T.to_csv(H / "results" / "ripple_check.csv", index=False, encoding="utf-8-sig")
    print(T.round(1).to_string(index=False))
