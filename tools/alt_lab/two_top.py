"""Two layer tops per profile + the depolarization of each layer.

  lower top = the LOWEST strong falling edge (fixed 250 m Haar, fc 0.010, >= 50 % of the strongest)
  upper top = the highest strong edge of the height-adaptive window (adapt_lab.PROPOSED)
  one layer when they are within 300 m of each other.

Per profile: mean delta_v (volume depol, Depol_delta_v) of layer 1 (450 m .. lower-100), layer 2
(lower+100 .. upper-100) and the free troposphere (upper+200 .. upper+700), using only bins with
SNR_perp >= 3; and which top the Mini-MPL PBL matches, by time of day. Answers: does delta tell the
layers apart (Nov 2026), and which top is "the PBL" at which hour?"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).parent
sys.path.insert(0, str(H))
import adapt_lab as A  # noqa: E402

LOW = (0.010, 0, 250, 250, True)
D_MIN = 450.0                       # delta below ~450 m is not trusted (parallel chain reads low)
P, mpl, ref = A.profs, A.mpl, A.ref


def lowest_strong(i):
    q = A.PREP[0.010][i]
    lo, hi = A.WIN[i]
    if q is None or not hi > lo:
        return np.nan
    W = A.CACHE.setdefault(("low", i), A.haar_var(q[0], q[1], q[2], *LOW[1:]))
    h, w = A.minima(W, q[0], lo, hi)
    if not h.size:
        return np.nan
    keep = w <= 0.5 * w.min()
    return float(h[keep].min())


low = np.array([lowest_strong(i) for i in range(len(P))])
up = A.run(*A.PROPOSED)
pol = {}


def layer_delta(i, a, b):
    p = P[i]
    if p["day"] not in pol:
        z = np.load(H / "cache_pol" / f"{p['day']}_pol.npz")
        pol[p["day"]] = (pd.to_datetime(z["t"]), z["r"], z["Depol_delta_v"], z["SNR_cross"])
    t, r, dv, sx = pol[p["day"]]
    k = int(np.argmin(np.abs(t - p["t"])))
    if abs(t[k] - p["t"]) > pd.Timedelta("2min") or not (np.isfinite(a) and np.isfinite(b) and b - a >= 100):
        return np.nan, np.nan, 0
    m = (r >= a) & (r <= b) & np.isfinite(dv[:, k]) & (sx[:, k] >= 3)
    if m.sum() < 10:
        return np.nan, np.nan, int(m.sum())
    d = dv[m, k]
    return float(np.median(d)), float(1.253 * np.std(d) / np.sqrt(m.sum())), int(m.sum())


rows = []
for i, p in enumerate(P):
    lo_, up_ = low[i], up[i]
    two = np.isfinite(lo_) and np.isfinite(up_) and up_ - lo_ > 300
    d1 = layer_delta(i, D_MIN, (lo_ if two else up_) - 100)
    d2 = layer_delta(i, lo_ + 100, up_ - 100) if two else (np.nan, np.nan, 0)
    d3 = layer_delta(i, up_ + 200, up_ + 700)
    h = p["t"].hour
    part = ("morning 07-11" if 7 <= h < 11 else "midday 11-16" if 11 <= h < 16
            else "evening 16-20" if 16 <= h < 20 else "night 20-07")
    rows.append(dict(day=p["day"], time=p["t"], part=part, mpl=mpl[i], ref=bool(ref[i]), lower=lo_, upper=up_,
                     two_layer=two, d1=d1[0], e1=d1[1], d2=d2[0], e2=d2[1], d3=d3[0], e3=d3[1]))
T = pd.DataFrame(rows)
T.to_csv(H / "results" / "two_top.csv", index=False, encoding="utf-8-sig")

order = ["morning 07-11", "midday 11-16", "evening 16-20", "night 20-07"]
print("== how often two layers (tops > 300 m apart), and which top the MPL PBL is closer to (usable reference)")
for part in order:
    g = T[T.part == part]
    r = g[g.ref & g.two_layer]
    closer_low = (np.abs(r.lower - r.mpl) < np.abs(r.upper - r.mpl)).mean() * 100 if len(r) else np.nan
    print(f"  {part:14s} profiles {len(g):3d} · two layers {g.two_layer.mean() * 100:3.0f} % · "
          f"with MPL ref {len(r):3d}: MPL closer to LOWER {closer_low:3.0f} % · "
          f"median |Δ| lower {np.median(np.abs(r.lower - r.mpl)) if len(r) else np.nan:5.0f} m / "
          f"upper {np.median(np.abs(r.upper - r.mpl)) if len(r) else np.nan:5.0f} m")

print("\n== delta_v of each layer (two-layer profiles, both layers measured)")
for part in order:
    g = T[(T.part == part) & T.two_layer & T.d1.notna() & T.d2.notna()]
    if not len(g):
        print(f"  {part:14s} none"); continue
    diff = g.d1 - g.d2
    sig = np.abs(diff) > 2 * np.sqrt(g.e1 ** 2 + g.e2 ** 2)
    print(f"  {part:14s} n {len(g):3d} · δ layer1 {g.d1.median():.4f} · layer2 {g.d2.median():.4f} · "
          f"free trop {g.d3.median():.4f} · layer1/layer2 {np.median(g.d1 / g.d2):.2f} · "
          f"differ by > 2σ in {sig.mean() * 100:3.0f} % (median |Δδ| {np.median(np.abs(diff)):.4f})")
one = T[~T.two_layer & T.d1.notna() & T.d3.notna()]
print(f"\n== one-layer profiles: δ layer {one.d1.median():.4f} vs free troposphere {one.d3.median():.4f} (n {len(one)})")
print("\nthe absolute delta is ~3.3x below the MPL's; ratios between layers are not affected by that gain error")
