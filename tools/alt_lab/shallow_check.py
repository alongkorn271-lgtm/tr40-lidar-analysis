"""Shallow layers: does the height-adaptive Haar window (adapt_lab.PROPOSED) still find aerosol
layers below ~1 km, where a wide fixed window is blind? Compares fixed 250 m, the proposed
adaptive window and fixed 1000 m on (a) MPL-referenced shallow profiles, (b) 16 Nov morning,
(c) profiles where 250 m reports a shallow layer and the adaptive window does not."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).parent
sys.path.insert(0, str(H))
import adapt_lab as A  # noqa: E402  (loads the cache, windows and smoothed profiles)

CFG = {"fixed 250": (0.010, 0, 250, 250, True, 0.7, "highest", False),
       "adaptive": A.PROPOSED,
       "fixed 1000": (0.005, 0, 1000, 1000, True, 0.7, "highest", False)}
alt = {k: A.run(*v) for k, v in CFG.items()}
P, mpl, ref = A.profs, A.mpl, A.ref
t = pd.to_datetime([p["t"] for p in P])
low = np.array([p["lowcloud"] for p in P])
spread = np.array([p["mpl_spread"] for p in P])
T = pd.DataFrame({"day": [p["day"] for p in P], "time": t.strftime("%H:%M"), "MPL": mpl, "ref": ref,
                  **{k: v for k, v in alt.items()}})


def summary(mask, name):
    print(f"\n== {name}: {int(mask.sum())} profiles")
    for k, v in alt.items():
        m = mask & np.isfinite(v)
        d = v[m] - mpl[m]
        print(f"   {k:10s} answered {int(m.sum()):3d}/{int(mask.sum())} · median |Δ| "
              f"{np.median(np.abs(d)) if d.size else np.nan:5.0f} m · median bias {np.median(d) if d.size else np.nan:+5.0f} m · "
              f"within ±300 m {np.mean(np.abs(d) <= 300) * 100 if d.size else np.nan:3.0f} %")


strict = ref & (mpl < 1100)
relaxed = np.isfinite(mpl) & ~low & (mpl >= 300) & (mpl < 1100) & ~(spread > 800)
summary(strict, "(a) usable MPL reference with MPL PBL < 1.1 km (same filter as the scores)")
summary(relaxed, "(a') relaxed: MPL 0.3-1.1 km, no low cloud, MPL spread <= 800 m")
pd.set_option("display.width", 200)
print(T[relaxed].round(0).to_string(index=False))

morning = (T.day == "2026-11-16") & (t.hour >= 8) & (t.hour < 12)
print("\n== (b) 16 Nov 08-12 (MPL ~0.9-1.0 km, steady)")
print(T[morning].round(0).to_string(index=False))

dis = np.isfinite(alt["fixed 250"]) & (alt["fixed 250"] < 800) & ~(alt["adaptive"] < 1000)
print(f"\n== (c) 250 m says < 800 m but the adaptive window says >= 1 km (or nothing): {int(dis.sum())} of "
      f"{int((alt['fixed 250'] < 800).sum())} shallow 250 m answers")
print(T[dis].round(0).to_string(index=False))

print("\nshare of answers below 800 m:", {k: f"{np.mean(v[np.isfinite(v)] < 800) * 100:.1f} %" for k, v in alt.items()})
T.to_csv(H / "results" / "shallow_check.csv", index=False, encoding="utf-8-sig")
