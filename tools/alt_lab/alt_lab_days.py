"""Per-day day/night bias of the current unguided ALT vs a candidate rule, against MPL PBL."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).parent
sys.path.insert(0, str(H))
import alt_lab as L  # noqa: E402

profs = L.load()
cache = {"win": {}, "W": {}}
cand = dict(fc=0.010, tol=250, rmin=300, ml=0.6, rule="highest", cont=0)
alt_new = L.run(profs, cand, cache)
alt_cur = np.array([p["cur_profile"] for p in profs])
rows = []
for i, p in enumerate(profs):
    rows.append(dict(day=p["day"], t=p["t"], mpl=p["mpl"], spread=p["mpl_spread"], lowcloud=p["lowcloud"],
                     cur=alt_cur[i], new=alt_new[i], reported=p["cur_reported"]))
T = pd.DataFrame(rows)
T.to_csv(H / "results" / "alt_lab_profiles.csv", index=False, encoding="utf-8-sig")
T = T[T.mpl.notna() & ~T.lowcloud & ~(T.spread > 1000)]
T["part"] = np.where((T.t.dt.hour >= 10) & (T.t.dt.hour < 17), "day",
                     np.where((T.t.dt.hour >= 19) | (T.t.dt.hour < 7), "night", "trans"))
T["d_cur"], T["d_new"] = T.cur - T.mpl, T.new - T.mpl
g = T.groupby(["day", "part"]).agg(n=("mpl", "size"), mpl=("mpl", "median"), cur=("cur", "median"),
                                   new=("new", "median"), d_cur=("d_cur", "median"), d_new=("d_new", "median"))
pd.set_option("display.width", 200)
print(g.round(0).to_string())
