"""∥ only: how far does heavier smoothing keep helping? fc down to 0.0015, Haar up to 1000 m."""
import itertools, sys
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).parent
sys.path.insert(0, str(H))
import alt_lab as L  # noqa: E402

profs = L.load()
ref_ok = np.array([np.isfinite(p["mpl"]) and not p["lowcloud"] and 300 <= p["mpl"] <= 3700
                   and not (np.isfinite(p["mpl_spread"]) and p["mpl_spread"] > 500) for p in profs])
train = ref_ok & np.array([p["day"] <= "2026-11-14" for p in profs])
test = ref_ok & np.array([p["day"] >= "2026-11-16" for p in profs])
cache = {"win": {}, "W": {}}
rows = []
cfgs = [(0.010, 250), (0.005, 400)] + list(itertools.product([0.0035, 0.0025, 0.002, 0.0015], [500, 600, 750, 1000]))
for (fc, tol), ml, rule in itertools.product(cfgs, [0.5, 0.7], ["highest", "strongest"]):
    alt = L.run(profs, dict(fc=fc, tol=tol, rmin=300, ml=ml, rule=rule, cont=0), cache)
    row = dict(fc=fc, tol=tol, ml=ml, rule=rule)
    for nm, m in (("1-14", train), ("16-23", test)):
        s = L.score(profs, alt, m)
        row |= {f"{nm} all": s["all"]["mad"], f"{nm} day": s["day"]["mad"], f"{nm} night": s["night"]["mad"],
                f"{nm} w400": s["all"]["w400"], f"{nm} bias": s["all"]["bias"], f"{nm} found": s["found"]}
    row["jump"] = L.score(profs, alt, ref_ok)["jump"]
    rows.append(row)
    print(fc, tol, ml, rule, round(row["1-14 all"]), round(row["16-23 all"]), flush=True)
R = pd.DataFrame(rows)
R.to_csv(H / "results" / "par_lab3_results.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
print("\n--- best 12 by 1-14 Nov (tuning set) ---")
print(R.sort_values("1-14 all").head(12).round(0).to_string(index=False))
print("\n--- highest rule, ml 0.7, by smoothing ---")
print(R[(R.rule == "highest") & (R.ml == 0.7)].round(0).to_string(index=False))
