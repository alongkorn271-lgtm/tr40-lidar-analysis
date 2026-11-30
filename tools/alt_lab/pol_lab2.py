"""Fairer tries for ⊥ and δ: heavier smoothing, and a search start above the near-range artefact."""
import contextlib, io, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
with contextlib.redirect_stdout(io.StringIO()):
    import pol_lab as Q
L, pe, profs = Q.L, Q.pe, Q.profs
mpl = np.array([p["mpl"] for p in profs])
print("loaded", len(profs), flush=True)

win = {rmin: [L.search_window(p, rmin) for p in profs] for rmin in (300, 500)}
topx = [pe.snr_trusted_top_m(p["r"], p["snr_cross"], 3.0) for p in profs]
print("windows done", flush=True)

rows = []
for src in ("y", "cross", "delta"):
    for fc, tol in ((0.010, 250), (0.005, 400), (0.0035, 500)):
        H = [Q.haar_y(p["r"], p[src], fc, tol) for p in profs]
        for rmin in (300, 500):
            for rule in ("highest", "strongest"):
                alt = np.full(len(profs), np.nan)
                for i in range(len(profs)):
                    lo, hi = win[rmin][i]
                    if src != "y" and np.isfinite(topx[i]):
                        hi = min(hi, topx[i])
                    ru, W = H[i]
                    if ru is None or not hi > lo:
                        continue
                    c = pe.falling_edges(W, ru, lo, hi, 0.7)
                    if c:
                        alt[i] = max(z[0] for z in c) if rule == "highest" else min(c, key=lambda z: z[1])[0]
                row = dict(src={"y": "∥", "cross": "⊥", "delta": "δ"}[src], fc=fc, tol=tol, rmin=rmin, rule=rule)
                for nm, msk in (("1-14", Q.train), ("16-23", Q.test)):
                    for part, pm in (("all", msk), ("day", msk & Q.day_), ("night", msk & Q.night)):
                        d = (alt - mpl)[pm]; d = d[np.isfinite(d)]
                        row[f"{nm} {part}"] = round(float(np.median(np.abs(d)))) if len(d) else None
                    row[f"{nm} bias"] = round(float(np.nanmedian((alt - mpl)[msk])))
                rows.append(row)
        print(src, fc, "done", flush=True)
R = pd.DataFrame(rows)
R.to_csv(Path(__file__).parent / "pol_lab2_results.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
print(R.sort_values(["src", "1-14 all"]).groupby("src", sort=False).head(4).to_string(index=False))
