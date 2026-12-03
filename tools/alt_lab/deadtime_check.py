"""Does the photon dead time change with the 532 nm 0.2 nm filter (2026-12-01 18:30 local)?

Per raw Licel file and channel, fit the non-paralysable model on the raw (uncorrected) rates:
    N = S / (1 + S tau),  S = G * A   ->   1/N = (1/G) * (1/A) + tau
N = photon rate (MHz), A = analog (mV), both minus the pre-trigger mean at night. By day the total rate
counts (the sun's light is counted too), so N is the total photon rate and A the analog minus the dark
offset (median night pre-trigger analog of the same group). Bins 300 m - 8 km, N 20-150 MHz, A < 400 mV,
no overflow. Intercept = tau (us -> ns), slope = 1/G; r2 of that line (a cloud's analog overload tail bends it).
In use: nrb_engine DEAD_TIME_NS_PAR 4.7, DEAD_TIME_NS_PERP 5.0 (measured Sep 2026, 4.5-5.0 ns).
Usage: python deadtime_check.py [YYYY-MM-DD ...]   (default: filter_background.DAYS)
Writes results/deadtime_check.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).parent
sys.path.insert(0, str(H))
import filter_background as fb  # noqa: E402

lbr = fb.lbr


def fit_file(path: Path):
    rf = lbr.parse_raw_file(path)
    arr = lbr.raw_file_to_array(rf)
    dr = rf.datasets[0].binwidth_m
    pre = int(round(3840.0 / dr))
    idx = np.arange(arr.shape[0])
    r = dr * (idx - pre + 1)
    ptg = (idx >= 50) & (idx < pre - 50)
    rng = (r >= 300) & (r <= 8000) & (arr[:, 8] == 0)
    t = fb.file_time(rf)
    out = {"file": path.name, "t": t}
    for ch, c0 in (("par", 0), ("perp", 4)):
        an, ph = arr[:, c0], arr[:, c0 + 2]
        out[f"ptg_an_{ch}"] = float(np.mean(an[ptg]))
        out[f"ptg_ph_{ch}"] = float(np.mean(ph[ptg]))
        out[f"_an_{ch}"], out[f"_ph_{ch}"], out[f"_rng"] = an, ph, rng
    return out


def tau_fit(N, A):
    m = np.isfinite(N) & np.isfinite(A) & (N >= 20) & (N <= 150) & (A > 0) & (A < 400)
    if m.sum() < 30 or np.ptp(N[m]) < 30:
        return np.nan, np.nan, int(m.sum())
    x, y = 1.0 / A[m], 1.0 / N[m]
    slope, icpt = np.polyfit(x, y, 1)
    res = y - (slope * x + icpt)
    tau_fit.r2 = 1.0 - float(np.sum(res ** 2) / np.sum((y - y.mean()) ** 2))
    return icpt * 1000.0, 1.0 / slope, int(m.sum())


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    days = [a for a in sys.argv[1:] if not a.startswith("--")] or fb.DAYS
    files = []
    for day in days:
        raw = fb.month_folder(day)
        fs = sorted(p for p in raw.glob("a*") if p.is_file()) if raw.exists() else []
        if day >= "2026-12-02":
            have = {p.name for p in fs}
            fs += sorted(p for p in fb.INBOX.glob(f"a26C{day[-2:]}*") if p.name not in have)
        files += fs
    recs = []
    for p in files:
        try:
            recs.append(fit_file(p))
        except Exception as e:
            print("skip", p.name, e)
    recs = [x for x in recs if pd.notna(x["t"])]
    for x in recs:
        h = x["t"].hour + x["t"].minute / 60
        x["after"] = x["t"] >= fb.FILTER_AT
        x["period"] = "day" if 9 <= h < 16 else ("night" if (h >= 20 or h < 5) else "twilight")
    dark = {}
    for after in (False, True):
        for ch in ("par", "perp"):
            v = [x[f"ptg_an_{ch}"] for x in recs if x["after"] == after and x["period"] == "night"]
            dark[(after, ch)] = float(np.median(v)) if v else np.nan
    rows = []
    for x in recs:
        row = {"file": x["file"], "t": x["t"], "after": x["after"], "period": x["period"]}
        for ch in ("par", "perp"):
            an, ph, rng = x[f"_an_{ch}"], x[f"_ph_{ch}"], x["_rng"]
            if x["period"] == "night":
                N, A = ph - x[f"ptg_ph_{ch}"], an - x[f"ptg_an_{ch}"]
            else:
                N, A = ph.copy(), an - dark[(x["after"], ch)]
            tau_fit.r2 = np.nan
            tau, G, n = tau_fit(np.where(rng, N, np.nan), np.where(rng, A, np.nan))
            row.update({f"tau_{ch}": tau, f"G_{ch}": G, f"n_{ch}": n, f"r2_{ch}": tau_fit.r2, f"bg_{ch}": x[f"ptg_ph_{ch}"]})
        rows.append(row)
    D = pd.DataFrame(rows)
    D.to_csv(H / "results" / "deadtime_check.csv", index=False, encoding="utf-8-sig")
    print("dark offset (night pre-trigger analog, mV):", {f"{'after' if k[0] else 'before'} {k[1]}": round(v, 3)
                                                         for k, v in dark.items()})
    g = D.groupby(["period", "after"])
    T = pd.DataFrame({
        "files": g.size(),
        "tau_par med": g.tau_par.median().round(2), "IQR par": g.tau_par.apply(lambda s: f"{s.quantile(.25):.2f}-{s.quantile(.75):.2f}"),
        "n par": g.tau_par.count(),
        "tau_perp med": g.tau_perp.median().round(2), "IQR perp": g.tau_perp.apply(lambda s: f"{s.quantile(.25):.2f}-{s.quantile(.75):.2f}"),
        "n perp": g.tau_perp.count(),
        "G_par": g.G_par.median().round(1), "G_perp": g.G_perp.median().round(1),
        "bg_par MHz": g.bg_par.median().round(1), "bg_perp MHz": g.bg_perp.median().round(1)})
    print(T.to_string())


if __name__ == "__main__":
    main()
