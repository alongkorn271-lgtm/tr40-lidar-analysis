"""After the 532 nm 0.2 nm filter (2026-12-01 18:30 local): do the TR40 calibrations still hold, and what did we gain?

Before = November 2026 + 1 Dec before 18:30; after = 1 Dec 18:30 on (Auto run outputs, same settings).
  K       delta_MPL / delta_TR40 at night (20-05 h), 100-m layers 0.5-2.5 km, cross SNR >= 3, MPL within +/-15 min
          and no MPL cloud below 4 km (delta_cal.py rules; TR40 raw delta_v, MPL fill removed). 3.36 = the value
          the typing uses (Nov 2026, pre-filter).
  reach   per profile, the first 150-m block above 0.5 km whose median SNR falls below 3 (NRB SNR_co / SNR_cross;
          6 km = the cache top, i.e. "at least 6 km").
  glue    the analog -> photon gain per profile: slope of AnalogScaled vs Analog over 1-4 km (NRB workbook), so
          an offset does not matter. ~86 (parallel) / ~95 (perpendicular) before.
  ALT     share of ALT_conf "good" (ALT workbooks).
Needs cache_pol/<day>_pol.npz for the days (build_cache.py + build_pol_cache.py --month=December-2026).
Writes results/filter_check.csv (per profile) and prints the before/after table.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

H = Path(__file__).parent
REPO = H.parents[1]
sys.path.insert(0, str(H))
import delta_cal as dc  # noqa: E402

ROOT = Path(json.load(open(REPO / "auto_config.local.json", encoding="utf-8"))["root"])
FILTER_AT = pd.Timestamp("2026-12-01 18:30")
MAXROW = 1602


def reach(r, snr):
    edges = np.arange(500, 6001, 150)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (r >= a) & (r < b)
        if m.sum() and not np.nanmedian(snr[m]) >= 3:
            return float(a)
    return 6000.0


def day_books(day: str, kind: str):
    """The day's workbook of this kind, or one per setting block (-block<n>)."""
    out = ROOT / f"{pd.Timestamp(day):%B-%Y}" / day / "out"
    f = out / f"{kind}-{day}.xlsx"
    return [f] if f.exists() else sorted(out.glob(f"{kind}-{day}-block*.xlsx"))


def glue_slopes(day: str):
    out = {}
    for f in day_books(day, "NRB"):
        out.update(_glue_book(f))
    return out


def _glue_book(f: Path):
    wb = openpyxl.load_workbook(f, read_only=True, data_only=True)
    out = {}
    for ch in ("par", "perp"):
        if f"Analog_{ch}" not in wb.sheetnames:
            continue
        sh = {}
        for s in (f"Analog_{ch}", f"AnalogScaled_{ch}"):
            rows = wb[s].iter_rows(max_row=MAXROW, values_only=True)
            hdr = next(rows)
            d = np.array([[np.nan if v is None else v for v in r] for r in rows], dtype=float)
            sh[s] = ([pd.Timestamp(h) for h in hdr[1:]], d[:, 0], d[:, 1:])
        t, r, A = sh[f"Analog_{ch}"]
        _, _, S = sh[f"AnalogScaled_{ch}"]
        m = (r >= 1000) & (r <= 4000)
        for j, tt in enumerate(t):
            x, y = A[m, j], S[m, j]
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() > 50 and np.ptp(x[ok]) > 0:
                out.setdefault(tt, {})[f"glue_{ch}"] = float(np.polyfit(x[ok], y[ok], 1)[0])
    wb.close()
    return out


def alt_conf(day: str):
    out = {}
    for f in day_books(day, "ALT"):
        a = pd.read_excel(f, sheet_name="ALT_results")
        if "ALT_conf" in a:
            out.update({pd.Timestamp(t): (c, u) for t, c, u in zip(a.Time, a.ALT_conf, a.ALT_upper_m)})
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rows, pairs = [], []
    for f in sorted((H / "cache_pol").glob("*_pol.npz")):
        day = f.name[:10]
        z = np.load(f, allow_pickle=True)
        tt, r = pd.to_datetime(z["t"]), z["r"].astype(float)
        M = dc.mpl_day(ROOT, day)
        G = glue_slopes(day)
        A = alt_conf(day)
        for j, t0 in enumerate(tt):
            row = dict(day=day, t=t0, after=t0 >= FILTER_AT, hour=t0.hour + t0.minute / 60,
                       reach_co=reach(r, z["SNR_co"][:, j]), reach_cross=reach(r, z["SNR_cross"][:, j]))
            g = min(G, key=lambda x: abs(x - t0)) if G else None
            if g is not None and abs(g - t0) <= pd.Timedelta("2min"):
                row.update(G[g])
            a = min(A, key=lambda x: abs(x - t0)) if A else None
            if a is not None and abs(a - t0) <= pd.Timedelta("2min"):
                row["alt_conf"], row["alt_upper"] = A[a]
            rows.append(row)
            if M is None or not (t0.hour >= 20 or t0.hour < 5):
                continue
            tm, rm, dvm, sxm, basem = M
            sel = np.abs((tm - t0).total_seconds()) <= dc.MATCH_MIN * 60
            if sel.sum() < 2 or np.any(basem[sel] < 4.0):
                continue
            with np.errstate(invalid="ignore"):
                mm = np.nanmean(np.where(sxm[sel] >= 3, dvm[sel], np.nan), axis=0)
            lm = dc.layer_means(rm, mm, np.isfinite(mm))
            lt = dc.layer_means(r, z["Depol_delta_v"][:, j].astype(float), z["SNR_cross"][:, j] >= 3)
            for k in range(len(lm)):
                if np.isfinite(lm[k]) and np.isfinite(lt[k]) and lt[k] > 0:
                    pairs.append(dict(day=day, t=t0, after=t0 >= FILTER_AT, z_m=dc.LAYERS[k] + 50,
                                      d_mpl=lm[k], d_tr40=lt[k], K=lm[k] / lt[k]))
        print(day, len(tt), "profiles", flush=True)
    D = pd.DataFrame(rows)
    P = pd.DataFrame(pairs)
    D.to_csv(H / "results" / "filter_check.csv", index=False, encoding="utf-8-sig")
    P.to_csv(H / "results" / "filter_check_K_pairs.csv", index=False, encoding="utf-8-sig")
    D["period"] = np.select([(D.hour >= 9) & (D.hour < 16), (D.hour >= 20) | (D.hour < 5)], ["day 09-16", "night 20-05"],
                            "twilight")
    lab = {False: "before", True: "after"}
    print("\nK = δ_MPL / δ_TR40 (night, 0.5-2.5 km):")
    for after in (False, True):
        p = P[P.after == after]
        if len(p):
            hi = p[p.z_m >= 900]
            prof = hi.groupby("t").K.median()
            print(f"  {lab[after]}: pairs {len(p)} · profiles {prof.size} · K above 900 m median {hi.K.median():.2f} "
                  f"(per-profile IQR {prof.quantile(.25):.2f}-{prof.quantile(.75):.2f}) · δ_TR40 median {hi.d_tr40.median():.4f}"
                  f" · δ_MPL median {hi.d_mpl.median():.4f}")
            print("    by height:", " ".join(f"{z / 1000:.1f}:{v:.2f}" for z, v in p.groupby("z_m").K.median().items()
                                          if z in (550, 750, 950, 1250, 1550, 1950, 2350)))
    print("\nper period (median):")
    T = D.groupby(["period", "after"])[["reach_co", "reach_cross", "glue_par", "glue_perp"]].median().round(1)
    T["n"] = D.groupby(["period", "after"]).size()
    T["ALT good %"] = D.groupby(["period", "after"]).alt_conf.apply(lambda s: round((s == "good").sum() / max(s.notna().sum(), 1) * 100))
    print(T.to_string())


if __name__ == "__main__":
    main()
