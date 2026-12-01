"""Aerosol top from the typing (R_att threshold / class map) instead of the Haar edge, scored against the
Mini-MPL PBL like the rest of the bench (usable reference, tune 1-14 Nov, check 16-23 Nov).

Reads (read-only) the re-run November NRB workbooks (sheets R_att, Aerosol_class) and ALT workbooks
(ALT_upper_m, ALT_lower_m, PBL_m, RL_top_m) from the team folder; the profile times, the MPL reference and
the search window (SNR >= 3 cap + cloud cap, 300-4000 m) come from alt_lab.

Methods (R = R_att on the Mini-MPL scale, smoothed by a running median over SMOOTH_M):
  thr_ground  first height >= 300 m where R < thr for at least RUN_BELOW_M (top of the ground-attached layer)
  thr_highest highest height in the window with R >= thr over at least RUN_ABOVE_M (catches elevated layers)
  cls_ground / cls_highest  same on the class map: aerosol share = classes 1-4 / (classes 0-4) over SMOOTH_M >= 0.5
  hybrid      gradient upper top, replaced by thr_highest when that sits > HYB_JUMP_M higher
Writes results/type_top.csv and results/type_top.log.
"""
import json
import sys
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

H = Path(__file__).parent
sys.path.insert(0, str(H))
import alt_lab as al  # noqa: E402

ROOT = Path(json.load(open(al.REPO / "auto_config.local.json", encoding="utf-8"))["root"]) / "November-2026"
OUT = H / "results"
SMOOTH_M, RUN_BELOW_M, RUN_ABOVE_M, HYB_JUMP_M = 105.0, 200.0, 150.0, 500.0
THRS = (1.1, 1.2, 1.3, 1.5, 2.0)


def sheet(wb, name):
    it = wb[name].iter_rows(values_only=True)
    hdr = next(it)
    rows = [r for r in it if isinstance(r[0], (int, float))]
    r = np.array([x[0] for x in rows], float)
    m = np.array([[v if isinstance(v, (int, float)) else np.nan for v in x[1:]] for x in rows], float)
    return r, pd.to_datetime(list(hdr[1:])), m


def alt_sheet(path):
    wb = openpyxl.load_workbook(path, read_only=True)
    it = wb["ALT_results"].iter_rows(values_only=True)
    hdr = list(next(it))
    df = pd.DataFrame(list(it), columns=hdr)
    df["Time"] = pd.to_datetime(df["Time"])
    return df


def runs(mask):
    """(start, stop) index pairs of True runs."""
    m = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def smooth(y, nbin):
    return pd.Series(y).rolling(nbin, center=True, min_periods=max(3, nbin // 3)).median().to_numpy()


def top_ground(r, above, lo, hi, run_below_bins):
    """First height >= lo where 'above' is False for run_below_bins in a row (NaN counts as not above)."""
    sel = np.where((r >= lo) & (r <= hi))[0]
    if sel.size == 0 or not above[sel[0]]:
        return np.nan
    for a, b in runs(~above[sel]):
        if b - a >= run_below_bins:
            return float(r[sel[a]])
    return np.nan


def top_highest(r, above, lo, hi, run_above_bins):
    sel = np.where((r >= lo) & (r <= hi))[0]
    best = np.nan
    for a, b in runs(above[sel]):
        if b - a >= run_above_bins:
            best = float(r[sel[b - 1]])
    return best


def main():
    profs = al.load()
    ref_ok = np.array([np.isfinite(p["mpl"]) and not p["lowcloud"] and 300 <= p["mpl"] <= 3700
                       and not (np.isfinite(p["mpl_spread"]) and p["mpl_spread"] > 500) for p in profs])
    train = ref_ok & np.array([p["day"] <= "2026-11-14" for p in profs])
    test = ref_ok & np.array([p["day"] >= "2026-11-16" for p in profs])

    methods = {}
    add = lambda k, i, v: methods.setdefault(k, np.full(len(profs), np.nan)).__setitem__(i, v)
    cache_day = {}
    for i, p in enumerate(profs):
        day = p["day"]
        if day not in cache_day:
            nrb = ROOT / day / "out" / f"NRB-{day}.xlsx"
            alt = ROOT / day / "out" / f"ALT-{day}.xlsx"
            if not (nrb.exists() and alt.exists()):
                cache_day[day] = None
            else:
                wb = openpyxl.load_workbook(nrb, read_only=True)
                cache_day[day] = (sheet(wb, "R_att"), sheet(wb, "Aerosol_class"), alt_sheet(alt))
        d = cache_day[day]
        if d is None:
            continue
        (r, tR, R), (_, tC, C), A = d
        j = int(np.argmin(np.abs(tR - p["t"])))
        if abs((tR[j] - p["t"]).total_seconds()) > 120:
            continue
        lo, hi = al.search_window(p, 300.0)
        dr = float(np.nanmedian(np.diff(r)))
        nb = int(round(SMOOTH_M / dr))
        rs = smooth(R[:, j], nb)
        cls = C[:, j]
        aer = np.isin(cls, (1, 2, 3, 4)).astype(float)
        known = np.isin(cls, (0, 1, 2, 3, 4)).astype(float)
        share = (pd.Series(aer).rolling(nb, center=True, min_periods=1).sum()
                 / pd.Series(known).rolling(nb, center=True, min_periods=1).sum().replace(0, np.nan)).to_numpy()
        a = A.iloc[int(np.argmin(np.abs(A["Time"] - p["t"])))]
        up = pd.to_numeric(a.get("ALT_upper_m"), errors="coerce")
        lw = pd.to_numeric(a.get("ALT_lower_m"), errors="coerce")
        rl, pb = pd.to_numeric(a.get("RL_top_m"), errors="coerce"), pd.to_numeric(a.get("PBL_m"), errors="coerce")
        add("gradient upper (engine now)", i, up)
        add("gradient lower (engine now)", i, lw)
        add("S5 top (RL_top or PBL)", i, rl if np.isfinite(rl) else pb)
        add("current unguided ALT_profile", i, p["cur_profile"])
        if not hi > lo:
            continue
        rb, ra = int(round(RUN_BELOW_M / dr)), int(round(RUN_ABOVE_M / dr))
        for thr in THRS:
            above = np.nan_to_num(rs, nan=-np.inf) >= thr
            add(f"thr_ground R>={thr}", i, top_ground(r, above, lo, hi, rb))
            th = top_highest(r, above, lo, hi, ra)
            add(f"thr_highest R>={thr}", i, th)
            if np.isfinite(up):
                add(f"hybrid upper/thr_highest {thr}", i, th if np.isfinite(th) and th > up + HYB_JUMP_M else up)
        above_c = np.nan_to_num(share, nan=-1) >= 0.5
        add("cls_ground (share>=0.5)", i, top_ground(r, above_c, lo, hi, rb))
        add("cls_highest (share>=0.5)", i, top_highest(r, above_c, lo, hi, ra))

    ref = np.array([p["mpl"] for p in profs])
    allmpl = ref[np.isfinite(ref)]
    lines = [f"profiles {len(profs)}; usable reference train {int(train.sum())} test {int(test.sum())}",
             f"all MPL values: > 2.5 km {np.mean(allmpl > 2500) * 100:.0f} %, of which >= 3.7 km (MPL search limit) "
             f"{np.mean(allmpl >= 3700) * 100:.0f} %; usable reference 2.5-3.7 km: {int((ref_ok & (ref > 2500)).sum())}"]
    rows = []
    for k, alt in methods.items():
        st, ss = al.score(profs, alt, train), al.score(profs, alt, test)
        hi_m = ref_ok & (ref > 2500)
        d_hi = alt[hi_m] - ref[hi_m]
        d_hi = d_hi[np.isfinite(d_hi)]
        rows.append(dict(method=k, train_mad=st["all"]["mad"], test_mad=ss["all"]["mad"], test_bias=ss["all"]["bias"],
                         test_w400=ss["all"]["w400"], test_day_mad=ss["day"]["mad"], test_night_mad=ss["night"]["mad"],
                         found_test=ss["found"], jump=ss["jump"],
                         hi_n=len(d_hi), hi_mad=float(np.median(np.abs(d_hi))) if len(d_hi) else np.nan))
    R = pd.DataFrame(rows).sort_values("test_mad")
    OUT.mkdir(exist_ok=True)
    R.to_csv(OUT / "type_top.csv", index=False, encoding="utf-8-sig")
    txt = "\n".join(lines) + "\n" + R.round(0).to_string(index=False)
    (OUT / "type_top.log").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
