"""Offline ALT test bench: re-run the unguided ALT detection on every cached November profile
with different settings, and score each against the Mini-MPL PBL (no low cloud).
Uses the repo's own pbl_engine / layer_classifier functions; nothing is written to the repo."""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).parent
C = H / "cache"
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import layer_classifier as lc  # noqa: E402
import pbl_engine as pe  # noqa: E402

RMAX = 4000.0


# ------------------------------------------------------------------ load
def load():
    profs = []
    for f in sorted(C.glob("2026-11-*.npz")):
        day = f.stem
        z = np.load(f)
        r, Y, S = z["r"], z["Y"], z["S"]
        t = pd.to_datetime(z["t"])
        a = pd.read_csv(C / f"{day}_alt.csv", parse_dates=["Time"])
        mp = C / f"{day}_mpl.csv"
        m = pd.read_csv(mp, parse_dates=["Time"]) if mp.exists() else pd.DataFrame(columns=["Time"])
        for j, tt in enumerate(t):
            row = a.iloc[(a["Time"] - tt).abs().argmin()] if len(a) else None
            w = m[(m["Time"] >= tt - pd.Timedelta("10min")) & (m["Time"] <= tt + pd.Timedelta("5min"))]
            pbl = pd.to_numeric(w.get("PBL from MPL (m)", pd.Series(dtype=float)), errors="coerce")
            cb = pd.to_numeric(w.get("Cloud1 base (m)", pd.Series(dtype=float)), errors="coerce")
            profs.append(dict(day=day, t=tt, j=j, y=Y[:, j], snr=S[:, j], r=r,
                              mpl=float(pbl.median()) if pbl.notna().any() else np.nan,
                              mpl_spread=float(pbl.max() - pbl.min()) if pbl.notna().sum() > 1 else np.nan,
                              lowcloud=bool((cb < 3000).any()),
                              cur_profile=float(row["ALT_profile_m"]) if row is not None else np.nan,
                              cur_reported=float(row["ALT_TR40_m"]) if row is not None else np.nan))
    return profs


# ------------------------------------------------------------------ pieces
def search_window(p, rmin, snr_cap=True, cloud_cap=True):
    r, y = p["r"], p["y"]
    lo, hi = float(rmin), RMAX
    if snr_cap and np.isfinite(p["snr"]).any():
        top = pe.snr_trusted_top_m(r, p["snr"], 3.0)
        if np.isfinite(top) and top > lo:
            hi = min(hi, top)
    if cloud_cap:
        for c in lc.detect_clouds(r, y, None, max_range_m=hi):
            if c["base_m"] > lo:
                hi = min(hi, c["base_m"] - lc.CLOUD_MARGIN_M)
                break
    return lo, hi


def haar(p, fc, tol):
    prep = pe.prepare_profile_for_fft(p["r"], p["y"])
    if prep["status"] != "ok" or int(prep["analysis_bins_used"]) < 8:
        return None, None
    ru, yu = np.asarray(prep["r_use"], float), np.asarray(prep["y_use"], float)
    dr = float(np.nanmedian(np.diff(ru)))
    yd = pe.fft_lowpass_fixed_fc(yu, dr=dr, fc=fc, order=pe.FFT_ORDER, pad_frac=pe.FFT_PAD_FRAC)
    return ru, pe.hwct_haar_step_right_minus_left(yd, int(max(1, round(tol / dr))))


def daytime(t):
    return 9 <= t.hour < 18


def run(profs, cfg, cache):
    """cfg: fc, tol, rmin, ml, rule, cont. Returns ALT per profile (same order)."""
    out = np.full(len(profs), np.nan)
    prev, prev_day = np.nan, None
    for i, p in enumerate(profs):
        if p["day"] != prev_day:
            prev, prev_day = np.nan, p["day"]
        kw = (i, cfg["rmin"])
        if kw not in cache["win"]:
            cache["win"][kw] = search_window(p, cfg["rmin"])
        lo, hi = cache["win"][kw]
        kh = (i, cfg["fc"], cfg["tol"])
        if kh not in cache["W"]:
            cache["W"][kh] = haar(p, cfg["fc"], cfg["tol"])
        ru, W = cache["W"][kh]
        if ru is None or not hi > lo:
            continue
        cands = pe.falling_edges(W, ru, lo, hi, multilayer_limit=cfg["ml"])
        if not cands:
            continue
        rule = cfg["rule"]
        if rule == "strongest":
            h = min(cands, key=lambda z: z[1])[0]
        elif rule == "continuity":
            h = pe.pick_edge(cands, prev, cfg["cont"])
        elif rule == "highest_day":          # by day the top of the mixed layer = highest qualifying edge
            h = (max(c[0] for c in cands) if daytime(p["t"])
                 else pe.pick_edge(cands, prev, cfg["cont"]))
        elif rule == "highest":
            h = max(c[0] for c in cands)
        elif rule == "highest_cont":         # highest edge, but stay near the previous one if it is still a candidate
            near = [c for c in cands if np.isfinite(prev) and abs(c[0] - prev) <= 300]
            h = max(c[0] for c in (near or cands))
        else:
            raise ValueError(rule)
        out[i] = h
        prev = h
    return out


def score(profs, alt, mask):
    ref = np.array([p["mpl"] for p in profs])
    d = alt - ref
    ok = mask & np.isfinite(d)
    hrs = np.array([p["t"].hour for p in profs])
    res = {}
    for name, m in (("all", ok), ("day", ok & (hrs >= 10) & (hrs < 17)),
                    ("night", ok & ((hrs >= 19) | (hrs < 7)))):
        dd = d[m]
        res[name] = dict(n=int(m.sum()), bias=float(np.median(dd)) if len(dd) else np.nan,
                         mad=float(np.median(np.abs(dd))) if len(dd) else np.nan,
                         w400=float((np.abs(dd) <= 400).mean() * 100) if len(dd) else np.nan)
    # temporal steadiness: median jump between consecutive profiles of a day (30 min apart)
    jumps = [abs(alt[i] - alt[i - 1]) for i in range(1, len(profs))
             if profs[i]["day"] == profs[i - 1]["day"] and np.isfinite(alt[i]) and np.isfinite(alt[i - 1])
             and (profs[i]["t"] - profs[i - 1]["t"]) <= pd.Timedelta("35min")]
    res["jump"] = float(np.median(jumps)) if jumps else np.nan
    res["found"] = float(np.isfinite(alt[mask]).mean() * 100) if mask.any() else np.nan
    return res


if __name__ == "__main__":
    profs = load()
    print("profiles", len(profs), "days", len({p["day"] for p in profs}))
    # a usable reference: no low cloud, the MPL's own PBL steady over the acquisition (spread
    # <= 500 m) and not stuck at the ends of its range (it piles up at 3.9-4.0 km = its limit)
    ref_ok = np.array([np.isfinite(p["mpl"]) and not p["lowcloud"] and 300 <= p["mpl"] <= 3700
                       and not (np.isfinite(p["mpl_spread"]) and p["mpl_spread"] > 500) for p in profs])
    train = ref_ok & np.array([p["day"] <= "2026-11-14" for p in profs])
    test = ref_ok & np.array([p["day"] >= "2026-11-16" for p in profs])
    print("reference profiles: train", int(train.sum()), "test", int(test.sum()))
    cache = {"win": {}, "W": {}}

    rows = []
    cur = np.array([p["cur_profile"] for p in profs])
    for nm, m in (("train", train), ("test", test)):
        s = score(profs, cur, m)
        rows.append(dict(cfg="CURRENT unguided (from workbooks)", set=nm, **{f"{k}_{a}": v for k, d in s.items()
                    if isinstance(d, dict) for a, v in d.items()}, jump=s["jump"], found=s["found"]))
    grid = []
    for fc, tol, rmin, ml in itertools.product([0.005, 0.0075, 0.010, 0.015], [150, 250, 400],
                                               [300], [0.3, 0.5, 0.7]):
        for rule, cont in (("strongest", 0), ("continuity", 1.0), ("highest_day", 1.0), ("highest", 0),
                           ("highest_cont", 0)):
            grid.append(dict(fc=fc, tol=tol, rmin=rmin, ml=ml, rule=rule, cont=cont))
    named = {"engine dual-profile (fc .015, 250 m, 0 m, strongest)": dict(fc=0.015, tol=250, rmin=0, ml=1.0, rule="strongest", cont=0),
             "engine auto_no_mpl (fc .010, 90 m, 300 m, cont 1)": dict(fc=0.010, tol=90, rmin=300, ml=0.3, rule="continuity", cont=1.0)}
    for k, cfg in list(named.items()) + [(None, g) for g in grid]:
        alt = run(profs, cfg, cache)
        label = k or f"fc {cfg['fc']} tol {cfg['tol']} rmin {cfg['rmin']} ml {cfg['ml']} {cfg['rule']} {cfg['cont']}"
        for nm, m in (("train", train), ("test", test)):
            s = score(profs, alt, m)
            rows.append(dict(cfg=label, set=nm, **{f"{kk}_{a}": v for kk, d in s.items() if isinstance(d, dict)
                                                    for a, v in d.items()}, jump=s["jump"], found=s["found"], **cfg))
    R = pd.DataFrame(rows)
    R.to_csv(H / "results" / "alt_lab_results.csv", index=False, encoding="utf-8-sig")
    tr = R[R.set == "train"].set_index("cfg")
    te = R[R.set == "test"].set_index("cfg")
    J = tr[["all_mad", "all_w400", "day_mad", "night_mad", "all_bias", "jump", "found"]].join(
        te[["all_mad", "all_w400", "day_mad", "night_mad", "all_bias"]], rsuffix="_test")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 70)
    print(J.loc[["CURRENT unguided (from workbooks)"] + list(named)].round(0).to_string())
    print("\n--- best 15 by TRAIN median |d| (all) ---")
    print(J.sort_values("all_mad").head(15).round(0).to_string())
