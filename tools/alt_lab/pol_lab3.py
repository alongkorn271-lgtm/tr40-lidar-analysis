"""Re-test ⊥ / δ for the ALT after the perpendicular near-field tail was subtracted (A(R) file, Nov re-run),
next to the same tests on the data from before (cache_pol/pretail/). Uses the engine's current ∥ upper top
(height-adaptive Haar, continuous window) as the baseline; scored like alt_lab (usable MPL reference,
tune 1-14 Nov, check 16-23 Nov).

  cache_pol/pretail/<day>_pol.npz   NRB ∥/⊥, SNR, δ before the re-run (copied 2026-12-01)
  cache_pol/<day>_pol.npz           the same from the re-run (build_pol_cache.py --force)
Writes results/pol_lab3.csv and results/pol_lab3.log.
"""
import json
import sys
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

H = Path(__file__).parent
sys.path.insert(0, str(H))
import alt_lab as L  # noqa: E402

pe = L.pe
ROOT = Path(json.load(open(L.REPO / "auto_config.local.json", encoding="utf-8"))["root"]) / "November-2026"
SETS = {"before (pretail)": H / "cache_pol" / "pretail", "after (tail removed)": H / "cache_pol"}
ADAPT = dict(fc=0.005, k=0.5, amin=100.0, amax=750.0, ml=0.7)    # adapt_lab.PROPOSED = engine upper top
FIXED = dict(fc=0.005, tol=400.0, ml=0.7)                          # best fixed ⊥ setting in pol_lab2
CONF_M = 200.0

profs = L.load()
mpl = np.array([p["mpl"] for p in profs])
ref = np.array([np.isfinite(p["mpl"]) and not p["lowcloud"] and 300 <= p["mpl"] <= 3700
                and not (np.isfinite(p["mpl_spread"]) and p["mpl_spread"] > 500) for p in profs])
train = ref & np.array([p["day"] <= "2026-11-14" for p in profs])
test = ref & np.array([p["day"] >= "2026-11-16" for p in profs])
hrs = np.array([p["t"].hour for p in profs])
DAY, NIGHT = (hrs >= 10) & (hrs < 17), (hrs >= 19) | (hrs < 7)
WIN = [L.search_window(p, 300) for p in profs]


def smooth(r, y, fc):
    pr = pe.prepare_profile_for_fft(r, y)
    if pr["status"] != "ok" or int(pr["analysis_bins_used"]) < 8:
        return None
    ru, yu = np.asarray(pr["r_use"], float), np.asarray(pr["y_use"], float)
    dr = float(np.nanmedian(np.diff(ru)))
    return ru, pe.fft_lowpass_fixed_fc(yu, dr=dr, fc=fc, order=pe.FFT_ORDER, pad_frac=pe.FFT_PAD_FRAC), dr


def edges(r, y, lo, hi, kind, ml):
    """Falling-edge candidates (height, W) of y in [lo, hi]; kind 'adapt' or 'fixed'."""
    if not hi > lo:
        return np.empty(0), np.empty(0)
    s = smooth(r, y, ADAPT["fc"] if kind == "adapt" else FIXED["fc"])
    if s is None:
        return np.empty(0), np.empty(0)
    ru, yd, dr = s
    if kind == "adapt":
        W = pe.hwct_haar_step_adaptive(yd, ru, ADAPT["k"], ADAPT["amin"], ADAPT["amax"])
    else:
        W = pe.hwct_haar_step_right_minus_left(yd, int(max(1, round(FIXED["tol"] / dr))))
    m = np.isfinite(W) & (ru >= lo) & (ru <= hi)
    if m.sum() < 3:
        return np.empty(0), np.empty(0)
    Wm, rm = W[m], ru[m]
    c = (Wm[1:-1] <= Wm[:-2]) & (Wm[1:-1] <= Wm[2:]) & (Wm[1:-1] < 0)
    h, w = rm[1:-1][c], Wm[1:-1][c]
    if h.size:
        keep = w <= ml * w.min()
        h, w = h[keep], w[keep]
    return h, w


def joint(r, ypar, yperp, lo, hi):
    """Adaptive Haar of ∥ and ⊥, each scaled by its own deepest minimum, summed; highest strong edge."""
    sp, sx = smooth(r, ypar, ADAPT["fc"]), smooth(r, yperp, ADAPT["fc"])
    if sp is None or sx is None or not hi > lo:
        return np.nan
    Wp = pe.hwct_haar_step_adaptive(sp[1], sp[0], ADAPT["k"], ADAPT["amin"], ADAPT["amax"])
    Wx = np.interp(sp[0], sx[0], pe.hwct_haar_step_adaptive(sx[1], sx[0], ADAPT["k"], ADAPT["amin"], ADAPT["amax"]),
                   left=np.nan, right=np.nan)
    m = (sp[0] >= lo) & (sp[0] <= hi) & np.isfinite(Wp) & np.isfinite(Wx)
    if m.sum() < 4 or np.min(Wp[m]) >= 0 or np.min(Wx[m]) >= 0:
        return np.nan
    Wj = np.where(m, Wp / abs(np.min(Wp[m])) + Wx / abs(np.min(Wx[m])), np.nan)
    rm, Wm = sp[0][m], Wj[m]
    c = (Wm[1:-1] <= Wm[:-2]) & (Wm[1:-1] <= Wm[2:]) & (Wm[1:-1] < 0)
    h, w = rm[1:-1][c], Wm[1:-1][c]
    if not h.size:
        return np.nan
    return float(h[w <= ADAPT["ml"] * w.min()].max())


def attach(dirp):
    pol = {}
    for p in profs:
        if p["day"] not in pol:
            f = dirp / f"{p['day']}_pol.npz"
            if not f.exists():
                pol[p["day"]] = None
            else:
                z = np.load(f)
                pol[p["day"]] = dict(t=pd.to_datetime(z["t"]), **{k: z[k] for k in z.files if k != "t"})
        P = pol[p["day"]]
        ok = False
        if P is not None:
            k = int(np.argmin(np.abs(P["t"] - p["t"])))
            ok = abs(P["t"][k] - p["t"]) <= pd.Timedelta("2min")
        for nm, key in (("co", "NRB_co"), ("cross", "NRB_cross"), ("snr_cross", "SNR_cross"), ("delta", "Depol_delta_v")):
            p[nm] = (np.interp(p["r"], P["r"], P[key][:, k], left=np.nan, right=np.nan) if ok
                     else np.full_like(p["r"], np.nan))


def depol_wb_new():
    out = np.full(len(profs), np.nan)
    cache = {}
    for i, p in enumerate(profs):
        d = p["day"]
        if d not in cache:
            f = ROOT / d / "out" / f"ALT-{d}.xlsx"
            if f.exists():
                it = openpyxl.load_workbook(f, read_only=True)["ALT_results"].iter_rows(values_only=True)
                hdr = list(next(it))
                df = pd.DataFrame(list(it), columns=hdr)
                df["Time"] = pd.to_datetime(df["Time"])
                cache[d] = df[["Time", "ALT_depol_m"]]
            else:
                cache[d] = None
        a = cache[d]
        if a is not None and len(a):
            out[i] = pd.to_numeric(a.iloc[(a["Time"] - p["t"]).abs().argmin()]["ALT_depol_m"], errors="coerce")
    return out


def depol_wb_old():
    out = np.full(len(profs), np.nan)
    for i, p in enumerate(profs):
        a = pd.read_csv(L.C / f"{p['day']}_alt.csv", parse_dates=["Time"])
        if len(a):
            out[i] = a.iloc[(a["Time"] - p["t"]).abs().argmin()]["ALT_depol_m"]
    return out


def score(alt):
    row = {}
    for nm, msk in (("tune", train), ("check", test)):
        for part, pm in (("all", msk), ("day", msk & DAY), ("night", msk & NIGHT)):
            d = (alt - mpl)[pm & np.isfinite(alt)]
            row[f"{nm} {part}"] = float(np.median(np.abs(d))) if d.size else np.nan
        row[f"{nm} found%"] = float(np.isfinite(alt[msk]).mean() * 100)
    row["bias"] = float(np.nanmedian((alt - mpl)[ref]))
    return row


log, rows = [], []
for tag, dirp in SETS.items():
    attach(dirp)
    N = len(profs)
    res = {k: np.full(N, np.nan) for k in ("∥ adaptive upper (engine)", "⊥ adaptive", "⊥ fixed 400 m",
                                            "δ adaptive (from 300 m)", "δ adaptive (from 500 m)",
                                            "∥ confirmed by ⊥ (±200 m)", "∥ + ⊥ joint")}
    tops_day, tops_night, n_conf, n_par = [], [], 0, 0
    contrast = []
    for i, p in enumerate(profs):
        r = p["r"]
        lo, hi = WIN[i]
        tx = pe.snr_trusted_top_m(r, p["snr_cross"], 3.0)
        (tops_day if DAY[i] else tops_night if NIGHT[i] else []).append(tx)
        hx = min(hi, tx) if np.isfinite(tx) else hi
        hp, _ = edges(r, p["y"], lo, hi, "adapt", ADAPT["ml"])
        hxa, _ = edges(r, p["cross"], lo, hx, "adapt", ADAPT["ml"])
        hxf, _ = edges(r, p["cross"], lo, hx, "fixed", FIXED["ml"])
        hx_all, _ = edges(r, p["cross"], lo, hx, "fixed", 0.3)
        if hp.size:
            res["∥ adaptive upper (engine)"][i] = hp.max()
            n_par += 1
            conf = hp[[np.any(np.abs(h - hx_all) <= CONF_M) for h in hp]] if hx_all.size else np.empty(0)
            n_conf += bool(conf.size)
            res["∥ confirmed by ⊥ (±200 m)"][i] = conf.max() if conf.size else hp.max()
        if hxa.size:
            res["⊥ adaptive"][i] = hxa.max()
        if hxf.size:
            res["⊥ fixed 400 m"][i] = hxf.max()
        for rmin, key in ((300, "δ adaptive (from 300 m)"), (500, "δ adaptive (from 500 m)")):
            hd, _ = edges(r, p["delta"], max(lo, rmin), hx, "adapt", ADAPT["ml"])
            if hd.size:
                res[key][i] = hd.max()
        res["∥ + ⊥ joint"][i] = joint(r, p["y"], p["cross"], lo, hx)
        if ref[i]:
            h = p["mpl"]
            b, a = (r > h - 350) & (r < h - 100), (r > h + 100) & (r < h + 350)
            contrast.append((np.nanmean(p["co"][b]) / np.nanmean(p["co"][a]),
                             np.nanmean(p["cross"][b]) / np.nanmean(p["cross"][a]),
                             np.nanmedian(p["delta"][b]), np.nanmedian(p["delta"][a])))
    res["ALT_depol_m (workbook)"] = depol_wb_old() if "before" in tag else depol_wb_new()
    cn = np.array(contrast)
    log.append(f"[{tag}] ⊥ SNR>=3 top: day 10-17 median {np.nanmedian(tops_day):.0f} m, night {np.nanmedian(tops_night):.0f} m; "
               f"contrast across MPL top ∥ {np.nanmedian(cn[:, 0]):.2f} ⊥ {np.nanmedian(cn[:, 1]):.2f}; "
               f"δ below {np.nanmedian(cn[:, 2]):.4f} above {np.nanmedian(cn[:, 3]):.4f}; "
               f"∥ edge confirmed by ⊥ in {n_conf}/{n_par}")
    for k, alt in res.items():
        rows.append(dict(data=tag, method=k, **score(alt)))

R = pd.DataFrame(rows)
(H / "results").mkdir(exist_ok=True)
R.to_csv(H / "results" / "pol_lab3.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
txt = "\n".join(log) + "\n" + R.round(0).to_string(index=False)
(H / "results" / "pol_lab3.log").write_text(txt, encoding="utf-8")
print(txt)
