"""Height-adaptive Haar window for the ∥ ALT: half-window a(h) = clip(k*h, a_min, a_max),
optionally refined with the fixed 250 m Haar near the coarse answer. Scored against the
filtered Mini-MPL PBL like alt_lab.py, plus how it handles shallow layers."""
import itertools, sys, time
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).parent
sys.path.insert(0, str(H))
import alt_lab as L  # noqa: E402
pe = L.pe
t0 = time.time()
profs = L.load()
mpl = np.array([p["mpl"] for p in profs])
ref = np.array([np.isfinite(p["mpl"]) and not p["lowcloud"] and 300 <= p["mpl"] <= 3700
                and not (np.isfinite(p["mpl_spread"]) and p["mpl_spread"] > 500) for p in profs])
train = ref & np.array([p["day"] <= "2026-11-14" for p in profs])
test = ref & np.array([p["day"] >= "2026-11-16" for p in profs])
hrs = np.array([p["t"].hour for p in profs])
DAY, NIGHT = (hrs >= 10) & (hrs < 17), (hrs >= 19) | (hrs < 7)
WIN = [L.search_window(p, 300) for p in profs]
print("windows", round(time.time() - t0), "s", flush=True)

# smoothed profile per fc (once)
PREP = {}
for fc in (0.010, 0.005):
    out = []
    for p in profs:
        pr = pe.prepare_profile_for_fft(p["r"], p["y"])
        if pr["status"] != "ok" or int(pr["analysis_bins_used"]) < 8:
            out.append(None); continue
        ru, yu = np.asarray(pr["r_use"], float), np.asarray(pr["y_use"], float)
        dr = float(np.nanmedian(np.diff(ru)))
        out.append((ru, pe.fft_lowpass_fixed_fc(yu, dr=dr, fc=fc, order=pe.FFT_ORDER, pad_frac=pe.FFT_PAD_FRAC), dr))
    PREP[fc] = out


def haar_var(ru, yd, dr, k, amin, amax, full=False):
    """W[i] = mean(upper a) - mean(lower a), a = clip(k*h, amin, amax). full=True -> NaN where the
    whole window does not fit (= pbl_engine's fixed Haar); else shrink it symmetrically to fit."""
    n = yd.size
    i = np.arange(n)
    a = np.clip(k * ru, amin, amax)
    nb = np.maximum(1, np.round(a / dr).astype(int))
    fit = np.minimum(nb, np.minimum(i, n - i))
    cs = np.concatenate([[0.0], np.cumsum(yd)])
    W = np.full(n, np.nan)
    ok = (fit == nb) if full else (fit >= np.maximum(2, np.round(amin / dr / 2)))
    ii, ff = i[ok], fit[ok]
    W[ok] = (cs[ii + ff] - cs[ii]) / ff - (cs[ii] - cs[ii - ff]) / ff
    return W


def minima(W, ru, lo, hi):
    m = np.isfinite(W) & (ru >= lo) & (ru <= hi)
    if m.sum() < 3:
        return np.empty(0), np.empty(0)
    Wm, rm = W[m], ru[m]
    c = (Wm[1:-1] <= Wm[:-2]) & (Wm[1:-1] <= Wm[2:]) & (Wm[1:-1] < 0)
    return rm[1:-1][c], Wm[1:-1][c]


W250 = [None if q is None else haar_var(q[0], q[1], q[2], 0, 250, 250, full=True) for q in PREP[0.010]]


# "continuous" = fractional-bin half-window, as pbl_engine.hwct_haar_step_adaptive since 2026-11-30;
# "integer" = the old whole-bin window (makes a pile-up just below h = 2*a_max; ripple_check.py)
WINDOW = "continuous"


def haar_cont(ru, yd, dr, k, amin, amax, full=False):
    """haar_var with a fractional half-window (the engine's method)."""
    if full:
        return haar_var(ru, yd, dr, k, amin, amax, full)
    return pe.hwct_haar_step_adaptive(yd, ru, k, amin, amax)


def run(fc, k, amin, amax, full, ml, rule, refine):
    alt = np.full(len(profs), np.nan)
    haar = haar_cont if WINDOW == "continuous" else haar_var
    for i, q in enumerate(PREP[fc]):
        lo, hi = WIN[i]
        if q is None or not hi > lo:
            continue
        ru = q[0]
        W = CACHE.setdefault((WINDOW, fc, k, amin, amax, full, i), haar(q[0], q[1], q[2], k, amin, amax, full))
        h, w = minima(W, ru, lo, hi)
        if not h.size:
            continue
        keep = w <= ml * w.min()
        h, w = h[keep], w[keep]
        hc = h.max() if rule == "highest" else h[np.argmin(w)]
        if refine and W250[i] is not None:
            d = max(150.0, 0.25 * hc)
            m = np.isfinite(W250[i]) & (ru >= max(lo, hc - d)) & (ru <= min(hi, hc + d))
            if m.any() and np.min(W250[i][m]) < 0:
                hc = ru[m][np.argmin(W250[i][m])]
        alt[i] = hc
    return alt


def score(alt):
    row = {}
    for nm, msk in (("1-14", train), ("16-23", test)):
        for part, pm in (("all", msk), ("day", msk & DAY), ("night", msk & NIGHT)):
            d = (alt - mpl)[pm & np.isfinite(alt)]
            row[f"{nm} {part}"] = float(np.median(np.abs(d))) if d.size else np.nan
        row[f"{nm} found"] = float(np.isfinite(alt[msk]).mean() * 100)
    for a, b in ((800, 1500), (1500, 2500)):
        m = ref & (mpl >= a) & (mpl < b) & np.isfinite(alt)
        row[f"bin {a/1000:.1f}-{b/1000:.1f}"] = float(np.median(np.abs(alt[m] - mpl[m])))
    row["bias"] = float(np.nanmedian((alt - mpl)[ref]))
    fin = alt[np.isfinite(alt)]
    row["<800m %"] = float((fin < 800).mean() * 100)
    row["found all %"] = float(np.isfinite(alt).mean() * 100)
    j = [abs(alt[i] - alt[i - 1]) for i in range(1, len(profs)) if profs[i]["day"] == profs[i - 1]["day"]
         and np.isfinite(alt[i]) and np.isfinite(alt[i - 1]) and profs[i]["t"] - profs[i - 1]["t"] <= pd.Timedelta("35min")]
    row["jump"] = float(np.median(j))
    return row


CACHE = {}
# the proposed setting (2026-11-26): best on 1-14 Nov that still answers >= 97 % and keeps shallow layers
PROPOSED = (0.005, 0.5, 100, 750, False, 0.7, "highest", False)   # fc, k, a_min, a_max, full, ml, rule, refine


if __name__ == "__main__":
    rows = []
    base = {"fixed 250 m (proposed)": (0.010, 0, 250, 250, True, 0.7, "highest", False),
            "fixed 600 m": (0.005, 0, 600, 600, True, 0.7, "highest", False),
            "fixed 1000 m": (0.005, 0, 1000, 1000, True, 0.7, "highest", False)}
    for nm, c in base.items():
        rows.append(dict(name=nm, fc=c[0], k=c[1], amin=c[2], amax=c[3], ml=c[5], rule=c[6], refine=c[7], **score(run(*c))))
    print("baselines", round(time.time() - t0), "s", flush=True)
    for fc, k, amin, amax in itertools.product((0.010, 0.005), (0.25, 0.35, 0.5, 0.7), (100, 200), (750, 1000, 1500)):
        for ml, rule, refine in itertools.product((0.5, 0.7), ("highest", "strongest"), (False, True)):
            rows.append(dict(name="adaptive", fc=fc, k=k, amin=amin, amax=amax, ml=ml, rule=rule, refine=refine,
                             **score(run(fc, k, amin, amax, False, ml, rule, refine))))
        CACHE.clear()
        print(fc, k, amin, amax, round(time.time() - t0), "s", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(H / "results" / "adapt_lab_results.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 260)
    cols = ["name", "fc", "k", "amin", "amax", "ml", "rule", "refine", "1-14 all", "16-23 all", "16-23 day", "16-23 night",
            "bin 0.8-1.5", "bin 1.5-2.5", "bias", "<800m %", "found all %", "jump"]
    print("\n--- baselines ---")
    print(R[R.name != "adaptive"][cols].round(1).to_string(index=False))
    print("\n--- best 15 adaptive by 1-14 Nov ---")
    print(R[R.name == "adaptive"].sort_values("1-14 all").head(15)[cols].round(1).to_string(index=False))
    ok = R[(R.name == "adaptive") & (R["found all %"] >= 97) & (R["<800m %"] >= 5)]
    print("\n--- best 10 adaptive that still answer >= 97 % and still report shallow layers (>= 5 % below 800 m) ---")
    print(ok.sort_values("1-14 all").head(10)[cols].round(1).to_string(index=False))
