"""An ALT that decides by itself: score every candidate edge by what an aerosol layer top is, then choose a
smooth path through the day. No MPL and no manual picks inside the decision; the MPL is only a held-out check.

Candidates: the falling edges of the height-adaptive Haar (as pbl_engine: FFT fc 0.005, k 0.5, a_min 100 m,
cap 750 m) in the search window (0.3-4 km, below clouds, SNR >= 3), down to 30 % of the strongest edge.
For each candidate h (R = R_att of the TR40, at.r_att_tr40):
  s     edge strength, W(h) / min W                                  (a real edge)
  f     share of the aerosol excess (R - 1)+ between 150 m and the window top that lies below h
                                                                    (the layer holds most of the aerosol)
  a     aerosol left above: median (R - 1)+ over h+100..h+600 m / over h-400..h-100 m, capped at 1
                                                                    (little aerosol above the top)
  score = s^0.5 * f * (1 - a)
Path: per day, a Viterbi pass over the profiles minimises sum(-log score) + LAMBDA * |jump| / km between
consecutive profiles (no penalty across gaps > 2 h). Confidence: "good" when f >= 0.6, a <= 0.5 and the chosen
score is at least 1.5x the best other candidate's; else "uncertain".
LAMBDA is picked on 1-14 Nov against the usable MPL PBL and checked on 16-24 Nov (the bench split).
Writes results/alt_decide.csv and results/alt_decide_example_<day>.png.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).parent
REPO = H.parents[1]
sys.path.insert(0, str(H))
sys.path.insert(0, str(REPO))
import alt_lab as L  # noqa: E402
import aerosol_typing as at  # noqa: E402

pe = L.pe
FC, K, AMIN, AMAX = 0.005, 0.5, 100.0, 750.0
ML_MIN = 0.3
LAMBDAS = (0.0, 0.5, 1.0, 2.0, 4.0)


def candidates(p):
    lo, hi = L.search_window(p, 300)
    pr = pe.prepare_profile_for_fft(p["r"], p["y"])
    if pr["status"] != "ok" or int(pr["analysis_bins_used"]) < 8 or not hi > lo:
        return None
    ru, yu = np.asarray(pr["r_use"], float), np.asarray(pr["y_use"], float)
    dr = float(np.nanmedian(np.diff(ru)))
    yd = pe.fft_lowpass_fixed_fc(yu, dr=dr, fc=FC, order=pe.FFT_ORDER, pad_frac=pe.FFT_PAD_FRAC)
    W = pe.hwct_haar_step_adaptive(yd, ru, K, AMIN, AMAX)
    m = np.isfinite(W) & (ru >= lo) & (ru <= hi)
    if m.sum() < 3:
        return None
    Wm, rm = W[m], ru[m]
    c = (Wm[1:-1] <= Wm[:-2]) & (Wm[1:-1] <= Wm[2:]) & (Wm[1:-1] < 0)
    h, w = rm[1:-1][c], Wm[1:-1][c]
    if not h.size:
        return None
    keep = w <= ML_MIN * w.min()
    h, w = h[keep], w[keep]
    r = p["r"]
    R = at.r_att_tr40(r, p["y"][None, :])[0]
    ex = np.clip(np.nan_to_num(R - 1.0, nan=0.0), 0, None)
    win = (r >= 150) & (r <= hi)
    total = np.trapezoid(ex[win], r[win]) if win.sum() > 2 else np.nan
    feats = []
    for hh, ww in zip(h, w):
        below = (r >= 150) & (r <= hh)
        f = np.trapezoid(ex[below], r[below]) / total if total and total > 0 and below.sum() > 2 else 0.0
        up = np.nanmedian(ex[(r >= hh + 100) & (r <= hh + 600)])
        dn = np.nanmedian(ex[(r >= hh - 400) & (r <= hh - 100)])
        a = float(np.clip(up / dn, 0, 1)) if dn and dn > 0 else 1.0
        s = float(ww / w.min())
        feats.append((hh, s, f, a, np.sqrt(s) * f * (1 - a)))
    return pd.DataFrame(feats, columns=["h", "s", "f", "a", "score"])


def viterbi(cands, times, lam):
    """Path through the candidates of one day minimising -log score + lam * |jump|/km."""
    n = len(cands)
    choice = [None] * n
    idx = [i for i in range(n) if cands[i] is not None and len(cands[i])]
    if not idx:
        return choice
    segs, cur = [], [idx[0]]
    for i in idx[1:]:
        if times[i] - times[cur[-1]] > pd.Timedelta("2h"):
            segs.append(cur); cur = [i]
        else:
            cur.append(i)
    segs.append(cur)
    for seg in segs:
        costs = [-np.log(np.clip(cands[seg[0]].score.to_numpy(), 1e-6, None))]
        back = []
        for a_, b_ in zip(seg[:-1], seg[1:]):
            ha, hb = cands[a_].h.to_numpy(), cands[b_].h.to_numpy()
            trans = costs[-1][:, None] + lam * np.abs(hb[None, :] - ha[:, None]) / 1000.0
            back.append(np.argmin(trans, axis=0))
            costs.append(trans.min(axis=0) - np.log(np.clip(cands[b_].score.to_numpy(), 1e-6, None)))
        k = int(np.argmin(costs[-1]))
        for pos in range(len(seg) - 1, -1, -1):
            choice[seg[pos]] = k
            if pos:
                k = int(back[pos - 1][k])
    return choice


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    profs = L.load()
    ref = np.array([np.isfinite(p["mpl"]) and not p["lowcloud"] and 300 <= p["mpl"] <= 3700
                    and not (np.isfinite(p["mpl_spread"]) and p["mpl_spread"] > 500) for p in profs])
    train = ref & np.array([p["day"] <= "2026-11-14" for p in profs])
    test = ref & np.array([p["day"] >= "2026-11-16" for p in profs])
    mpl = np.array([p["mpl"] for p in profs])
    cands = [candidates(p) for p in profs]
    # current engine answer (highest edge >= 70 % of the strongest) from the same candidates
    engine = np.array([c.h[c.s >= 0.7].max() if c is not None and (c.s >= 0.7).any() else np.nan for c in cands])
    days = pd.Series([p["day"] for p in profs])
    times = pd.DatetimeIndex([p["t"] for p in profs])

    def run(lam):
        alt = np.full(len(profs), np.nan)
        conf = np.array(["none"] * len(profs), dtype=object)
        fsel, asel = np.full(len(profs), np.nan), np.full(len(profs), np.nan)
        for d in days.unique():
            ii = np.where(days == d)[0]
            ch = viterbi([cands[i] for i in ii], times[ii], lam)
            for i, k in zip(ii, ch):
                if k is None:
                    continue
                c = cands[i]
                alt[i] = c.h.iloc[k]
                fsel[i], asel[i] = c.f.iloc[k], c.a.iloc[k]
                others = c.score.drop(c.index[k])
                margin = c.score.iloc[k] / others.max() if len(others) and others.max() > 0 else np.inf
                conf[i] = "good" if (c.f.iloc[k] >= 0.6 and c.a.iloc[k] <= 0.5 and margin >= 1.5) else "uncertain"
        return alt, conf, fsel, asel

    def score(alt, msk):
        d = (alt - mpl)[msk]
        d = d[np.isfinite(d)]
        return np.median(np.abs(d)) if d.size else np.nan, np.median(d) if d.size else np.nan

    def jumps(alt):
        j = [abs(alt[i] - alt[i - 1]) for i in range(1, len(profs)) if days[i] == days[i - 1]
             and np.isfinite(alt[i]) and np.isfinite(alt[i - 1]) and times[i] - times[i - 1] <= pd.Timedelta("35min")]
        return np.median(j) if j else np.nan

    print(f"profiles {len(profs)} · usable MPL reference: tune {int(train.sum())} / check {int(test.sum())}")
    print("| method | tune 1-14 | check 16-24 | bias (check) | median 30-min jump |")
    print(f"| engine now (highest edge >= 70 %) | {score(engine, train)[0]:.0f} | {score(engine, test)[0]:.0f} | "
          f"{score(engine, test)[1]:+.0f} | {jumps(engine):.0f} |")
    res = {}
    for lam in LAMBDAS:
        alt, conf, fsel, asel = run(lam)
        res[lam] = (alt, conf, fsel, asel)
        print(f"| decide, lambda {lam:g} | {score(alt, train)[0]:.0f} | {score(alt, test)[0]:.0f} | "
              f"{score(alt, test)[1]:+.0f} | {jumps(alt):.0f} |")
    best = min(LAMBDAS, key=lambda l: score(res[l][0], train)[0])
    alt, conf, fsel, asel = res[best]
    good = conf == "good"
    print(f"\nlambda chosen on 1-14 Nov: {best:g} · check 16-24: {score(alt, test)[0]:.0f} m (engine {score(engine, test)[0]:.0f} m)")
    print(f"confidence: good {np.mean(good[np.isfinite(alt)]) * 100:.0f} % · uncertain {np.mean(conf[np.isfinite(alt)] == 'uncertain') * 100:.0f} %")
    for name, msk in (("good", good & ref), ("uncertain", (conf == "uncertain") & ref)):
        d = (alt - mpl)[msk]
        d = d[np.isfinite(d)]
        if d.size:
            print(f"  vs MPL where {name}: median |Δ| {np.median(np.abs(d)):.0f} m (n {d.size})")
    print(f"aerosol share below the chosen top: median {np.nanmedian(fsel) * 100:.0f} % (engine "
          f"{np.nanmedian([c.f[c.h == e].iloc[0] if c is not None and np.isfinite(e) and (c.h == e).any() else np.nan for c, e in zip(cands, engine)]) * 100:.0f} %)"
          f" · aerosol left above: median {np.nanmedian(asel):.2f}")
    changed = np.isfinite(alt) & np.isfinite(engine) & (np.abs(alt - engine) > 100)
    print(f"profiles where the decision moves the engine top by > 100 m: {np.mean(changed[np.isfinite(alt)]) * 100:.0f} % "
          f"(up {np.mean((alt - engine)[changed] > 0) * 100:.0f} %)")
    D = pd.DataFrame(dict(day=days, t=times, engine=engine, decided=alt, conf=conf, f=fsel, a=asel, mpl=mpl, ref=ref))
    D.to_csv(H / "results" / "alt_decide.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
