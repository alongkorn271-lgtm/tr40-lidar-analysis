"""Roadmap S6, step 3: retune the upper-top window on the Mini-MPL year (cache_mpl/).

The upper top = highest falling edge >= 70 % of the strongest, on the fc 0.005 low-passed co-pol NRB,
with a height-adaptive Haar half-window a(h) = 0.5*h limited to [100 m, cap]. Variants:
  integer    — a(h) rounded to whole bins (pbl_engine today; makes a pile-up just below h = 2*cap)
  continuous — fractional bins (ripple_check.haar_frac)
Search window as in the engine: 300-4000 m, capped at the SNR-trusted top (copol SNR >= 3) and below
the lowest MPL cloud base - margin.

Reference = the MPL `pbls` where it is usable (no MPL cloud below 3 km, pbls spread <= 500 m over
[t-10, t+5] min, 300-3700 m) — the same filter as the TR40 bench. The MPL pbls is the aerosol /
residual-layer top (S5), which is what the upper top is meant to find. Seasons:
  cool-dry Nov-Feb · hot-burning Mar-Apr · wet May-Aug
Writes results/mpl_tune.csv (+ per-profile upper tops in results/mpl_tune_alt.npz).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).parent
sys.path.insert(0, str(H))
sys.path.insert(0, str(H.parents[1]))
import pbl_engine as pe  # noqa: E402
import layer_classifier as lc  # noqa: E402
from ripple_check import haar_frac  # noqa: E402
from team_pblh import load_cache  # noqa: E402

VARIANTS = [("integer", 750), ("integer", 1000), ("continuous", 750), ("continuous", 1000),
            ("continuous", 1250), ("continuous", 1500)]


def haar_int(ru, yd, dr, k, amin, amax):
    """The engine's whole-bin adaptive window as it was until 2026-11-30 (kept here for the comparison)."""
    x = np.asarray(yd, float); n = x.size; i = np.arange(n)
    nb = np.maximum(1, np.round(np.clip(k * ru, amin, amax) / dr).astype(int))
    fit = np.minimum(nb, np.minimum(i, n - i))
    ok = fit >= max(2, int(round(amin / dr / 2)))
    cs = np.concatenate([[0.0], np.cumsum(x)])
    W = np.full(n, np.nan)
    ii, ff = i[ok], fit[ok]
    W[ok] = (cs[ii + ff] - cs[ii]) / ff - (cs[ii] - cs[ii - ff]) / ff
    return W


def usable_reference(t, alt, cloud_base_km) -> np.ndarray:
    s = pd.Series(alt, index=t)
    lo = s.rolling("15min", closed="both").min()          # window ending at t+5: shift by 5 min below
    hi = s.rolling("15min", closed="both").max()
    spread = (hi - lo).shift(-1).to_numpy()                 # 5-min files: one step ahead ~ [t-10, t+5]
    km = np.asarray(alt, float)
    return ((~(cloud_base_km < 3.0)) & np.isfinite(km) & (km >= 0.3) & (km <= 3.7)
            & ~(np.nan_to_num(spread, nan=0.0) > 0.5))


def season(t: pd.DatetimeIndex) -> np.ndarray:
    m = t.month
    return np.where(np.isin(m, [11, 12, 1, 2]), "cool-dry", np.where(np.isin(m, [3, 4]), "hot-burning", "wet"))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    C = load_cache(H / "cache_mpl")
    Z = {k: np.concatenate([np.load(f)[k] for f in sorted((H / "cache_mpl").glob("[0-9]" * 6 + ".npz"))])
         for k in ("copol_snr", "clouds", "t_lt")}
    o = np.argsort(Z["t_lt"], kind="stable")
    snr, clouds = Z["copol_snr"][o], Z["clouds"][o]
    t, r_m, nrb, alt = C["t"], C["r_km"].astype(float) * 1000.0, C["nrb"], C["alt"]
    base = np.where(np.isfinite(clouds[:, :, 0]), clouds[:, :, 0], np.inf).min(axis=1)
    base[~np.isfinite(base)] = np.nan
    n = len(t)
    print(f"{n} profiles loaded in {time.time() - t0:.0f} s", flush=True)

    # search window + low-passed profile, once
    lohi, prep = np.full((n, 2), np.nan), [None] * n
    for i in range(n):
        hi = pe.TWO_LAYER_RMAX_M
        st = pe.snr_trusted_top_m(r_m, snr[i].astype(float), snr_min=3.0)
        if np.isfinite(st) and st > pe.TWO_LAYER_RMIN_M:
            hi = min(hi, float(st))
        if np.isfinite(base[i]) and base[i] * 1000 > pe.TWO_LAYER_RMIN_M:
            hi = min(hi, base[i] * 1000 - lc.CLOUD_MARGIN_M)
        lohi[i] = (pe.TWO_LAYER_RMIN_M, hi)
        if hi > pe.TWO_LAYER_RMIN_M:
            prep[i] = pe._lowpassed(r_m, nrb[i].astype(float), pe.UPPER_FC, pe.FFT_ORDER, pe.FFT_PAD_FRAC)
        if i % 20000 == 0:
            print(f"  prepared {i}/{n} ({time.time() - t0:.0f} s)", flush=True)

    ref = usable_reference(t, alt, base)
    seas, hrs = season(t), t.hour
    day, night = (hrs >= 10) & (hrs < 17), (hrs >= 19) | (hrs < 7)
    rows, store = [], {}
    for kind, cap in VARIANTS:
        haar = haar_int if kind == "integer" else haar_frac
        up = np.full(n, np.nan)
        for i, q in enumerate(prep):
            if q is None:
                continue
            W = haar(q[0], q[1], q[2], pe.UPPER_K, pe.UPPER_AMIN_M, cap)
            c = pe.falling_edges(W, q[0], lohi[i, 0], lohi[i, 1], multilayer_limit=pe.UPPER_ML)
            if c:
                up[i] = max(h for h, _ in c)
        store[f"{kind}_{cap}"] = up
        d = np.abs(up / 1000 - alt)
        fin = np.isfinite(up)
        hist = np.histogram(up[fin], bins=np.arange(300, 4001, 30))[0]
        row = {"window": kind, "cap_m": cap, "all": np.nanmedian(d[ref & fin]) * 1000,
               "day": np.nanmedian(d[ref & fin & day]) * 1000, "night": np.nanmedian(d[ref & fin & night]) * 1000}
        for s_ in ("cool-dry", "hot-burning", "wet"):
            row[s_] = np.nanmedian(d[ref & fin & (seas == s_)]) * 1000
        row["bias_m"] = np.nanmedian((up / 1000 - alt)[ref & fin]) * 1000
        row["answered_%"] = fin.mean() * 100
        row["max_30m_bin_%"] = hist.max() / fin.sum() * 100
        row["pile_at_2cap_%"] = ((up >= 2 * cap - 45) & (up <= 2 * cap + 5)).sum() / fin.sum() * 100
        rows.append(row)
        print(f"  {kind:10s} cap {cap}: all {row['all']:.0f} m · day {row['day']:.0f} · night {row['night']:.0f} · "
              f"max bin {row['max_30m_bin_%']:.1f} % ({time.time() - t0:.0f} s)", flush=True)
    T = pd.DataFrame(rows)
    T.to_csv(H / "results" / "mpl_tune.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(H / "results" / "mpl_tune_alt.npz", t=t.to_numpy(), ref=ref, mpl=alt, **store)
    print(f"\nusable MPL reference: {ref.sum()} of {n} profiles")
    print(T.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
