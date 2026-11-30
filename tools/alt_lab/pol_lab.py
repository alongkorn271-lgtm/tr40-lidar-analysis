"""PBL/ALT from our own ∥ and ⊥ NRB (no MPL in the detection): several ways of using the
two channels, scored against the filtered Mini-MPL PBL exactly like alt_lab.py."""
import sys
from pathlib import Path
import numpy as np, pandas as pd

H = Path(__file__).parent
sys.path.insert(0, str(H))
import alt_lab as L  # noqa: E402
pe = L.pe

FC, TOL, ML = 0.010, 250, 0.7
profs = L.load()

# ---------------------------------------------------------------- attach ∥/⊥/δ columns
pol = {}
for p in profs:
    if p["day"] not in pol:
        z = np.load(H / "cache_pol" / f"{p['day']}_pol.npz")
        pol[p["day"]] = dict(t=pd.to_datetime(z["t"]), **{k: z[k] for k in z.files if k != "t"})
    P = pol[p["day"]]
    k = int(np.argmin(np.abs(P["t"] - p["t"])))
    ok = abs(P["t"][k] - p["t"]) <= pd.Timedelta("2min")
    for nm, key in (("co", "NRB_co"), ("cross", "NRB_cross"), ("snr_co", "SNR_co"),
                    ("snr_cross", "SNR_cross"), ("delta", "Depol_delta_v")):
        p[nm] = np.interp(p["r"], P["r"], P[key][:, k], left=np.nan, right=np.nan) if ok else np.full_like(p["r"], np.nan)
alt_dep = {}
for day in {p["day"] for p in profs}:
    a = pd.read_csv(L.C / f"{day}_alt.csv", parse_dates=["Time"])
    alt_dep[day] = a[["Time", "ALT_depol_m"]]
for p in profs:
    a = alt_dep[p["day"]]
    p["alt_depol_wb"] = float(a.iloc[(a.Time - p["t"]).abs().argmin()]["ALT_depol_m"]) if len(a) else np.nan

ref_ok = np.array([np.isfinite(p["mpl"]) and not p["lowcloud"] and 300 <= p["mpl"] <= 3700
                   and not (np.isfinite(p["mpl_spread"]) and p["mpl_spread"] > 500) for p in profs])
train = ref_ok & np.array([p["day"] <= "2026-11-14" for p in profs])
test = ref_ok & np.array([p["day"] >= "2026-11-16" for p in profs])
hrs = np.array([p["t"].hour for p in profs])
night = (hrs >= 19) | (hrs < 7)
day_ = (hrs >= 10) & (hrs < 17)


def haar_y(r, y, fc=FC, tol=TOL):
    prep = pe.prepare_profile_for_fft(r, y)
    if prep["status"] != "ok" or int(prep["analysis_bins_used"]) < 8:
        return None, None
    ru, yu = np.asarray(prep["r_use"], float), np.asarray(prep["y_use"], float)
    dr = float(np.nanmedian(np.diff(ru)))
    yd = pe.fft_lowpass_fixed_fc(yu, dr=dr, fc=fc, order=pe.FFT_ORDER, pad_frac=pe.FFT_PAD_FRAC)
    return ru, pe.hwct_haar_step_right_minus_left(yd, int(max(1, round(tol / dr))))


def on(ru, W, r):
    return np.interp(r, ru, W, left=np.nan, right=np.nan)


# ---------------------------------------------------------------- diagnostics
print("profiles", len(profs), "| ref train", int(train.sum()), "test", int(test.sum()))
tops = []
for p in profs:
    tops.append(dict(night=(p["t"].hour >= 19 or p["t"].hour < 7), day=(10 <= p["t"].hour < 17),
                     co=pe.snr_trusted_top_m(p["r"], p["snr_co"], 3.0),
                     cross=pe.snr_trusted_top_m(p["r"], p["snr_cross"], 3.0)))
T = pd.DataFrame(tops)
print("\nSNR>=3 trusted top (m), median [p25-p75]:")
for nm, m in (("night", T.night), ("day 10-17", T.day)):
    for ch in ("co", "cross"):
        s = T.loc[m, ch].dropna()
        print(f"  {nm:9s} {('∥' if ch == 'co' else '⊥')}: {s.median():5.0f} [{s.quantile(.25):5.0f}-{s.quantile(.75):5.0f}]  n {len(s)}")

rows = []
for i, p in enumerate(profs):
    if not ref_ok[i]:
        continue
    h, r = p["mpl"], p["r"]
    b, a = (r > h - 350) & (r < h - 100), (r > h + 100) & (r < h + 350)
    rows.append(dict(night=night[i], day=day_[i],
                     c_co=np.nanmean(p["co"][b]) / np.nanmean(p["co"][a]),
                     c_cross=np.nanmean(p["cross"][b]) / np.nanmean(p["cross"][a]),
                     d_below=np.nanmedian(p["delta"][b]), d_above=np.nanmedian(p["delta"][a])))
Cn = pd.DataFrame(rows)
print("\nContrast across the MPL PBL (mean 100-350 m below / above), clear ref profiles:")
for nm, m in (("all", Cn.index >= 0), ("night", Cn.night), ("day 10-17", Cn.day)):
    s = Cn[m]
    print(f"  {nm:9s} n {len(s):3d}  ∥ {s.c_co.median():.2f}  ⊥ {s.c_cross.median():.2f}  "
          f"δ below {s.d_below.median():.4f}  above {s.d_above.median():.4f}")

# ---------------------------------------------------------------- methods
N = len(profs)
res = {k: np.full(N, np.nan) for k in
       ("par_highest", "perp_highest", "perp_strongest", "delta_strongest", "delta_highest",
        "coincide", "joint_highest", "joint_strongest")}
res["current"] = np.array([p["cur_profile"] for p in profs])
res["delta_wb (existing ALT_depol_m)"] = np.array([p["alt_depol_wb"] for p in profs])
n_conf = 0
for i, p in enumerate(profs):
    r = p["r"]
    lo, hi = L.search_window(p, 300)
    top_x = pe.snr_trusted_top_m(r, p["snr_cross"], 3.0)
    hi_x = min(hi, top_x) if np.isfinite(top_x) else hi
    ru, Wp = haar_y(r, p["y"])
    rx, Wx = haar_y(r, p["cross"])
    rd, Wd = haar_y(r, p["delta"])
    cp = pe.falling_edges(Wp, ru, lo, hi, ML) if ru is not None and hi > lo else []
    cx = pe.falling_edges(Wx, rx, lo, hi_x, ML) if rx is not None and hi_x > lo else []
    cx_all = pe.falling_edges(Wx, rx, lo, hi_x, 0.3) if rx is not None and hi_x > lo else []
    cd = pe.falling_edges(Wd, rd, lo, hi_x, ML) if rd is not None and hi_x > lo else []
    if cp:
        res["par_highest"][i] = max(c[0] for c in cp)
        conf = [c for c in cp if any(abs(c[0] - x[0]) <= 200 for x in cx_all)]
        n_conf += bool(conf)
        res["coincide"][i] = max(c[0] for c in (conf or cp))
    if cx:
        res["perp_highest"][i] = max(c[0] for c in cx)
        res["perp_strongest"][i] = min(cx, key=lambda z: z[1])[0]
    if cd:
        res["delta_highest"][i] = max(c[0] for c in cd)
        res["delta_strongest"][i] = min(cd, key=lambda z: z[1])[0]
    if ru is not None and rx is not None and hi_x > lo:
        Wx_on = on(rx, Wx, ru)
        m = (ru >= lo) & (ru <= hi_x) & np.isfinite(Wp) & np.isfinite(Wx_on)
        a, b = (np.min(Wp[m]), np.min(Wx_on[m])) if m.sum() > 3 else (0, 0)
        if a < 0 and b < 0:
            Wj = Wp / abs(a) + Wx_on / abs(b)
            cj = pe.falling_edges(Wj, ru, lo, hi_x, ML)
            if cj:
                res["joint_highest"][i] = max(c[0] for c in cj)
                res["joint_strongest"][i] = min(cj, key=lambda z: z[1])[0]
print(f"\ncoincidence: a ∥ edge confirmed by a ⊥ edge (±200 m) in {n_conf} of {N} profiles")

out = []
for k, alt in res.items():
    row = dict(method=k)
    for nm, msk in (("1-14", train), ("16-23", test)):
        for part, pm in (("all", msk), ("day", msk & day_), ("night", msk & night)):
            d = (alt - np.array([p["mpl"] for p in profs]))[pm]
            d = d[np.isfinite(d)]
            row[f"{nm} {part}"] = f"{np.median(np.abs(d)):.0f}" if len(d) else "-"
        f = np.isfinite(alt[msk]).mean() * 100
        row[f"{nm} found%"] = f"{f:.0f}"
    s = L.score(profs, alt, ref_ok)
    row["jump"] = f"{s['jump']:.0f}"
    out.append(row)
R = pd.DataFrame(out).set_index("method")
pd.set_option("display.width", 250)
print("\nmedian |ALT - MPL PBL| (m) on the usable-reference profiles; found% = profiles with an answer")
print(R.to_string())
pd.DataFrame({k: v for k, v in res.items()} | dict(day=[p["day"] for p in profs], t=[p["t"] for p in profs],
             mpl=[p["mpl"] for p in profs], ref=ref_ok)).to_csv(H / "results" / "pol_lab_profiles.csv", index=False)
