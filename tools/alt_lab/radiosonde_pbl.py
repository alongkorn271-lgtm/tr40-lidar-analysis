"""Roadmap S8: the boundary layer from the Chiang Mai radiosonde (temperature soundings only at 00 UTC = 07 local;
06/12/18 UTC are wind-only pilot reports) (WMO 48327, IGRA v2, NOAA NCEI) against our
own TR40 layer tops, a reference that is not a lidar.

Soundings: IGRA v2 year-to-date 2026 file (00 / 06 / 12 / 18 UTC = 07 / 13 / 19 / 01 local; public, downloaded
2026-12-01 into "MPL data/radiosonde_48327/"; Chiang Mai reports stop after 2 Nov 2026, also on the Wyoming
mirror). The public data hold the mandatory + significant levels only, with heights at the mandatory levels,
so heights AGL are integrated hypsometrically from the surface level (virtual temperature from the dew-point
depression), and the low troposphere has only a few levels: every sonde height below is coarse.

Per sounding (AGL, m):
  parcel     lowest height where theta_v >= surface theta_v + 0.5 K (Holzworth; the convective mixed layer)
  sbi_top    top of a surface-based temperature inversion (the night / morning stable layer), else NaN
  th_grad    middle of the layer with the largest d(theta)/dz between 0.2 and 4 km (a capping / residual top)
  q_drop     middle of the layer with the largest moisture decrease dq/dz between 0.2 and 4 km
  igra_mix, igra_inv   IGRA derived mixed-layer and inversion heights (derived-por file, to mid-Nov 2026)
TR40 (nearest profile within +/-30 min of launch + 5 min): ALT_lower_m, ALT_upper_m, two_layer_kept, PBL_m,
RL_top_m, day_period, and the MPL pbls (ALT_MPL_m). Sep / Oct days come from today's engine re-run in
results/engine_days/ (engine_days.py), Nov from the team folder's ALT workbooks (already two-layer).
Writes results/radiosonde_pbl.csv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).parent
REPO = H.parents[1]
SONDE = REPO / "MPL data" / "radiosonde_48327"
ROOT = Path(json.load(open(REPO / "auto_config.local.json", encoding="utf-8"))["root"])
RD, G = 287.05, 9.80665
MATCH_MIN = 30


def _num(s, scale=1.0):
    v = int(s)
    return np.nan if v in (-9999, -8888) else v / scale


def read_igra(path: Path, start="2025-03-01", end="2026-12-31"):
    out, cur = [], None
    t_a, t_b = pd.Timestamp(start), pd.Timestamp(end)
    for line in open(path, encoding="ascii", errors="replace"):
        if line.startswith("#"):
            y, m = int(line[13:17]), int(line[18:20])
            cur = None
            if t_a <= pd.Timestamp(year=y, month=m, day=1) <= t_b:
                d, h, rel = int(line[21:23]), int(line[24:26]), line[27:31]
                t0 = pd.Timestamp(year=y, month=m, day=d, hour=h)
                if rel.strip().isdigit() and rel != "9999":
                    hh, mm = int(rel[:2]), int(rel[2:])
                    if hh != 99:
                        t_rel = pd.Timestamp(year=y, month=m, day=d, hour=hh, minute=mm if mm != 99 else 0)
                        if t_rel - t0 > pd.Timedelta("12h"):
                            t_rel -= pd.Timedelta("1D")
                        t0 = t_rel
                cur = {"t_utc": t0, "nominal_h": h, "lv": []}
                out.append(cur)
        elif cur is not None:
            cur["lv"].append((line[1], _num(line[9:15]), _num(line[16:21]), _num(line[22:27], 10.0),
                              _num(line[34:39], 10.0)))
    return out


def heights(lv):
    """(z AGL m, p Pa, T K, q kg/kg) from the surface level, hypsometric with Tv; NaN-free levels only."""
    df = pd.DataFrame(lv, columns=["typ2", "p", "gph", "t", "dpd"]).dropna(subset=["p"])
    df = df.sort_values("p", ascending=False).drop_duplicates("p")
    sfc = df[df.typ2 == "1"]
    if sfc.empty or not np.isfinite(sfc.t.iloc[0]):
        return None
    df = df[df.p <= sfc.p.iloc[0]].reset_index(drop=True)
    lnp = np.log(df.p.to_numpy())
    ok = np.isfinite(df.t)
    if ok.sum() < 3:
        return None
    T = np.interp(-lnp, -lnp[ok], df.t[ok].to_numpy()) + 273.15
    Td = T - np.where(np.isfinite(df.dpd), df.dpd, np.nan)
    e = 611.2 * np.exp(17.67 * (Td - 273.15) / (Td - 29.65))
    q = 0.622 * e / (df.p.to_numpy() - 0.378 * e)
    Tv = T * (1 + 0.61 * np.where(np.isfinite(q), q, 0.0))
    z = np.zeros(len(df))
    for i in range(1, len(df)):
        z[i] = z[i - 1] + RD / G * 0.5 * (Tv[i] + Tv[i - 1]) * np.log(df.p[i - 1] / df.p[i])
    g = df.gph.to_numpy()
    k = np.where(np.isfinite(g))[0]                 # thickness between mandatory levels: integrated vs reported
    gph_chk = np.array([(z[b] - z[a]) - (g[b] - g[a]) for a, b in zip(k[:-1], k[1:])]) if k.size > 1 else np.array([])
    return z, df.p.to_numpy(), T, q, gph_chk


def sonde_metrics(z, p, T, q):
    th = T * (100000.0 / p) ** 0.2857
    thv = th * (1 + 0.61 * np.where(np.isfinite(q), q, 0.0))
    out = {}
    m = np.where((z > 30) & (thv >= thv[0] + 0.5))[0]
    if m.size:
        i = m[0]
        out["parcel"] = float(np.interp(thv[0] + 0.5, [thv[i - 1], thv[i]], [z[i - 1], z[i]])) if i > 0 else float(z[i])
    else:
        out["parcel"] = np.nan
    out["sbi_top"] = np.nan
    if len(T) > 1 and T[1] > T[0]:
        j = 1
        while j + 1 < len(T) and T[j + 1] > T[j]:
            j += 1
        out["sbi_top"] = float(z[j])
    sel = [(i, i + 1) for i in range(len(z) - 1) if 200 <= 0.5 * (z[i] + z[i + 1]) <= 4000 and z[i + 1] - z[i] >= 30]
    if sel:
        g = [(th[b] - th[a]) / (z[b] - z[a]) for a, b in sel]
        a, b = sel[int(np.argmax(g))]
        out["th_grad"] = float(0.5 * (z[a] + z[b]))
        qs = [(a, b) for a, b in sel if np.isfinite(q[a]) and np.isfinite(q[b])]
        if qs:
            dq = [(q[b] - q[a]) / (z[b] - z[a]) for a, b in qs]
            a, b = qs[int(np.argmin(dq))]
            out["q_drop"] = float(0.5 * (z[a] + z[b]))
    out.setdefault("th_grad", np.nan)
    out.setdefault("q_drop", np.nan)
    out["n_lev_3km"] = int(np.sum(z <= 3000))
    return out


def read_derived(path: Path, start="2025-03-01", end="2026-12-31"):
    rows = []
    t_a, t_b = pd.Timestamp(start), pd.Timestamp(end)
    for line in open(path, encoding="ascii", errors="replace"):
        if not line.startswith("#"):
            continue
        y, m = int(line[13:17]), int(line[18:20])
        if not (t_a <= pd.Timestamp(year=y, month=m, day=1) <= t_b):
            continue
        d, h = int(line[21:23]), int(line[24:26])

        def f(a, b):
            v = line[a:b].strip()
            return float(v) if v and float(v) > -8888 else np.nan
        rows.append(dict(t_nominal=pd.Timestamp(year=y, month=m, day=d, hour=h),
                         igra_inv=f(49, 55), igra_mix=f(67, 73)))
    return pd.DataFrame(rows)


def tr40_alt():
    frames = []
    for f in sorted((H / "results" / "engine_days").glob("ALT-*-two_layer.xlsx")):
        frames.append(pd.read_excel(f, sheet_name="ALT_results").assign(src=f.name))
    for day in ("2026-11-01", "2026-11-02"):
        for f in sorted((ROOT / "November-2026" / day / "out").glob(f"ALT-{day}*.xlsx")):
            frames.append(pd.read_excel(f, sheet_name="ALT_results").assign(src=f.name))
    A = pd.concat(frames, ignore_index=True)
    A["Time"] = pd.to_datetime(A["Time"])
    keep = ["Time", "ALT_lower_m", "ALT_upper_m", "two_layer_kept", "PBL_m", "RL_top_m", "day_period", "ALT_MPL_m", "src"]
    return A[[c for c in keep if c in A.columns]].sort_values("Time").reset_index(drop=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    snd = {s["t_utc"]: s for s in read_igra(SONDE / "THM00048327-data-por.txt")}
    snd.update({s["t_utc"]: s for s in read_igra(SONDE / "THM00048327-data.txt")})     # 2026 year-to-date file
    snd = [snd[k] for k in sorted(snd)]
    M5 = pd.read_csv(H / "results" / "mpl_s5_year.csv", parse_dates=["Time"]).set_index("Time").sort_index()
    drv = read_derived(SONDE / "THM00048327-drvd.txt")
    A = tr40_alt()
    rows, gchk = [], []
    for s in snd:
        hz = heights(s["lv"])
        if hz is None:
            continue
        z, p, T, q, gph = hz
        gchk += list(gph)
        met = sonde_metrics(z, p, T, q)
        t_lt = s["t_utc"] + pd.Timedelta(hours=7) + pd.Timedelta(minutes=5)
        row = dict(t_local=t_lt, launch_local_h=(s["nominal_h"] + 7) % 24, **met)
        dd = drv[drv.t_nominal == s["t_utc"].round("6h")]
        if len(dd):
            row.update(igra_mix=dd.igra_mix.iloc[0], igra_inv=dd.igra_inv.iloc[0])
        if len(A):
            j = int(np.argmin(np.abs(A.Time - t_lt)))
            if abs(A.Time.iloc[j] - t_lt) <= pd.Timedelta(minutes=MATCH_MIN):
                row.update({k: A[k].iloc[j] for k in A.columns if k != "Time"}, tr40_time=A.Time.iloc[j])
        w = M5.loc[t_lt - pd.Timedelta(minutes=15): t_lt + pd.Timedelta(minutes=15)]
        w = w[~(w.cloud_base_km < 3.0)]
        if len(w):
            for c in ("ALT_lower_m", "ALT_upper_m", "PBL_m", "RL_top_m"):
                row[f"mpl_{c}"] = float(w[c].median())
            row["mpl_pbls_m"] = float(w.pbls_km.median()) * 1000.0
            row["mpl_team_pbl_m"] = float(w.team_pbl_km.median()) * 1000.0 if w.team_pbl_km.notna().any() else np.nan
            row["mpl_two_kept"] = float(w.two_layer_kept.mean())
        rows.append(row)
    D = pd.DataFrame(rows)
    D.to_csv(H / "results" / "radiosonde_pbl.csv", index=False, encoding="utf-8-sig")
    print(f"temperature soundings Mar 2025 - Nov 2026: {len(D)} (launch hours local: {D.launch_local_h.value_counts().to_dict()}) · "
          f"integrated - reported thickness between mandatory levels: median {np.median(gchk):+.1f} m (n {len(gchk)})")
    mm = D.get("mpl_ALT_upper_m", pd.Series(dtype=float)).notna()
    if mm.any():
        X = D[mm]
        print(f"\nMini-MPL S5 (Mar 2025 - May 2026, +/-15 min, no MPL cloud < 3 km): {len(X)} soundings matched")
        print("median sonde heights there (m AGL):", X[["parcel", "sbi_top", "th_grad", "q_drop", "igra_mix", "igra_inv"]].median().round(0).to_dict())
        print("| MPL top | − parcel | − igra_mix | − th_grad | − q_drop | Spearman with q_drop / th_grad |")
        print("|---|---|---|---|---|---|")
        for a in ("mpl_ALT_lower_m", "mpl_ALT_upper_m", "mpl_PBL_m", "mpl_RL_top_m", "mpl_pbls_m", "mpl_team_pbl_m"):
            cells = []
            for b in ("parcel", "igra_mix", "th_grad", "q_drop"):
                d = (X[a] - X[b]).dropna()
                cells.append(f"{np.median(d):+.0f} ({np.median(np.abs(d)):.0f}, n {len(d)})" if len(d) else "-")
            sp = [X[[a, b]].dropna().corr(method="spearman").iloc[0, 1] for b in ("q_drop", "th_grad")]
            print(f"| {a[4:]} | " + " | ".join(cells) + f" | {sp[0]:+.2f} / {sp[1]:+.2f} |")
        two = X[X.mpl_two_kept >= 0.5]
        if len(two):
            closer = np.where(np.abs(two.mpl_ALT_upper_m - two.q_drop) < np.abs(two.mpl_ALT_lower_m - two.q_drop), "upper", "lower")
            closer_p = np.where(np.abs(two.mpl_ALT_upper_m - two.parcel) < np.abs(two.mpl_ALT_lower_m - two.parcel), "upper", "lower")
            print(f"two-layer mornings ({len(two)}): the moisture top q_drop is nearer the upper top in "
                  f"{np.mean(closer == 'upper') * 100:.0f} %; the parcel mixed layer is nearer the lower top in "
                  f"{np.mean(closer_p == 'lower') * 100:.0f} %")
    print("levels below 3 km per sounding: median", int(D.n_lev_3km.median()))
    m = D.get("ALT_upper_m", pd.Series(dtype=float)).notna()
    print(f"matched to a TR40 profile (±{MATCH_MIN} min): {int(m.sum())} · by launch hour (local):",
          D[m].groupby("launch_local_h").size().to_dict())
    print("\nmedian sonde heights (m AGL) by launch hour, all soundings:")
    print(D.groupby("launch_local_h")[["parcel", "sbi_top", "th_grad", "q_drop", "igra_mix", "igra_inv"]].median().round(0).to_string())
    if not m.any():
        return
    M = D[m].copy()
    pairs = [("ALT_lower_m", "parcel"), ("ALT_lower_m", "sbi_top"), ("ALT_upper_m", "th_grad"), ("ALT_upper_m", "q_drop"),
             ("PBL_m", "parcel"), ("RL_top_m", "th_grad"), ("RL_top_m", "q_drop"), ("ALT_MPL_m", "th_grad"),
             ("ALT_MPL_m", "q_drop"), ("ALT_upper_m", "igra_mix"), ("ALT_lower_m", "igra_mix")]
    print("\nTR40 / MPL top − sonde height, median (median |Δ|, n) by launch hour (local):")
    for a, b in pairs:
        if a not in M or b not in M:
            continue
        cells = []
        for h, g in M.groupby("launch_local_h"):
            d = (pd.to_numeric(g[a], errors="coerce") - pd.to_numeric(g[b], errors="coerce")).dropna()
            cells.append(f"{h:02d}h {np.median(d):+.0f} ({np.median(np.abs(d)):.0f}, {len(d)})" if len(d) else f"{h:02d}h -")
        print(f"  {a:12s} − {b:8s}: " + " · ".join(cells))


if __name__ == "__main__":
    main()
