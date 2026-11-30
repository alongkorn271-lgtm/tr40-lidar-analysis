"""Python port of the team's Mini-MPL PBLH Level-2 method ("PBLH (Macatangay et al., 2025)").

Source (read-only, never modified): the MATLAB scripts in the synced Teams folder
  <MPL_ROOT>/202604/Create_Level_02_PBLH_Data_v_02.m (+ _v_ChatGPT_02.m, haarcovtransfm.m,
  firstmlh.m, findtops.m, haarval.m)
The port keeps the MATLAB behaviour on purpose, quirks included, so it reproduces their CSV:
  * search ceiling from surface temperature:
      top = 0.5 + 2.0 * (T - T_min of the local day) / max over the batch (T - T_min)   [km]
  * Haar wavelet covariance on copol_nrb, 0 .. top, dilation 240 m, 30 m steps; take the max
    (strongest decrease); if it lies within 50 m of an edge, shrink that edge by 20 m and redo
  * findtops: entrainment zone at 40 % / 60 % of the max. Its refinement loop exits after the
    first pass (the "| bt(imaxi) - bt(imaxi-botindex)" term is truthy), and it indexes the
    FULL search range b with the position found in the SHRUNK window, so the reported height
    sits (number of bottom shifts) x 20 m below the actual maximum (>= 20 m, since the first
    pass always moves the bottom from 0 to 20 m)
  * PBL = movmean over 36 profiles (3 h of 5-min files), by index, NaN-including
Nothing here writes outside the repo.

  python tools/alt_lab/team_pblh.py                 validate against the April 2026 .mat + CSV
  python tools/alt_lab/team_pblh.py --month 202601  run one month (files on this PC only)
  python tools/alt_lab/team_pblh.py --cache         every month from cache_mpl/, batched by UTC month
Validated 2026-11-30 on 1–17 Apr 2026 (4,444 profiles): ceiling and per-profile heights identical,
3-h PBL identical up to .xx5 rounding ties, our .nc reading identical to MATLAB's inputs.
In April the indexing quirk put every height exactly 20 m below the wavelet maximum.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

def _mpl_root() -> Path:
    """The synced Teams folder of Mini-MPL Level_1 files (read-only): config "mpl_level1_dir" in
    auto_config.local.json if set, else <home>/OneDrive - NARIT/NARIT-CASR - Level_1."""
    import json
    try:
        cfg = json.load(open(Path(__file__).resolve().parents[2] / "auto_config.local.json", encoding="utf-8"))
        v = cfg.get("mpl_level1_dir")
    except (OSError, ValueError):
        v = None
    return Path(v) if v else Path.home() / "OneDrive - NARIT" / "NARIT-CASR - Level_1"


MPL_ROOT = _mpl_root()   # read-only
HIGH_KM, LOW_KM = 2.5, 0.5
DILATION_M, A0_M, STEP_M = 240.0, 40.0, 30.0
WINDOW_PROFILES = 36                     # 3 h of 5-min profiles
GMT_OFFSET_H = 7


# ----------------------------------------------------------------------------- MATLAB helpers
def colon(start: float, step: float, stop: float) -> np.ndarray:
    """MATLAB start:step:stop."""
    if step == 0 or (stop - start) / step < 0:
        return np.empty(0)
    n = int(np.floor((stop - start) / step + 1e-10)) + 1
    return start + step * np.arange(n)


def movmean_matlab(x, k: int) -> np.ndarray:
    """MATLAB movmean(x, k) with defaults: window [i - k//2, i + k - k//2 - 1] for even k
    (centred on the current and previous element), shrunk at the ends, any NaN -> NaN."""
    x = np.asarray(x, float)
    n = x.size
    before, after = (k // 2, k - k // 2 - 1) if k % 2 == 0 else ((k - 1) // 2, (k - 1) // 2)
    out = np.full(n, np.nan)
    for i in range(n):
        w = x[max(0, i - before):min(n, i + after + 1)]
        out[i] = np.nan if np.isnan(w).any() else w.mean()
    return out


def datenum_to_ts(dn) -> pd.DatetimeIndex:
    """MATLAB datenum -> timestamps (rounded to the second)."""
    dn = np.asarray(dn, float).ravel()          # datenum 719529 = 1970-01-01
    return pd.Timestamp("1970-01-01") + pd.to_timedelta(np.round((dn - 719529.0) * 86400.0), unit="s")


# ----------------------------------------------------------------------------- the method
def haar_wf(prf: np.ndarray, z: np.ndarray, a: float, b: np.ndarray) -> np.ndarray:
    """haarval for every b0 in b: (sum prf over b0-a/2 <= z < b0  -  sum over b0 < z <= b0+a/2) / a.
    A window holding a NaN gives NaN (the MATLAB loop adds it)."""
    w = a / 2.0
    p = np.asarray(prf, float)
    nan = np.isnan(p)
    cs = np.concatenate([[0.0], np.cumsum(np.where(nan, 0.0, p))])
    cn = np.concatenate([[0], np.cumsum(nan)])
    l1, l2 = np.searchsorted(z, b - w, "left"), np.searchsorted(z, b, "left")
    r1, r2 = np.searchsorted(z, b, "right"), np.searchsorted(z, b + w, "right")
    fun = ((cs[l2] - cs[l1]) - (cs[r2] - cs[r1])) / a
    fun[(cn[l2] - cn[l1]) + (cn[r2] - cn[r1]) > 0] = np.nan
    return fun


def _argmax_matlab(wf: np.ndarray):
    """MATLAB [m, i] = max(wf): NaN ignored, first index; all NaN -> (NaN, 0)."""
    if wf.size == 0:
        return None, None
    if np.isnan(wf).all():
        return np.nan, 0
    i = int(np.nanargmax(wf))
    return float(wf[i]), i


def firstmlh(prf, z, a, f, top, bottom):
    newmlh = bottom
    top = top - 50.0
    wf, b = np.empty(0), np.empty(0)
    while newmlh is not None and (newmlh <= bottom + 50.0 or newmlh >= top - 50.0):
        if newmlh >= top - 50.0:
            top -= 20.0
        elif newmlh <= bottom + 50.0:
            bottom += 20.0
        b = colon(bottom, f, top - f)
        wf = haar_wf(prf, z, a, b)
        m, i = _argmax_matlab(wf)
        if m is None or np.isnan(m):        # empty / all NaN: b(find(wf == max(wf))) is empty
            newmlh = None
        else:
            newmlh = float(b[i])
    return newmlh, wf


def findtops(prf, z, wf, a, a0, b):
    c1, c2 = 0.6, 0.4
    bt = b.copy()
    while a > a0:
        maxi, i = _argmax_matlab(wf)
        if maxi is None:
            raise ValueError("empty wavelet")
        topindex, wf6 = 1, wf[i]
        while wf6 > c1 * maxi and (i + 1) + topindex < wf.size:
            wf6 = wf[i + topindex]
            topindex += 1
        botindex, wf4 = 0, wf[i]
        while wf4 > c2 * maxi and (i + 1) - botindex > 1:
            botindex += 1
            wf4 = wf[i - botindex]
        a -= 20.0
        if bt[i + topindex] - bt[i] <= a0 or (bt[i] - bt[i - botindex]) != 0:
            break
        bt = bt[i - botindex + 1:i + topindex + 1]
        c1, c2 = c1 - 0.02, c2 + 0.02
        wf = haar_wf(prf, z, a, b[:bt.size])          # MATLAB recomputes on b(i), not bt(i)
    return float(bt[i - botindex]), float(bt[i]), float(bt[i + topindex])


def haarcovtransfm(prf, z_m, top_m, bottom_m=0.0):
    """(bot, mlh, top) in km for one profile; NaN where the MATLAB call would fail."""
    if not np.isfinite(top_m):                 # no temperature -> no ceiling (MATLAB: empty b -> catch -> NaN)
        return np.nan, np.nan, np.nan
    b = colon(bottom_m, STEP_M, top_m - STEP_M)
    try:
        newmlh, wf = firstmlh(prf, z_m, DILATION_M, STEP_M, top_m, bottom_m)
        if newmlh is None and wf.size == 0:
            raise ValueError("no window left")
        bot, mlh, top = findtops(prf, z_m, wf, DILATION_M, A0_M, b)
        return bot / 1000.0, mlh / 1000.0, top / 1000.0
    except (ValueError, IndexError):
        return np.nan, np.nan, np.nan


def temperature_ceiling_km(times_lt: pd.DatetimeIndex, T: np.ndarray) -> np.ndarray:
    """0.5 + 2.0 * (T - daily min) / max over the batch (T - daily min); days = local dates."""
    T = np.asarray(T, float)
    day = pd.DatetimeIndex(times_lt).normalize()
    min_T = pd.Series(T).groupby(day).transform("min").to_numpy()
    rng = np.nanmax(T - min_T)
    rng = 1.0 if not np.isfinite(rng) or rng == 0 else rng
    return LOW_KM + (HIGH_KM - LOW_KM) * (T - min_T) / rng


T_FILL_LIMITS = (-50.0, 70.0)    # outside = the station's fill value (-32768 on 5-13 Mar 2025)


def team_pblh(times_lt, T, range_km, nrb, alt=None, mask_fill=True) -> pd.DataFrame:
    """Run the method on one batch (their batches are one month). nrb: (n_profiles, n_range).
    mask_fill: temperatures outside T_FILL_LIMITS become NaN (MATLAB reads the raw -32768, which
    would wreck the ceiling scaling of the whole batch); those profiles come out NaN."""
    times_lt = pd.DatetimeIndex(times_lt)
    T = np.asarray(T, float)
    if mask_fill:
        T = np.where((T < T_FILL_LIMITS[0]) | (T > T_FILL_LIMITS[1]), np.nan, T)
    rk = np.asarray(range_km, np.float32).ravel()
    keep = rk <= HIGH_KM
    z = (rk[keep] * np.float32(1000.0)).astype(float)
    ceil_km = temperature_ceiling_km(times_lt, T)
    res = np.array([haarcovtransfm(np.asarray(nrb[i], float)[keep], z, ceil_km[i] * 1000.0)
                    for i in range(len(times_lt))])
    out = pd.DataFrame({"DateTime": times_lt, "ceiling_km": ceil_km, "MH_bot_km": res[:, 0],
                        "MH_km": res[:, 1], "MH_top_km": res[:, 2]})
    out["PBL_km"] = movmean_matlab(out.MH_km.to_numpy(), WINDOW_PROFILES)
    if alt is not None:
        out["ALT_km"] = np.asarray(alt, float)
    return out


def is_local(path) -> bool:
    """True when a OneDrive file is on this PC (not a cloud-only placeholder)."""
    import os
    try:
        a = os.stat(path).st_file_attributes
    except (OSError, AttributeError):
        return False
    return not (a & 0x400000 or a & 0x1000)       # RECALL_ON_DATA_ACCESS / OFFLINE


def read_nc_batch(files):
    """Inputs as the MATLAB script reads them: time (LT from the UTC file name), outside
    temperature, range_nrb, copol_nrb, pbls(1)."""
    import netCDF4
    import re
    t, T, nrb, alt, rk = [], [], [], [], None
    for f in files:
        m = re.search(r"_(\d{12})\.nc$", str(f))
        t.append(pd.Timestamp(m.group(1)) + pd.Timedelta(hours=GMT_OFFSET_H))
        with netCDF4.Dataset(f) as ds:
            ds.set_auto_mask(False)          # MATLAB netcdf.getVar does not mask fill values
            if rk is None:
                rk = np.asarray(ds["range_nrb"][:], np.float32)
            T.append(float(np.ravel(ds["weather_outside_temperature"][:])[0]))
            nrb.append(np.asarray(ds["copol_nrb"][:], np.float32).ravel())
            alt.append(float(np.ravel(ds["pbls"][:])[0]))
    return pd.DatetimeIndex(t), np.array(T), rk, np.vstack(nrb), np.array(alt)


# ----------------------------------------------------------------------------- April check
def validate_april(out_dir: Path) -> None:
    import netCDF4
    sys.stdout.reconfigure(encoding="utf-8")
    src = MPL_ROOT / "202604"
    csv = pd.read_csv(src / "NARIT-PBLH-Level_2_Release_03_20260401_0700-20260430_0700_LT.csv",
                      parse_dates=["DateTime"])
    with netCDF4.Dataset(src / "LiDAR202604_wBG.mat") as m:      # MATLAB 7.3 = HDF5, opened read-only
        get = lambda k: np.asarray(m[k][:], float)
        t = datenum_to_ts(get("SerialDateLiDAR"))
        T, top_mat = get("T").ravel(), get("TDMMAA_top").ravel()
        mh = {k: get(k).ravel() for k in ("MH_TDMMAA_bot", "MH_TDMMAA", "MH_TDMMAA_top")}
        nrb, rk, alt = get("NRB"), np.asarray(m["range_nrb"][:], np.float32).ravel(), get("ALT").ravel()
    print(f"April batch: {len(t)} profiles, {t.min()} → {t.max()} LT; CSV rows {len(csv)}")

    # 1. ceiling
    ceil_km = temperature_ceiling_km(t, T)
    print(f"1. temperature ceiling: max |Δ| {np.nanmax(np.abs(ceil_km - top_mat)) * 1000:.3g} m")

    # 2. one profile at a time, with their inputs (NRB, ceiling) from the .mat
    keep = rk <= HIGH_KM
    z = (rk[keep] * np.float32(1000.0)).astype(float)
    res = np.array([haarcovtransfm(nrb[i][keep], z, top_mat[i] * 1000.0) for i in range(len(t))])
    for j, k in enumerate(("MH_TDMMAA_bot", "MH_TDMMAA", "MH_TDMMAA_top")):
        a, b = res[:, j], mh[k]
        both = np.isfinite(a) & np.isfinite(b)
        same = np.abs(a - b) < 1e-6
        print(f"2. {k:14s}: identical {same[both].mean() * 100:6.2f} % of {both.sum()} · NaN ours/theirs "
              f"{int(np.isnan(a).sum())}/{int(np.isnan(b).sum())} · max |Δ| {np.nanmax(np.abs(a - b)) * 1000:.0f} m")
    bad = np.where(~(np.abs(res[:, 1] - mh["MH_TDMMAA"]) < 1e-6) & np.isfinite(mh["MH_TDMMAA"]))[0]
    if bad.size:
        print("   first differences:", [(str(t[i]), round(res[i, 1], 3), round(mh['MH_TDMMAA'][i], 3)) for i in bad[:5]])

    # 3. the 3-h mean against the CSV
    pbl = movmean_matlab(res[:, 1], WINDOW_PROFILES)
    c = csv.set_index("DateTime")
    ours = pd.Series(pbl, index=t.floor("min"))
    j = c.index.intersection(ours.index)
    d = np.abs(np.round(ours.loc[j].to_numpy() + 1e-12, 2) - c.loc[j, "PBL"].to_numpy())
    fin = np.isfinite(d)
    raw = np.abs(ours.loc[j].to_numpy() - c.loc[j, "PBL"].to_numpy())     # unrounded vs the printed value
    ties = (d >= 0.005) & (raw <= 0.005 + 1e-9)
    print(f"3. PBL (3-h mean, rounded like the CSV) vs CSV: rows matched {len(j)} · identical "
          f"{(d[fin] < 0.005).mean() * 100:.2f} % · the rest are .xx5 rounding ties: {int(ties.sum())} of "
          f"{int((d >= 0.005).sum())} (unrounded |Δ| ≤ 5 m in {(raw[fin] <= 0.005 + 1e-9).mean() * 100:.2f} %) · "
          f"ALT column identical {(np.abs(np.round(alt, 2) - c.loc[j, 'ALT'].to_numpy()) < 0.005).mean() * 100:.1f} %")

    # 4. our netCDF reading == their inputs (sample of the source files, read-only)
    files = [src / f"MPL_5038_{(ti - pd.Timedelta(hours=GMT_OFFSET_H)):%Y%m%d%H%M}.nc" for ti in t]
    local = np.array([is_local(f) for f in files])          # cloud-only files are left alone
    pick = np.where(local)[0]
    ii = pick[np.linspace(0, pick.size - 1, min(24, pick.size)).astype(int)] if pick.size else pick
    if not ii.size:
        print("4. reader check: none of the April source files is on this PC yet"); return
    tt, TT, rk2, nrb2, alt2 = read_nc_batch([files[i] for i in ii])
    print(f"4. reader check on {len(ii)} source files: copol_nrb max |Δ| {np.nanmax(np.abs(nrb2 - nrb[ii])):.2e} · "
          f"T max |Δ| {np.nanmax(np.abs(TT - T[ii])):.2e} · pbls max |Δ| {np.nanmax(np.abs(alt2 - alt[ii])):.2e} · "
          f"range max |Δ| {np.nanmax(np.abs(rk2 - rk)):.2e}")

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"DateTime": t, "ceiling_km": ceil_km, "MH_km_ours": res[:, 1], "MH_km_theirs": mh["MH_TDMMAA"],
                  "PBL_km_ours": pbl}).to_csv(out_dir / "april_2026_port_check.csv", index=False, encoding="utf-8-sig")
    print("written:", out_dir / "april_2026_port_check.csv")


def run_month(month: str, out_dir: Path) -> Path:
    """Run the method on one month of source files (their batch = one month, which sets the
    temperature scaling). Files still cloud-only are skipped and counted — run again once the
    month is fully on this PC, otherwise the ceiling scaling can differ from a full-month run."""
    src = MPL_ROOT / month
    files = sorted(src.rglob("MPL_5038_*.nc"))
    local = [f for f in files if is_local(f)]
    print(f"{month}: {len(files)} files, {len(local)} on this PC, {len(files) - len(local)} skipped (cloud-only)")
    t, T, rk, nrb, alt = read_nc_batch(local)
    res = team_pblh(t, T, rk, nrb, alt)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"team_pblh_{month}.csv"
    res.to_csv(out, index=False, encoding="utf-8-sig")
    print("written:", out)
    return out


def load_cache(cache_dir: Path):
    """All months of cache_mpl/ (build_mpl_cache.py) as one time-sorted set."""
    parts = [np.load(f) for f in sorted(cache_dir.glob("[0-9]" * 6 + ".npz"))]
    r_km = parts[0]["r_km"]
    t = np.concatenate([z["t_lt"] for z in parts])
    o = np.argsort(t, kind="stable")
    get = lambda k: np.concatenate([z[k] for z in parts])[o]
    return dict(t=pd.DatetimeIndex(t[o]), r_km=r_km, nrb=get("copol_nrb"), T=get("T"),
                alt=get("pbls")[:, 0], nc_file=get("nc_file"))


def run_cache(out_dir: Path, cache_dir: Path) -> pd.DataFrame:
    """Every month, batched like the MATLAB runs: one batch per source folder = UTC month of the
    file name (so the temperature scaling uses the same files as theirs would)."""
    import time
    C = load_cache(cache_dir)
    utc_month = np.array([str(n)[9:15] for n in C["nc_file"]])
    out_dir.mkdir(parents=True, exist_ok=True)
    allres = []
    for m in sorted(set(utc_month)):
        t0 = time.time()
        i = np.where(utc_month == m)[0]
        res = team_pblh(C["t"][i], C["T"][i], C["r_km"], C["nrb"][i], C["alt"][i])
        res.insert(1, "batch_utc_month", m)
        res.to_csv(out_dir / f"team_pblh_{m}.csv", index=False, encoding="utf-8-sig")
        allres.append(res)
        print(f"{m}: {len(i)} profiles in {time.time() - t0:.0f} s · MH NaN {res.MH_km.isna().sum()} · "
              f"PBL median {res.PBL_km.median():.2f} km · ALT (pbls) median {np.nanmedian(res.ALT_km):.2f} km", flush=True)
    A = pd.concat(allres, ignore_index=True)
    A.to_csv(out_dir / "team_pblh_all.csv", index=False, encoding="utf-8-sig")
    return A


def check_april_from_cache(cache_dir: Path) -> None:
    """End to end: the same files as the April .mat, read from the .nc (via the cache), through the
    port, against their CSV."""
    C = load_cache(cache_dir)
    csv = pd.read_csv(MPL_ROOT / "202604" / "NARIT-PBLH-Level_2_Release_03_20260401_0700-20260430_0700_LT.csv",
                      parse_dates=["DateTime"])
    sel = np.where((C["t"] >= csv.DateTime.min()) & (C["t"] <= csv.DateTime.max()))[0]
    res = team_pblh(C["t"][sel], C["T"][sel], C["r_km"], C["nrb"][sel], C["alt"][sel])
    c = csv.set_index("DateTime")
    ours = pd.Series(res.PBL_km.to_numpy(), index=res.DateTime.dt.floor("min"))
    j = c.index.intersection(ours.index)
    d = np.abs(np.round(ours.loc[j].to_numpy() + 1e-12, 2) - c.loc[j, "PBL"].to_numpy())
    raw = np.abs(ours.loc[j].to_numpy() - c.loc[j, "PBL"].to_numpy())
    print(f"April end-to-end (.nc -> cache -> port vs their CSV): profiles {len(sel)} (CSV {len(csv)}) · matched {len(j)} · "
          f"identical after rounding {(d < 0.005).mean() * 100:.2f} % · unrounded |Δ| ≤ 5 m {(raw <= 0.005 + 1e-9).mean() * 100:.2f} % · "
          f"ALT identical {(np.abs(np.round(res.ALT_km.to_numpy(), 2) - c.loc[j, 'ALT'].to_numpy()) < 0.005).mean() * 100:.1f} %")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--month", help="run one month folder, e.g. 202601 (default: the April 2026 check)")
    ap.add_argument("--cache", action="store_true", help="every month from cache_mpl/ (+ the April end-to-end check)")
    args = ap.parse_args()
    out = Path(__file__).parent / "results" / "team_pblh"
    if args.cache:
        cdir = Path(__file__).parent / "cache_mpl"
        check_april_from_cache(cdir)
        run_cache(out, cdir)
    elif args.month:
        run_month(args.month, out)
    else:
        validate_april(out)
