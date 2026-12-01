"""Roadmap S6, step 1: inventory of the Mini-MPL year + one-pass cache.

Reads the synced Teams folder (read-only; cloud-only files are skipped, never opened) and writes,
inside the repo only:
  results/mpl_inventory.csv         one row per local day: files, on this PC, first/last time, longest gap
  results/mpl_inventory_months.csv  per month: days, full days (>= 270 of 288), files missing
  cache_mpl/<YYYYMM>.npz            per month, profiles sorted by time, range cut at RMAX_KM:
      t_lt (local time, from the UTC file name + 7 h), r_km, copol_nrb, crosspol_nrb, copol_snr,
      crosspol_snr (resampled from range_raw like mpl_reader), depol (depolarization_ratio =
      volume delta_v), particle_type, pbls (10),
      clouds (10 x 3: base, core, top), T, Td, RH, P, WS, WD, rain, copol_bg, crosspol_bg,
      laser_energy, lidar_ratio, nc_file (source name, UTC)
The values are stored as read (float32), so the team method and our own ones can run from the
cache and give the same answers as from the .nc files.

  python tools/alt_lab/build_mpl_cache.py                 all months
  python tools/alt_lab/build_mpl_cache.py 202601 202604   chosen months
  python tools/alt_lab/build_mpl_cache.py --limit 300     quick test on the first files of each month
  python tools/alt_lab/build_mpl_cache.py 202611 --src "<root>/November-2026"
                                                          months the Teams folder does not have yet: the
                                                          Auto run day folders (<day>/mpl/*.nc, read-only;
                                                          months by local time, no inventory written)
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).parent
sys.path.insert(0, str(H))
from team_pblh import MPL_ROOT, GMT_OFFSET_H, is_local  # noqa: E402

RMAX_KM = 6.0                      # S5 needs 0.3-4 km plus the 4.5-5.5 km reference for R_att
FULL_DAY = 270                     # of 288 five-minute files
NAME = re.compile(r"MPL_5038_(\d{12})\.nc$")
PROF = ["copol_nrb", "crosspol_nrb", "copol_snr", "crosspol_snr", "depolarization_ratio"]
SCAL = {"T": "weather_outside_temperature", "Td": "weather_dew_point", "RH": "weather_outside_humidity",
        "P": "weather_barometric_pressure", "WS": "weather_wind_speed", "WD": "weather_wind_direction",
        "rain": "weather_rain_rate", "copol_bg": "copol_background", "crosspol_bg": "crosspol_background",
        "laser_energy": "laser_energy", "lidar_ratio": "lidar_ratio"}


def list_files(months=None, root=None):
    rows = []
    for dp, _, fn in os.walk(root or MPL_ROOT):
        for f in fn:
            m = NAME.match(f)
            if m and (not months or m.group(1)[:6] in months):
                p = Path(dp) / f
                rows.append((p, pd.Timestamp(m.group(1)) + pd.Timedelta(hours=GMT_OFFSET_H), is_local(p)))
    return pd.DataFrame(rows, columns=["path", "t_lt", "local"]).sort_values("t_lt").reset_index(drop=True)


def inventory(F: pd.DataFrame) -> None:
    F = F.assign(day=F.t_lt.dt.strftime("%Y-%m-%d"), month=F.t_lt.dt.strftime("%Y-%m"))
    rows = []
    for day, g in F.groupby("day"):
        gap = g.t_lt.diff().dt.total_seconds().div(60).max()
        rows.append(dict(day=day, files=len(g), on_pc=int(g.local.sum()), first=g.t_lt.min(), last=g.t_lt.max(),
                         longest_gap_min=round(gap, 0) if pd.notna(gap) else np.nan, full_day=len(g) >= FULL_DAY))
    D = pd.DataFrame(rows)
    D.to_csv(H / "results" / "mpl_inventory.csv", index=False, encoding="utf-8-sig")
    M = D.assign(month=D.day.str[:7]).groupby("month").agg(
        days=("day", "size"), full_days=("full_day", "sum"), files=("files", "sum"), on_pc=("on_pc", "sum"),
        first_day=("day", "min"), last_day=("day", "max"))
    M["files_not_on_pc"] = M.files - M.on_pc
    M.to_csv(H / "results" / "mpl_inventory_months.csv", encoding="utf-8-sig")
    print("== inventory (local days; a day = local date, files are 5 min)")
    print(M.to_string())


def read_one(path, keep):
    import netCDF4
    with netCDF4.Dataset(path) as ds:
        ds.set_auto_mask(False)
        r_nrb = np.asarray(ds["range_nrb"][:], float)
        r_raw = np.asarray(ds["range_raw"][:], float)

        def on_nrb(v):          # the SNRs live on range_raw: resample like mpl_reader does
            a = np.asarray(ds[v][0], float)
            if a.size == r_nrb.size:
                return a[keep].astype(np.float32)
            return np.interp(r_nrb, r_raw, a, left=np.nan, right=np.nan)[keep].astype(np.float32)
        prof = [on_nrb(v) for v in PROF]
        ptype = np.asarray(ds["particle_type"][0, keep], np.int8)
        pbls = np.asarray(ds["pbls"][0], np.float32)
        clouds = np.asarray(ds["clouds"][0], np.float32)
        sc = [float(np.ravel(ds[v][:])[0]) if v in ds.variables else np.nan for v in SCAL.values()]
        r = np.asarray(ds["range_nrb"][:], np.float32)
    return prof, ptype, pbls, clouds, sc, r


def build_month(month: str, F: pd.DataFrame, limit: int | None) -> None:
    import netCDF4
    G = F[(F.t_lt.dt.strftime("%Y%m") == month) & F.local]
    skipped = int(((F.t_lt.dt.strftime("%Y%m") == month) & ~F.local).sum())
    if limit:
        G = G.head(limit)
    if G.empty:
        print(f"{month}: nothing on this PC yet"); return
    with netCDF4.Dataset(G.path.iloc[0]) as ds:
        r0 = np.asarray(ds["range_nrb"][:], np.float32)
    keep = r0 <= RMAX_KM
    out = {k: [] for k in PROF + ["particle_type", "pbls", "clouds", "nc_file"] + list(SCAL)}
    t, bad, t0 = [], [], time.time()
    for p, tl in zip(G.path, G.t_lt):
        try:
            prof, ptype, pbls, clouds, sc, r = read_one(p, keep)
        except Exception as e:                      # a broken file is listed, not fatal
            bad.append((p.name, str(e)[:80])); continue
        if r.shape != r0.shape or np.nanmax(np.abs(r - r0)) > 1e-4:
            bad.append((p.name, "different range axis")); continue
        for k, v in zip(PROF, prof):
            out[k].append(v)
        out["particle_type"].append(ptype); out["pbls"].append(pbls); out["clouds"].append(clouds)
        for k, v in zip(SCAL, sc):
            out[k].append(v)
        out["nc_file"].append(p.name); t.append(tl)
    arr = {k: np.stack(v) if k in PROF + ["particle_type", "pbls", "clouds"] else np.asarray(v)
           for k, v in out.items()}
    arr["depol"] = arr.pop("depolarization_ratio")
    dst = H / "cache_mpl"
    dst.mkdir(exist_ok=True)
    name = f"{month}{'_test' if limit else ''}.npz"
    np.savez_compressed(dst / name, t_lt=np.array(t, dtype="datetime64[s]"), r_km=r0[keep], **arr)
    print(f"{month}: {len(t)} profiles cached ({skipped} cloud-only skipped, {len(bad)} unreadable) "
          f"in {time.time() - t0:.0f} s → {dst / name} ({(dst / name).stat().st_size / 1e6:.0f} MB)")
    if bad:
        pd.DataFrame(bad, columns=["file", "problem"]).to_csv(H / "results" / f"mpl_unreadable_{month}.csv",
                                                             index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("months", nargs="*", help="YYYYMM; default all")
    ap.add_argument("--limit", type=int, help="first N local files per month (writes <month>_test.npz)")
    ap.add_argument("--src", help="read .nc files from this folder instead of the Teams Level_1 folder")
    a = ap.parse_args()
    (H / "results").mkdir(exist_ok=True)
    if a.src:
        F = list_files(None, Path(a.src))
        if a.months:
            F = F[F.t_lt.dt.strftime("%Y%m").isin(a.months)].reset_index(drop=True)
    else:
        F = list_files(set(a.months) if a.months else None)
    print(f"{len(F)} files listed, {int(F.local.sum())} on this PC")
    if not a.limit and not a.src:
        inventory(F)
    for month in sorted(F.t_lt.dt.strftime("%Y%m").unique()):
        build_month(month, F, a.limit)
