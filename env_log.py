"""Laser data log + all-sky status beside the raw files: read, match, and log the sky.

Two sources, both one CSV per local day under the team's laser-env-weather folder
(<env>/<Month-YYYY>-logs/):

  datalog_YYYYMMDD.csv  written every 5 min by the laser-control PC: STATUS (1 = firing,
                        0 = rest), QSDELAY (µs), DTEMF / LTEMF (diode / laser °C), overload,
                        ROOF_STATUS (ON = open, OFF = closed: the app stops the laser), in/out
                        temperature and RH. (In_RH jumps ~18 % per 5 min — not used.)
  skycam_YYYYMMDD.csv   written by `python env_log.py sky`: the AstroPark all-sky camera's
                        status (Clear / Cloudy) from weather.narit.or.th. The API only gives
                        the latest image, so the past cannot be fetched: the logger has to run
                        every 5 min (--loop, or Task Scheduler) for the days it should cover.

Every Licel file is matched to the row nearest the middle of its acquisition, within
MATCH_TOL_MIN, and the DCT-04-Log (experiment_log_sheet) shows it.

    python env_log.py sky                  # log the current sky status once
    python env_log.py sky --loop           # every 5 min on the local clock (:00, :05, …)
    python env_log.py show 2026-10-16      # the day's merged 5-min table
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FOLDER_NAME = "laser-env-weather"
LOCAL_UTC_H = 7                       # site clock (Licel names, the laser log) = UTC+7
MATCH_TOL_MIN = 5.0                   # both logs come every 5 min
WINDOW_PAD_S = 30.0                   # clock slack between the laser PC and the Licel PC
GRID_MIN = 5
SKY_API = "https://weather.narit.or.th/api/GetSkyCamera"
SKY_STATION = "astropark"
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
SKY_COLS = ["Date", "Time", "Timezone", "SkyStatus", "Score", "ImageTimeUTC", "PolledAt"]

FIRE_TEXT = {1: "ยิง", 0: "หยุด"}
# Weather station (WX_* columns of the data log; installed and tested 14 Nov 2026, readings
# from 11 Nov 14:38). Values the logger marks missing (-9990) are dropped.
WX_SRC = {"wx_airt": "WX_AirT_C", "wx_rh": "WX_RH", "wx_bp": "WX_BP_mbar", "wx_ws": "WX_WS_ms",
          "wx_gust": "WX_MaxWS_ms", "wx_wd": "WX_WindDir", "wx_rain": "WX_Rain_mm",
          "wx_slr": "WX_SlrFD_W", "wx_strikes": "WX_Strikes"}
WX_NEAREST = ("wx_airt", "wx_rh", "wx_bp", "wx_ws", "wx_gust", "wx_wd", "wx_slr")
RAIN_PAD_S = 60.0                     # rain / lightning counted over the acquisition ± this
NO_RETURN_MV = 1.0                    # ∥ analog peak below this = no laser return (auto_pipeline)
ROOF_TEXT = {"ON": "เปิด", "OFF": "ปิด", "N/A": "อ่านไม่ได้"}


# ---- where ----------------------------------------------------------------------------------
def _config_dir() -> Optional[Path]:
    try:
        cfg = json.loads((HERE / "auto_config.local.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    d = cfg.get("env_log_dir")
    return Path(d) if d else None


def locate(near=None, explicit=None) -> Optional[Path]:
    """The laser-env-weather folder: *explicit*, else a "laser-env-weather" folder beside
    one of *near*'s parents (the team layout: Polarization_Phase2/{Loop raw testing-2026,
    laser-env-weather}), else "env_log_dir" in auto_config.local.json."""
    if explicit:
        p = Path(explicit)
        return p if p.is_dir() else None
    if near is not None:
        for q in Path(near).resolve().parents:
            if (q / FOLDER_NAME).is_dir():
                return q / FOLDER_NAME
    p = _config_dir()
    return p if p is not None and p.is_dir() else None


def month_dir(env: Path, day) -> Path:
    t = pd.Timestamp(day)
    return Path(env) / f"{MONTHS[t.month - 1]}-{t.year}-logs"


def _files(env: Path, prefix: str, first, last) -> List[Path]:
    out = []
    d = pd.Timestamp(first).normalize()
    while d <= pd.Timestamp(last).normalize():
        out += sorted(Path(env).rglob(f"{prefix}_{d:%Y%m%d}*.csv"))   # + OneDrive conflict copies
        d += pd.Timedelta(days=1)
    return out


def _to_local(date_s: pd.Series, time_s: pd.Series, tz_s: Optional[pd.Series]) -> pd.Series:
    """Local (UTC+7) naive times from Date + Time + a "+07"-style zone column."""
    t = pd.to_datetime(date_s.astype(str) + " " + time_s.astype(str), errors="coerce")
    if tz_s is None:
        return t

    def hours(z) -> float:
        m = re.search(r"([+-])\s*(\d{1,2})(?::?(\d{2}))?", str(z))
        if not m:
            return float(LOCAL_UTC_H)
        h = int(m.group(2)) + int(m.group(3) or 0) / 60
        return h if m.group(1) == "+" else -h
    off = tz_s.map(hours)
    return t + pd.to_timedelta(LOCAL_UTC_H - off, unit="h")


# ---- reading ----------------------------------------------------------------------------------
def load_laser(env: Path, first, last) -> pd.DataFrame:
    """The laser data log rows of local days first..last (one day either side is read too,
    so a file just after midnight still finds its row)."""
    fs = _files(env, "datalog", pd.Timestamp(first) - pd.Timedelta(days=1), pd.Timestamp(last) + pd.Timedelta(days=1))
    frames = []
    for f in fs:
        try:
            frames.append(pd.read_csv(f, dtype=str, encoding="utf-8-sig", keep_default_na=False))
        except Exception:
            continue
    if not frames:
        return pd.DataFrame()
    R = pd.concat(frames, ignore_index=True)
    num = lambda c: pd.to_numeric(R[c], errors="coerce") if c in R else pd.Series(np.nan, index=R.index)
    L = pd.DataFrame({
        "time": _to_local(R["Date"], R["Time"], R.get("Timezone")),
        "fire": num("STATUS"),
        "qs": num("QSDELAY"),
        "dtemf": num("DTEMF"), "ltemf": num("LTEMF"),
        "overload": R.get("overload", pd.Series("", index=R.index)).astype(str).str.strip().str.lower().eq("true"),
        "roof": R.get("ROOF_STATUS", pd.Series("", index=R.index)).astype(str).str.strip().str.upper()
                 .replace("", np.nan),
        "out_t": num("Out_Temp(C)"), "out_rh": num("Out_RH(%)"), "in_t": num("In_Temp(C)"),
    })
    return L.dropna(subset=["time"]).sort_values("time").drop_duplicates("time").reset_index(drop=True)


def load_wx(env: Path, first, last) -> pd.DataFrame:
    """The weather station's records, timed by the station's OWN record time (WX_TimeStamp,
    local). The laser PC copies the latest record into each ~100 s row, so a row's own time
    is 16-75 s (median 45 s) after the record was taken (14-15 Nov 2026); a record read
    twice is kept once."""
    fs = _files(env, "datalog", pd.Timestamp(first) - pd.Timedelta(days=1), pd.Timestamp(last) + pd.Timedelta(days=1))
    frames = []
    for f in fs:
        try:
            frames.append(pd.read_csv(f, dtype=str, encoding="utf-8-sig", keep_default_na=False))
        except Exception:
            continue
    if not frames:
        return pd.DataFrame()
    R = pd.concat(frames, ignore_index=True)
    if "WX_TimeStamp" not in R:
        return pd.DataFrame()

    def num(c):
        v = pd.to_numeric(R[c], errors="coerce") if c in R else pd.Series(np.nan, index=R.index)
        return v.where(v > -9000)
    W = pd.DataFrame({"time": pd.to_datetime(R["WX_TimeStamp"], errors="coerce"),
                      **{k: num(c) for k, c in WX_SRC.items()}})
    W = W.dropna(subset=["time", "wx_airt"])
    return W.sort_values("time").drop_duplicates("time").reset_index(drop=True)


def has_wx(W: pd.DataFrame) -> bool:
    return not W.empty and "wx_airt" in W and W["wx_airt"].notna().any()


def _circ_mean(deg: pd.Series) -> float:
    """Mean wind direction (degrees) — the vector mean, so 350° and 10° average to 0°."""
    d = np.deg2rad(pd.to_numeric(deg, errors="coerce").dropna().to_numpy(float))
    if not d.size:
        return np.nan
    return float(np.rad2deg(np.arctan2(np.sin(d).mean(), np.cos(d).mean())) % 360)


def load_sky(env: Path, first, last) -> pd.DataFrame:
    fs = _files(env, "skycam", pd.Timestamp(first) - pd.Timedelta(days=1), pd.Timestamp(last) + pd.Timedelta(days=1))
    frames = []
    for f in fs:
        try:
            frames.append(pd.read_csv(f, dtype=str, encoding="utf-8-sig", keep_default_na=False))
        except Exception:
            continue
    if not frames:
        return pd.DataFrame()
    R = pd.concat(frames, ignore_index=True)
    S = pd.DataFrame({"time": _to_local(R["Date"], R["Time"], R.get("Timezone")),
                      "sky": R["SkyStatus"].fillna("").astype(str).str.strip()})
    S = S[S["sky"].ne("")]
    return S.dropna(subset=["time"]).sort_values("time").drop_duplicates("time").reset_index(drop=True)


# ---- matching ---------------------------------------------------------------------------------
def _nearest(centers: pd.Series, src: pd.DataFrame, cols: List[str], prefix: str) -> pd.DataFrame:
    out = pd.DataFrame(index=centers.index, columns=[prefix + "time"] + [prefix + c for c in cols])
    if src.empty or centers.dropna().empty:
        return out
    left = pd.DataFrame({"center": centers}).dropna().sort_values("center").reset_index()
    right = src.rename(columns={"time": "t"})[["t"] + cols].sort_values("t")
    m = pd.merge_asof(left, right, left_on="center", right_on="t", direction="nearest",
                      tolerance=pd.Timedelta(minutes=MATCH_TOL_MIN)).set_index("index")
    out.loc[m.index, prefix + "time"] = m["t"]
    for c in cols:
        out.loc[m.index, prefix + c] = m[c]
    return out


def _in_window(D: pd.DataFrame, L: pd.DataFrame):
    """Firing and roof as the samples taken DURING each file's acquisition say: the laser
    fires and the roof opens only for the acquisition (29 Oct 2026: one sample inside every
    5-min file reads 1/ON, the ones just outside 0/OFF), so the nearest sample can be a rest
    one. Firing = any sample inside reads 1; roof = ON if any inside reads ON. A file with
    no sample inside (shorter than the 5-min log step) gets neither."""
    pad = pd.Timedelta(seconds=WINDOW_PAD_S)
    end = D["end"]
    start = end - pd.to_timedelta(D["laser_s"].astype(float), unit="s")
    fire, roof = [], []
    for s, e in zip(start, end):
        inside = L[(L["time"] >= s - pad) & (L["time"] <= e + pad)]
        f = inside["fire"].dropna()
        fire.append(float(f.max()) if len(f) else np.nan)
        r = inside["roof"].dropna()
        roof.append("ON" if r.eq("ON").any() else (r.iloc[0] if len(r) else np.nan))
    return pd.Series(fire, index=D.index), pd.Series(roof, index=D.index, dtype=object)


def _wx_window(D: pd.DataFrame, L: pd.DataFrame):
    """Rain (mm) and lightning strikes the station recorded during each file's acquisition
    (± RAIN_PAD_S), by the station's own record times (load_wx): the sum of the records
    the data log copied, NaN when none falls there."""
    pad = pd.Timedelta(seconds=RAIN_PAD_S)
    end = D["end"]
    start = end - pd.to_timedelta(D["laser_s"].astype(float), unit="s")
    rain, strikes = [], []
    for s, e in zip(start, end):
        w = L[(L["time"] >= s - pad) & (L["time"] <= e + pad)]
        rain.append(float(w["wx_rain"].sum()) if len(w) else np.nan)
        strikes.append(float(w["wx_strikes"].sum()) if len(w) else np.nan)
    return pd.Series(rain, index=D.index), pd.Series(strikes, index=D.index)


def match(D: pd.DataFrame, env: Optional[Path]) -> pd.DataFrame:
    """D (experiment_log_sheet.read_folder) with env_* columns from the laser log and
    sky_status / sky_time from the all-sky log, matched at the middle of each file's
    acquisition. Columns stay empty where no row lies within MATCH_TOL_MIN."""
    D = D.copy()
    if env is None or D.empty:
        return D
    first, last = D["end"].min(), D["end"].max()
    L, S = load_laser(env, first, last), load_sky(env, first, last)
    D.attrs["env_dir"] = str(env)
    D.attrs["env_rows"] = (len(L), len(S))
    if L.empty and S.empty:
        return D
    centers = D["end"] - pd.to_timedelta(D["laser_s"].astype(float) / 2, unit="s")
    if not L.empty:
        # each value from its nearest sample that has one (the app leaves DTEMF/LTEMF blank
        # while firing, and QS reads "-" while disconnected)
        D["env_time"] = _nearest(centers, L, [], "env_")["env_time"]
        for c in ("qs", "dtemf", "ltemf", "overload", "out_t", "out_rh", "in_t"):
            D["env_" + c] = _nearest(centers, L.dropna(subset=[c]), [c], "env_")["env_" + c]
        for c in ("env_qs", "env_dtemf", "env_ltemf", "env_out_t", "env_out_rh", "env_in_t"):
            D[c] = pd.to_numeric(D[c], errors="coerce")
        D["env_fire"], D["env_roof"] = _in_window(D, L)
        W = load_wx(env, first, last)
        if has_wx(W):
            for c in WX_NEAREST:
                D["env_" + c] = pd.to_numeric(_nearest(centers, W.dropna(subset=[c]), [c], "env_")["env_" + c],
                                              errors="coerce")
            D["env_wx_rain"], D["env_wx_strikes"] = _wx_window(D, W)
            day0, day1 = D["end"].min().normalize(), D["end"].max().normalize() + pd.Timedelta(days=1)
            Wd = W[(W["time"] >= day0) & (W["time"] < day1)]
            wet = Wd[Wd["wx_rain"] > 0]
            D.attrs["wx_day"] = dict(rows=len(Wd), rain=float(Wd["wx_rain"].sum()), wet=len(wet),
                                     wet_first=wet["time"].min() if len(wet) else None,
                                     wet_last=wet["time"].max() if len(wet) else None,
                                     strikes=float(Wd["wx_strikes"].sum()))
    if not S.empty:
        M = _nearest(centers, S, ["sky"], "sky_")
        D["sky_time"], D["sky_status"] = M["sky_time"], M["sky_sky"]
    return D


def day_table(D: pd.DataFrame, env: Optional[Path]) -> pd.DataFrame:
    """The day's logs on a 5-min local grid (:00, :05, …): laser log + sky status, and
    which raw files ran in each slot. Only slots that have something are kept."""
    if env is None or D.empty:
        return pd.DataFrame()
    days = pd.date_range(D["end"].min().normalize(), D["end"].max().normalize(), freq="D")
    first, last = days[0], days[-1] + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    L, S = load_laser(env, first, last), load_sky(env, first, last)
    if L.empty and S.empty:
        return pd.DataFrame()
    g = pd.Timedelta(minutes=GRID_MIN)
    T = pd.DataFrame({"slot": pd.date_range(first, last, freq=f"{GRID_MIN}min")})
    if not L.empty:
        # the log now samples every ~100 s: summarise each 5-min slot instead of keeping
        # its last sample — firing/roof if any sample says so, means for the readings,
        # the strongest gust, the vector-mean wind direction, rain and strikes summed
        def roof_of(s):
            s = s.dropna()
            return "ON" if s.eq("ON").any() else (s.iloc[-1] if len(s) else np.nan)

        def total(s):
            return s.sum(min_count=1)
        agg = {"fire": "max", "qs": "last", "roof": roof_of, "dtemf": "mean", "ltemf": "mean",
               "overload": "max", "out_t": "mean", "out_rh": "mean", "in_t": "mean"}
        A = L.assign(slot=L["time"].dt.round(g)).groupby("slot").agg(
            {k: v for k, v in agg.items() if k in L}).reset_index()
        T = T.merge(A, on="slot", how="left")
        W = load_wx(env, first, last)
        if has_wx(W):                      # by the station's own record times
            wagg = {"wx_airt": "mean", "wx_rh": "mean", "wx_bp": "mean", "wx_ws": "mean", "wx_gust": "max",
                    "wx_wd": _circ_mean, "wx_rain": total, "wx_slr": "mean", "wx_strikes": total}
            B = W.assign(slot=W["time"].dt.round(g)).groupby("slot").agg(wagg).reset_index()
            T = T.merge(B, on="slot", how="left")
    if not S.empty:
        S = S.assign(slot=S["time"].dt.round(g)).drop_duplicates("slot", keep="last")
        T = T.merge(S[["slot", "sky"]], on="slot", how="left")
    start = D["end"] - pd.to_timedelta(D["laser_s"].astype(float), unit="s")
    T["files"] = [", ".join(D.loc[(start < s + g / 2) & (D["end"] >= s - g / 2), "file"].astype(str))
                  for s in T["slot"]]
    have = [c for c in ("fire", "qs", "roof", "sky", "wx_airt") if c in T]
    return T[T[have].notna().any(axis=1) | T["files"].ne("")].reset_index(drop=True)


def findings(D: pd.DataFrame) -> List[str]:
    """What the laser log and the sky status say about the day's files, one line each."""
    if "env_dir" not in D.attrs:
        return []
    nl, ns = D.attrs.get("env_rows", (0, 0))
    ok = D[~D["test"]] if "test" in D else D
    N = len(ok)
    F: List[str] = []
    if "env_time" not in D:
        F.append(f"ไม่มี data log ของเลเซอร์ในวันนี้ ({D.attrs['env_dir']})")
    else:
        hit = ok[ok["env_time"].notna()]
        F.append(f"data log เลเซอร์: จับคู่ได้ {len(hit)}/{N} ไฟล์ (แถวที่ใกล้กลางช่วงวัด ไม่เกิน {MATCH_TOL_MIN:g} นาที)")
        qs = hit["env_qs"].dropna()
        if len(qs):
            runs = (qs != qs.shift()).cumsum()
            parts = [f"{v:g} µs ({hit.loc[g.index, 'end'].min():%H:%M}–{hit.loc[g.index, 'end'].max():%H:%M})"
                     for (_, g), v in zip(qs.groupby(runs), qs.groupby(runs).first())]
            F.append("QS delay " + (parts[0].split(" (")[0] + " ทุกไฟล์" if len(parts) == 1
                                    else "เปลี่ยนระหว่างวัน: " + " → ".join(parts)))
        idle = hit[hit["env_fire"].eq(0) | hit["env_roof"].eq("OFF")]
        if len(idle):
            times = lambda fr: ", ".join(f"{t:%H:%M}" for t in fr["end"].head(6)) + (
                f" และอีก {len(fr) - 6} ไฟล์" if len(fr) > 6 else "")
            peak = pd.to_numeric(idle.get("par_peak_mv", pd.Series(np.nan, index=idle.index)), errors="coerce")
            dark, lit = idle[peak < NO_RETURN_MV], idle[peak >= NO_RETURN_MV]
            if len(dark):
                F.append(f"log บอกว่าเลเซอร์ไม่ได้ยิงหรือหลังคาปิดระหว่างวัด {len(dark)} ไฟล์: {times(dark)} "
                         "— และไฟล์เหล่านี้ไม่มีสัญญาณเลเซอร์จริง (ไม่ใช่ปัญหาของ recorder)")
            if len(lit):
                F.append(f"log บอกว่าเลเซอร์หยุดหรือหลังคาปิด แต่ไฟล์มีสัญญาณ {len(lit)} ไฟล์: {times(lit)} "
                         "— ตรวจนาฬิกาของเครื่องคุมเลเซอร์กับเครื่อง Licel")
            rest = idle[peak.isna()]
            if len(rest):
                F.append(f"log บอกว่าเลเซอร์หยุดหรือหลังคาปิดระหว่างวัด {len(rest)} ไฟล์: {times(rest)}")
        blind = ok[ok["env_time"].notna() & ok["env_fire"].isna()]
        if len(blind):
            F.append(f"{len(blind)} ไฟล์สั้นกว่ารอบบันทึก log (5 นาที) ไม่มีแถว log ระหว่างวัด — "
                     "บอกสถานะยิง/หลังคาไม่ได้")
        if hit["env_overload"].astype(bool).any():
            F.append(f"อุณหภูมิเลเซอร์เกินค่าที่ตั้ง (overload) {int(hit['env_overload'].astype(bool).sum())} ไฟล์ — "
                     f"DTEMF สูงสุด {hit['env_dtemf'].max():.1f} °C · LTEMF สูงสุด {hit['env_ltemf'].max():.1f} °C")
    wd = D.attrs.get("wx_day")
    if wd and "env_wx_airt" in D:
        w = ok[ok["env_wx_airt"].notna()]
        if len(w):
            def rng(c, f="{:.0f}"):
                return f"{f.format(w[c].min())}–{f.format(w[c].max())}"
            F.append(f"สถานีอากาศ ระหว่างวัด {len(w)}/{N} ไฟล์: อุณหภูมิ {rng('env_wx_airt', '{:.1f}')} °C · "
                     f"ความชื้น {rng('env_wx_rh')} % · ความกดอากาศ {w['env_wx_bp'].median():.0f} hPa · "
                     f"ลม {w['env_wx_ws'].median():.1f} m/s (กระโชกสูงสุด {w['env_wx_gust'].max():.1f} m/s)")
        wet = ok[pd.to_numeric(ok.get("env_wx_rain", pd.Series(np.nan, index=ok.index)), errors="coerce") > 0]
        if len(wet):
            F.append(f"ฝนตกระหว่างวัด {len(wet)} ไฟล์: " + ", ".join(
                f"{r['end']:%H:%M} ({r['env_wx_rain']:.2f} mm)" for _, r in wet.head(8).iterrows())
                + (f" และอีก {len(wet) - 8} ไฟล์" if len(wet) > 8 else "")
                + " — ฝนลดทอนสัญญาณ และหลังคาอาจปิด")
        elif wd["wet"]:
            F.append(f"สถานีอากาศวัดฝนได้ในวันนี้ {wd['wet']} ครั้ง ({wd['wet_first']:%H:%M}–{wd['wet_last']:%H:%M}, "
                     f"รวม ≈ {wd['rain']:.2f} mm) แต่ไม่ตรงกับช่วงที่วัด")
        else:
            F.append("สถานีอากาศ: ไม่มีฝนทั้งวัน")
        if wd["strikes"]:
            F.append(f"สถานีอากาศนับฟ้าผ่าได้ {wd['strikes']:.0f} ครั้งในวันนี้")
    if "sky_status" not in D:
        F.append("ไม่มีสถานะท้องฟ้า (all-sky) ของวันนี้"
                 + (" — กล้องดูย้อนหลังไม่ได้ ต้องเปิดตัวเก็บ (env_log.py sky) ไว้ตอนวัด" if ns == 0 else ""))
    else:
        st = ok["sky_status"].dropna()
        if len(st):
            cnt = st.value_counts()
            cloudy = ok[ok["sky_status"].astype(str).str.lower().eq("cloudy")]
            F.append("ท้องฟ้า (all-sky AstroPark): " + " · ".join(f"{k} {v}" for k, v in cnt.items())
                     + f" จาก {N} ไฟล์"
                     + (f" — Cloudy ตอน {', '.join(f'{t:%H:%M}' for t in cloudy['end'].head(8))}"
                        + (f" และอีก {len(cloudy) - 8} ไฟล์" if len(cloudy) > 8 else "") if len(cloudy) else ""))
    return F


# ---- the sky logger ---------------------------------------------------------------------------
def fetch_sky(station: str = SKY_STATION, timeout: float = 20.0) -> Dict:
    import requests
    r = requests.post(SKY_API, json={"station": station}, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    if not data:
        raise ValueError("the API returned no record")
    return data[0]


def log_sky_once(env: Path, station: str = SKY_STATION) -> str:
    """Append the camera's latest status to <env>/<Month-YYYY>-logs/skycam_<local date>.csv
    (skipped when that image is already there). Returns a line for the console."""
    rec = fetch_sky(station)
    t_utc = datetime.fromisoformat(str(rec["lastestTimestamp"]).replace("Z", "+00:00"))
    t_loc = t_utc.astimezone(timezone(timedelta(hours=LOCAL_UTC_H))).replace(tzinfo=None)
    path = month_dir(env, t_loc) / f"skycam_{t_loc:%Y%m%d}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    row = [f"{t_loc:%Y-%m-%d}", f"{t_loc:%H:%M:%S}", f"+{LOCAL_UTC_H:02d}", str(rec.get("SkyStatus") or ""),
           rec.get("Score", ""), f"{t_utc:%Y-%m-%dT%H:%M:%SZ}", f"{datetime.now():%Y-%m-%d %H:%M:%S}"]
    if path.exists():
        with open(path, newline="", encoding="utf-8-sig") as fh:
            if any(r and r[1] == row[1] and r[0] == row[0] for r in csv.reader(fh)):
                return f"{t_loc:%Y-%m-%d %H:%M:%S} {row[3]} (already logged)"
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(SKY_COLS)
        w.writerow(row)
    return f"{t_loc:%Y-%m-%d %H:%M:%S} {row[3] or '(no status)'} -> {path}"


def sky_loop(env: Path, station: str = SKY_STATION) -> None:
    """Log the sky status every GRID_MIN minutes on the local clock until Ctrl+C."""
    step = GRID_MIN * 60
    while True:
        try:
            print(log_sky_once(env, station), flush=True)
        except Exception as e:                          # a network hiccup: try again next slot
            print(f"{datetime.now():%Y-%m-%d %H:%M:%S} [WARN] {type(e).__name__}: {e}", flush=True)
        now = time.time()
        time.sleep(step - (now % step) + 5)             # 5 s after :00, :05, … (the camera saves on the minute)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sky", help="log the all-sky status (once, or --loop every 5 min)")
    s.add_argument("--dir", help="laser-env-weather folder (default: env_log_dir in auto_config.local.json)")
    s.add_argument("--loop", action="store_true")
    s.add_argument("--station", default=SKY_STATION)
    v = sub.add_parser("show", help="print a day's merged 5-min table")
    v.add_argument("day")
    v.add_argument("--dir")
    a = ap.parse_args(argv)
    env = locate(explicit=a.dir) if a.dir else _config_dir()
    if env is None or not Path(env).is_dir():
        raise SystemExit("No laser-env-weather folder: pass --dir or set env_log_dir in auto_config.local.json")
    if a.cmd == "sky":
        if a.loop:
            print(f"logging the {a.station} sky status every {GRID_MIN} min into {env} (Ctrl+C stops)", flush=True)
            try:
                sky_loop(Path(env), a.station)
            except KeyboardInterrupt:
                return 0
        print(log_sky_once(Path(env), a.station))
        return 0
    day = pd.Timestamp(a.day)
    fake = pd.DataFrame({"end": [day + pd.Timedelta(hours=12)], "laser_s": [0.0], "file": [""]})
    T = day_table(fake, Path(env))
    print(T.to_string(index=False) if len(T) else "no log rows for that day")
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    raise SystemExit(main())
