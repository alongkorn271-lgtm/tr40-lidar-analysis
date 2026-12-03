"""Build the DCT-04 style experiment log of a raw folder straight from the file headers.

A measurement day often mixes several settings (bin width, number of bins, shots). This
reads every Licel raw file, groups the files into setting blocks, and writes a sheet in
the layout of the LiDAR-DCT-04 case sheets: one row per file with what the recorder
actually used, plus the columns the operator fills in by hand (QS, laser energy, roof,
weather, humidity, person, note).

    python experiment_log_sheet.py "<raw folder>" [-o out.xlsx] [--case "C01-03"] [--qc]

``--qc`` adds the Raw QC measurements (analog peak, PMT current, background, usability)
and a summary sheet. The GUI's Raw QC step writes the same report (``write_report``)
from the check it has just run, as DCT-04-Log-<date>.xlsx beside its check sheet.

Running it again keeps what the operator typed: the yellow columns, a corrected HV, the
block descriptions, the testing conditions and the notes on the summary sheet are read
back from the previous copy, which is also kept in <out folder>/_backup/.
"""
from __future__ import annotations

import argparse
import math
import re
import shutil
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

import licel_binary_reader as lbr
import nrb_engine as ne

FONT = "Leelawadee UI"
THIN = Side(style="thin", color="808080")
BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)
LEFT = Alignment(horizontal="left", vertical="center", wrap_text=True)
NOWRAP = Alignment(horizontal="left", vertical="center", wrap_text=False)
HEAD_FILL = PatternFill("solid", fgColor="1F3864")
SUB_FILL = PatternFill("solid", fgColor="D9E1F2")
INPUT_FILL = PatternFill("solid", fgColor="FFF2CC")
AUTO_FILL = PatternFill("solid", fgColor="E2EFDA")     # a hand column filled in from the data log / all-sky
RUN_FILL = PatternFill("solid", fgColor="DDEBF7")      # a 5-min slot a raw file was recorded in
TEST_FILL = PatternFill("solid", fgColor="F2F2F2")
BLOCK_FILLS = ["C6EFCE", "DDEBF7", "FCE4D6", "E4DFEC", "FFF2CC"]   # one tint per setting block
MIN_SHOTS = 1500.0
# Shot rate. The header's laser-frequency field reads 0010, but the laser fires at 20 Hz:
# the shortest header windows are 120 s for 2401 shots and 299 s for 6001 (22 Sep 2026),
# and the operator's own log gives 2400 shots = 120 s and 6000 = 300 s.
LASER_HZ = 20.0
TEST_NOTE = "ไฟล์ทดสอบ (< 1500 shot)"
AUTO_FINDINGS_TITLE = "สิ่งที่ Raw QC พบ (อัตโนมัติ)"
MANUAL_NOTES_TITLE = "สิ่งที่ได้จากวันนี้ (กรอกเอง)"
MANUAL_NOTE_ROWS = 6
META_SHEET = "_auto"   # hidden: what the generator wrote, to tell it apart from hand edits
# Hardware changes the raw headers cannot show (local time, label). A file that started on or after a change
# belongs to a new setting block, because the calibrations differ across it (the 0.2 nm filter moved the
# molecular depolarization calibration C from ~2.7 to ~1.65 at once; tools/alt_lab/filter_check.py).
HARDWARE_CHANGES: List[Tuple[pd.Timestamp, str]] = [
    (pd.Timestamp("2026-12-01 18:30"), "filter0.2nm"),     # Alluxa 532.2-0.2 OD6 (CWL 532.2 nm, FWHM 0.2 nm) installed
]

TH_MONTHS = ["ม.ค.", "ก.พ.", "มี.ค.", "เม.ย.", "พ.ค.", "มิ.ย.", "ก.ค.", "ส.ค.", "ก.ย.", "ต.ค.", "พ.ย.", "ธ.ค."]


def read_folder(folder: Path, env="auto") -> pd.DataFrame:
    """Header facts of every readable raw file, sorted by acquisition end. The files are
    chosen like Raw QC chooses them (Licel-named first), so the acquisition program's
    temp.dat — a copy of a file already in the folder — is not logged twice.

    *env* is the laser-env-weather folder ("auto": found beside the raw folder's parents,
    see env_log.locate; None: not read). Its laser data log and all-sky status are matched
    to every file (env_* / sky_* columns), and the laser's QS delay is a setting like the
    recorder's: a change of QS starts a new setting block."""
    rows: List[Dict] = []
    for f in ne.glob_lidar_files(Path(folder), "*"):
        try:
            rf = lbr.parse_raw_file(f)
        except Exception:
            continue
        by = {m.device: m for m in rf.datasets}
        a, p = by.get("BT0"), by.get("BC0")
        b = by.get("BT1")
        if a is None:
            continue
        bw = float(a.binwidth_m)
        pre = int(round(ne.PRETRIGGER_TRACE_DISTANCE_M / bw))
        sig = int(a.ndata) - pre
        ts = ne.parse_licel_raw_timestamp(f.name)
        start = pd.to_datetime(rf.start_time, format="%d/%m/%Y %H:%M:%S", errors="coerce")
        stop = pd.to_datetime(rf.stop_time, format="%d/%m/%Y %H:%M:%S", errors="coerce")
        rows.append(dict(
            file=f.name, end=pd.Timestamp(ts) if ts is not None else stop,
            start=start, stop=stop,
            window_min=(stop - start).total_seconds() / 60.0 if pd.notna(start) and pd.notna(stop) else np.nan,
            shots=int(rf.shots), laser_s=int(rf.shots) / LASER_HZ,
            hv_par=int(a.hv), hv_perp=int(b.hv) if b else np.nan,
            bin_m=bw, pretrigger=pre, signal_bins=sig, total_bins=int(a.ndata),
            altitude_km=sig * bw / 1000.0,
            disc_mv=float(p.input_range) if p else np.nan,
            range_mv=float(a.input_range) * 1000.0,
        ))
    D = pd.DataFrame(rows)
    if D.empty:
        return D
    D = D.sort_values("end").reset_index(drop=True)
    if env is not None:
        import env_log
        D = env_log.match(D, env_log.locate(folder) if env == "auto" else env_log.locate(explicit=env))
    D["test"] = D["shots"] < MIN_SHOTS
    # a setting block = a run of files sharing the recorder configuration (and the laser's QS
    # delay when the data log has it; files the log misses take their neighbour's QS)
    key = D[["hv_par", "hv_perp", "bin_m", "total_bins", "disc_mv", "range_mv"]].astype(str).agg("|".join, axis=1)
    if "env_qs" in D and D["env_qs"].notna().any():
        key = key + "|qs" + D["env_qs"].ffill().bfill().astype(str)
    t0 = D["start"].fillna(D["stop"]) if "start" in D else D["stop"]
    D["hw"] = ""
    for when, label in sorted(HARDWARE_CHANGES):
        D.loc[t0 >= when, "hw"] = label
    key = key + "|hw" + D["hw"]
    D["block"] = (key != key.shift()).cumsum()
    # a block is only a real change of setting if some file in it is a measurement
    return D


def merge_qc(H: pd.DataFrame, Q: pd.DataFrame) -> pd.DataFrame:
    """The header table of every file with its Raw QC measurements and verdicts."""
    D = H.merge(Q[[c for c in Q.columns if c == "file" or c not in H.columns]], on="file", how="left")
    D["night"] = D["night"].eq(True)
    D.attrs.update(H.attrs)                 # which laser-env-weather folder was read
    return D


def _hv_text(par, perp):
    """One number when both PMTs share the HV, "par / perp" when they differ."""
    try:
        a = int(par)
    except (TypeError, ValueError):
        return None
    try:
        b = int(perp)
    except (TypeError, ValueError):
        return a
    return a if a == b else f"{a} / {b}"


def block_table(D: pd.DataFrame) -> pd.DataFrame:
    """One row per setting block: what was set and when it ran."""
    out = []
    for blk, g in D.groupby("block"):
        real = g[~g["test"]]
        shots = sorted(set(real["shots"].round(-2).astype(int))) if len(real) else []
        out.append(dict(
            block=int(blk), files=len(g), measurements=len(real), tests=int(g["test"].sum()),
            first=g["end"].min(), last=g["end"].max(),
            bin_m=g["bin_m"].iloc[0], pretrigger=int(g["pretrigger"].iloc[0]),
            signal_bins=int(g["signal_bins"].iloc[0]), total_bins=int(g["total_bins"].iloc[0]),
            altitude_km=g["altitude_km"].iloc[0], hv=int(g["hv_par"].iloc[0]), hv_perp=g["hv_perp"].iloc[0],
            disc_mv=g["disc_mv"].iloc[0], range_mv=g["range_mv"].iloc[0],
            shots=", ".join(str(s) for s in shots) if shots else "—",
            laser_s=", ".join(f"{s / LASER_HZ:.0f}" for s in shots) if shots else "—",
            cadence_min=round(float(real["end"].diff().dt.total_seconds().median() / 60), 0) if len(real) > 2 else np.nan,
        ))
    return pd.DataFrame(out)


def block_metrics(D: pd.DataFrame) -> pd.DataFrame:
    """Per setting block, the Raw QC numbers that say how the block went (needs --qc)."""
    out = []
    for blk, g in D[~D["test"]].groupby("block"):
        night = g[g["night"].fillna(False).astype(bool)] if "night" in g else g.iloc[0:0]

        def med(frame, col):
            return float(frame[col].median()) if col in frame and len(frame[col].dropna()) else np.nan
        out.append(dict(block=int(blk), files=len(g), night_files=len(night),
                        par_peak=med(g, "par_peak_mv"), perp_peak=med(g, "perp_peak_mv"),
                        pmt_max=float(g["par_pmt_uA"].max()) if "par_pmt_uA" in g else np.nan,
                        night_bg_par=med(night, "par_bg_photon_mhz"), night_bg_perp=med(night, "perp_bg_photon_mhz"),
                        night_snr5_perp=med(night, "perp_snr_5km"), snr3_par=med(g, "par_snr_3km"),
                        par_top_km=med(g, "par_top_m") / 1000, perp_top_km=med(g, "perp_top_m") / 1000,
                        clouds=int((g["G1"] == "WARN").sum()) if "G1" in g else 0))
    return pd.DataFrame(out)


# ---- Words the report writes by itself ------------------------------------------------
def thai_date(ts) -> str:
    t = pd.Timestamp(ts)
    return f"{t.day} {TH_MONTHS[t.month - 1]} {t.year + 543}"


def conditions_text(date, name: str = "", plan: Optional[Dict] = None) -> str:
    """The Testing Conditions line when the operator gives none: date, case, plan."""
    parts = [thai_date(date)] if date is not None and pd.notna(date) else []
    if name:
        parts.append(name)
    if plan:
        hp, hs = plan.get("hv_par", plan.get("hv")), plan.get("hv_perp", plan.get("hv"))
        hv = f"{hp}" if hp == hs else f"∥ {hp} / ⊥ {hs}"
        parts.append(f"แผน {plan.get('bin_m', 0):g} m · {plan.get('shots')} shot · HV {hv} V")
    return " · ".join(parts)


def _block_qs(D: pd.DataFrame, blk: int) -> Optional[float]:
    """The QS delay (µs) the laser log gives for a setting block, or None."""
    if "env_qs" not in D:
        return None
    q = pd.to_numeric(D.loc[D["block"] == blk, "env_qs"], errors="coerce").dropna()
    return float(q.mode().iloc[0]) if len(q) else None


def auto_block_notes(D: pd.DataFrame, B: pd.DataFrame,
                     presets: Optional[Dict[str, Optional[tuple]]] = None) -> Dict[int, str]:
    """Each setting block in words: its settings, the DCT-04 case it matches (presets:
    name -> (shots, bin m, HV, altitude km)) and what changed from the block before.
    The operator writes what the block was testing over it."""
    notes: Dict[int, str] = {}
    prev = None
    for _, b in B.iterrows():
        blk = int(b["block"])
        real = D[(D["block"] == blk) & ~D["test"]]
        hv = _hv_text(b["hv"], b["hv_perp"])
        parts = [f"{b['bin_m']:g} m · {int(b['total_bins'])} bin ({b['altitude_km']:.0f} km) · "
                 + (f"{b['shots']} shot" if len(real) else "ไฟล์ทดสอบเท่านั้น") + f" · HV {hv}"]
        qs = _block_qs(D, blk)
        if qs is not None:
            parts[0] += f" · QS {qs:g} µs"
        if len(real):
            shots = float(real["shots"].round(-2).mode().iloc[0])
            hits = [" · ".join(name.split(" · ")[:2]) + ("" if pl[2] == b["hv"] else " (HV ต่างจากแผน)")
                    for name, pl in (presets or {}).items()
                    if pl and abs(pl[1] - b["bin_m"]) < 1e-6 and abs(pl[0] - shots) <= 0.05 * pl[0]
                    and abs(pl[3] - b["altitude_km"]) <= 1.0]
            if hits:
                parts.append("ตรงกับ " + " / ".join(hits))
        if prev is not None:
            ch = []
            if abs(b["bin_m"] - prev["bin_m"]) > 1e-6:
                ch.append(f"bin {prev['bin_m']:g} → {b['bin_m']:g} m")
            if int(b["total_bins"]) != int(prev["total_bins"]):
                ch.append(f"{int(prev['total_bins'])} → {int(b['total_bins'])} bin "
                          f"({prev['altitude_km']:.0f} → {b['altitude_km']:.0f} km)")
            hv0 = _hv_text(prev["hv"], prev["hv_perp"])
            if hv0 != hv:
                ch.append(f"HV {hv0} → {hv} V")
            if abs(float(b["disc_mv"]) - float(prev["disc_mv"])) > 1e-6:
                ch.append(f"disc {prev['disc_mv']:g} → {b['disc_mv']:g} mV")
            if abs(float(b["range_mv"]) - float(prev["range_mv"])) > 0.5:
                ch.append(f"range {prev['range_mv']:.0f} → {b['range_mv']:.0f} mV")
            q0 = _block_qs(D, int(prev["block"]))
            if q0 is not None and qs is not None and q0 != qs:
                ch.append(f"QS {q0:g} → {qs:g} µs")
            parts.append(f"เปลี่ยนจากชุด {int(prev['block'])}: " + (", ".join(ch) if ch else "ค่าตั้งเดิม"))
        notes[blk] = " · ".join(parts)
        prev = b
    return notes


def _col(frame: pd.DataFrame, name: str) -> pd.Series:
    return frame[name] if name in frame else pd.Series(np.nan, index=frame.index)


def _med(frame: pd.DataFrame, name: str) -> float:
    s = pd.to_numeric(_col(frame, name), errors="coerce").dropna()
    return float(s.median()) if len(s) else np.nan


def _num(v: float, fmt: str = ".1f") -> str:
    return "–" if v is None or not np.isfinite(v) else format(v, fmt)


def _times(rows: pd.DataFrame, n: int = 6, extra: Optional[Callable] = None) -> str:
    items = [f"{r['end']:%H:%M}" + (f" ({extra(r)})" if extra else "")
             for _, r in rows.iterrows() if pd.notna(r.get("end"))]
    return ", ".join(items[:n]) + (f" และอีก {len(items) - n} ไฟล์" if len(items) > n else "")


def auto_findings(D: pd.DataFrame, *, summary: Optional[pd.DataFrame] = None,
                  score: Optional[Dict[str, int]] = None) -> List[str]:
    """What the Raw QC numbers of the day say, one line each, worst problems first."""
    import raw_quality_check as rq
    ok = D[~D["test"]]
    night, day = ok[ok["night"]], ok[~ok["night"]]
    N = len(ok)
    if not N:
        return ["ไม่มีไฟล์วัดจริง — ทุกไฟล์ต่ำกว่า 1500 shot"]
    F: List[str] = []
    if summary is not None and score is not None:
        scored = summary[summary["scored"]]
        bad = scored.loc[scored["status"] == rq.STATUS_FAIL, "item"].tolist()
        part = scored.loc[scored["status"] == rq.STATUS_PARTIAL, "item"].tolist()
        F.append(f"คะแนน Raw QC ผ่าน {score['passed']} / {score['total']} ข้อ"
                 + (" · ไม่ผ่าน: " + ", ".join(bad) if bad else "")
                 + (" · ผ่านบางส่วน: " + ", ".join(part) if part else ""))

    for ch, sym, peak, clip in (("par", "∥", "B1p", "B1cp"), ("perp", "⊥", "B1s", "B1cs")):
        n = int(_col(ok, peak).eq("FAIL").sum())
        if not n:
            continue
        txt = (f"analog {sym} เกินครึ่ง input range (> 250 mV) {n}/{N} ไฟล์ · "
               f"peak สูงสุด {_num(pd.to_numeric(_col(ok, f'{ch}_peak_mv'), errors='coerce').max(), '.0f')} mV")
        nc = int(_col(ok, clip).eq("FAIL").sum())
        if nc:
            top = pd.to_numeric(_col(ok, f"{ch}_clip_top_m"), errors="coerce").max()
            txt += f" · ชนเพดาน ADC สูงถึง {_num(top, '.0f')} m ใน {nc} ไฟล์ (เกินจุดเริ่มโปรไฟล์ {rq.MIN_RANGE_M:.0f} m)"
        if ch == "par":
            txt += " → ใส่ ND filter ที่ช่อง ∥ (ลด HV ไม่ช่วย เพราะ photon counting เสียก่อน)"
        F.append(txt)

    b3 = ok[_col(ok, "B3p").eq("FAIL") | _col(ok, "B3s").eq("FAIL")]
    if len(b3):
        pmt = pd.concat([pd.to_numeric(ok["par_pmt_uA"], errors="coerce"),
                         pd.to_numeric(ok["perp_pmt_uA"], errors="coerce")], axis=1).max(axis=1)
        r = ok.loc[pmt.idxmax()]
        F.append(f"กระแส PMT เกิน 100 µA {len(b3)} ไฟล์ · สูงสุด ∥ {_num(r['par_pmt_uA'], '.0f')} / "
                 f"⊥ {_num(r['perp_pmt_uA'], '.0f')} µA ตอน {r['end']:%H:%M} — แสงอาทิตย์กลางวัน "
                 "(ใช้ filter แคบลงหรือลด FOV)")
    c1 = ok[_col(ok, "C1p").isin(["WARN", "FAIL"]) | _col(ok, "C1s").isin(["WARN", "FAIL"])]
    if len(c1):
        F.append(f"background กลางวัน ≥ 10 MHz {len(c1)} ไฟล์ · สูงสุด "
                 f"∥ {_num(pd.to_numeric(c1['par_bg_photon_mhz'], errors='coerce').max(), '.0f')} / "
                 f"⊥ {_num(pd.to_numeric(c1['perp_bg_photon_mhz'], errors='coerce').max(), '.0f')} MHz — "
                 "photon อยู่เหนือช่วง toggle ใช้ glue ไม่ได้ (ใช้ gain ของกลางคืน)")

    if len(night):
        a, b = _med(night, "par_bg_photon_mhz"), _med(night, "perp_bg_photon_mhz")
        worst = np.nanmax([a, b]) if np.isfinite([a, b]).any() else np.nan
        lim = rq.CRITERIA["C2"]
        tail = ("" if not np.isfinite(worst)
                else f"ห้องมืดดี (เกณฑ์ ≤ {lim['pass_max']:g} MHz)" if worst <= lim["pass_max"]
                else f"สูงกว่าห้องมืด ({lim['pass_max']:g} MHz) — ตรวจแสงรบกวน (ไฟห้อง / จอคอมพิวเตอร์)"
                if worst <= lim["warn_max"]
                else f"เกิน {lim['warn_max']:g} MHz = มีแสงรบกวนในห้อง ปิดไฟห้องและจอคอมพิวเตอร์ (S9) แล้ววัดใหม่")
        F.append(f"background กลางคืน ({len(night)} ไฟล์) ∥ {_num(a, '.2f')} / ⊥ {_num(b, '.2f')} MHz"
                 + (f" — {tail}" if tail else ""))
        gp, gs = int(_col(night, "D1p").eq("PASS").sum()), int(_col(night, "D1s").eq("PASS").sum())
        dp, ds = _med(night, "par_gain_dev_pct"), _med(night, "perp_gain_dev_pct")
        F.append(f"ช่วง glue กลางคืน: ∥ {gp}/{len(night)} ไฟล์ · ⊥ {gs}/{len(night)} ไฟล์"
                 + (f" · gain ต่างจากค่าของเครื่อง median ∥ {_num(dp, '.0f')} % / ⊥ {_num(ds, '.0f')} % (เกณฑ์ ±5 %)"
                    if np.isfinite([dp, ds]).any() else ""))
    else:
        F.append("ไม่มีไฟล์กลางคืน (19:00–05:30) — เกณฑ์กลางคืน C2, D1, D2, E2, F1 ตรวจไม่ได้")

    cal = pd.to_numeric(_col(D, "day_cal_files"), errors="coerce").dropna()
    n_cal = int(cal.iloc[0]) if len(cal) else 0
    if n_cal:
        s = _med(night, "perp_snr_5km")
        F.append(f"คาลิเบรต δ ได้ {n_cal} ไฟล์"
                 + (f" · SNR ⊥ ที่ 4.5–5.5 km กลางคืน median {s:.1f} (เกณฑ์ ≥ 3)" if np.isfinite(s) else ""))
    else:
        F.append("วันนี้คาลิเบรต δ ไม่ได้ — ไม่มีไฟล์ที่ ⊥ มีสัญญาณถึง 4.5–5.5 km (SNR ≥ 1) ต้องใช้ C จากวันอื่น")

    reach = [f"{lab} ∥ {_num(_med(fr, 'par_top_m') / 1000)} / ⊥ {_num(_med(fr, 'perp_top_m') / 1000)} km"
             for lab, fr in (("กลางคืน", night), ("กลางวัน", day)) if len(fr)]
    if reach:
        F.append("สัญญาณใช้ได้ (SNR ≥ 3 ต่อ 30 m, median) ถึง " + " · ".join(reach))

    cl = ok[_col(ok, "G1").eq("WARN")]
    if len(cl):
        F.append(f"เจอเมฆต่ำกว่า 3 km {len(cl)} ไฟล์: "
                 + _times(cl, extra=lambda r: f"{_num(r.get('par_cloud_any_m', np.nan) / 1000)} km")
                 + " — ไม่ใช่ความผิดของเครื่อง แต่เหนือเมฆสัญญาณถูกลดทอน")
    tests = D[D["test"]]
    if len(tests):
        F.append(f"{TEST_NOTE} {len(tests)} ไฟล์: {_times(tests)} — ไม่นับในผล")
    a2 = ok[_col(ok, "A2").eq("FAIL")]
    if len(a2):
        why = sorted({x.strip() for t in _col(a2, "A2_note").dropna() for x in str(t).split(";") if x.strip()})
        F.append(f"header ไม่ตรงแผน {len(a2)}/{N} ไฟล์" + (f" ({'; '.join(why[:3])})" if why else "")
                 + " — ถ้าตั้งใจเปลี่ยนค่า ให้จดในหมายเหตุ ถ้าไม่ได้ตั้งใจ ตรวจ preset ACQ")
    off = sorted({str(h) for h in (_hv_text(a, b) for a, b in zip(ok["hv_par"], ok["hv_perp"]))
                  if h is not None and h != rq.CALIBRATED_HV})
    if off:
        F.append(f"HV ใน header ต่างจาก {rq.CALIBRATED_HV} V ที่ใช้วัดค่าคงที่ของเครื่อง ({', '.join(off)} V) — "
                 "glue gain สำรองและ dead time ใช้กับไฟล์เหล่านี้ไม่ได้ ต้องวัด gain จากช่วง glue ของคืนนั้น")
    return F


def file_reasons(D: pd.DataFrame) -> Dict[str, str]:
    """Per file, the Raw QC limitations particular to it (the day-wide ones are on the
    summary sheet), keyed by file name."""
    import raw_quality_check as rq
    if "use_nrb_reason" not in D:
        return {}
    dd = rq.day_decision(D)
    common = set(dd["nrb_common"]) | set(dd["delta_common"]) | {TEST_NOTE}
    out = {}
    for _, r in D.iterrows():
        parts: List[str] = []
        for txt in (r.get("use_nrb_reason"), r.get("use_delta_reason")):
            if not isinstance(txt, str):
                continue
            for x in (y.strip() for y in txt.split(";")):
                if x and x not in common and x not in parts:
                    parts.append(x)
        out[str(r["file"])] = "; ".join(parts)
    return out


# ---- Keeping what the operator typed -------------------------------------------------
def _norm(v) -> str:
    return " ".join(str("" if v is None else v).split())


def read_manual(path: Path) -> Dict:
    """What the operator typed into an earlier copy of the report: per-file yellow
    columns and a hand-corrected HV (by file name), block descriptions (by the block's
    start time), the testing conditions and the summary-sheet notes. Text the generator
    wrote itself (kept in the hidden _auto sheet) is not counted as typed."""
    out: Dict = {"files": {}, "blocks": {}, "conditions": None, "notes": []}
    path = Path(path)
    if not path.exists():
        return out
    try:
        wb = load_workbook(path, data_only=True)
    except Exception:
        return out
    meta: Dict[Tuple[str, str], str] = {}
    if META_SHEET in wb.sheetnames:
        for kind, key, val in wb[META_SHEET].iter_rows(min_row=1, max_col=3, values_only=True):
            meta[(str(kind), str(key))] = _norm(val)

    if "Log" in wb.sheetnames:
        ws = wb["Log"]
        cond = ws.cell(row=2, column=2).value
        auto = meta.get(("conditions", "B2"))
        if _norm(cond) and (auto is None or _norm(cond) != auto):
            out["conditions"] = str(cond)
        labels = {_norm(lab): key for lab, key, *_ in COLS + ENV_COLS + WX_COLS + QC_COLS}
        r = 1
        while r <= ws.max_row:
            a, b = ws.cell(row=r, column=1).value, ws.cell(row=r, column=2).value
            if _norm(a) == "ชุด" and _norm(b) == "ช่วงเวลา":            # the setting-block table
                r += 1
                while r <= ws.max_row and ws.cell(row=r, column=1).value not in (None, ""):
                    start = _norm(str(ws.cell(row=r, column=2).value or "").split("–")[0])
                    note = _norm(ws.cell(row=r, column=16).value)
                    if note and note != meta.get(("block", start)):
                        out["blocks"][start] = str(ws.cell(row=r, column=16).value).strip()
                    r += 1
                continue
            if _norm(a).startswith("Time of experiment"):               # the per-file table
                keys = {j: labels.get(_norm(ws.cell(row=r, column=j).value))
                        for j in range(1, ws.max_column + 1)}
                fcol = next((j for j, k in keys.items() if k == "file"), None)
                r += 1
                while fcol and r <= ws.max_row and ws.cell(row=r, column=fcol).value not in (None, ""):
                    kept = {}
                    fname = str(ws.cell(row=r, column=fcol).value)
                    for j, k in keys.items():
                        v = ws.cell(row=r, column=j).value
                        if k in MANUAL | {"hv_par"} and v not in (None, ""):
                            if k in MANUAL and _norm(v) == meta.get(("auto", f"{fname}|{k}")):
                                continue                    # filled in from the data log, not typed
                            kept[k] = v
                    if kept:
                        out["files"][fname] = kept
                    r += 1
                break
            r += 1

    if "สรุป (Summary)" in wb.sheetnames:
        ws = wb["สรุป (Summary)"]
        on = False
        for (v,) in ws.iter_rows(min_row=1, max_col=1, values_only=True):
            t = _norm(v)
            if t.startswith("สิ่งที่ได้จากวันนี้"):      # also the older sheets, where it held hand notes
                on = True
                continue
            if on and t:
                out["notes"].append(re.sub(r"^\d+\.\s*", "", str(v).strip()))
    return out


def auto_manual(row) -> Dict[str, object]:
    """What the laser data log, the weather station and the all-sky status say for a file's
    hand columns: QS (µs), roof, humidity (%: the station's, else the outside sensor's),
    weather (rain during the file from the station, the sky status). The operator's own
    entry always wins."""
    import env_log
    out: Dict[str, object] = {}
    if pd.notna(row.get("env_time")):
        qs = pd.to_numeric(row.get("env_qs"), errors="coerce")
        if pd.notna(qs):
            out["_qs"] = int(qs) if float(qs).is_integer() else float(qs)
        roof = str(row.get("env_roof") or "").upper()
        if roof in env_log.ROOF_TEXT:
            out["_roof"] = env_log.ROOF_TEXT[roof]
        rh = pd.to_numeric(row.get("env_wx_rh"), errors="coerce")
        if pd.isna(rh):
            rh = pd.to_numeric(row.get("env_out_rh"), errors="coerce")
        if pd.notna(rh):
            out["_humid"] = int(round(float(rh)))
    weather = []
    rain = pd.to_numeric(row.get("env_wx_rain"), errors="coerce")
    if pd.notna(rain):
        weather.append(f"ฝน {rain:.2f} mm" if rain > 0 else "ไม่มีฝน")
    sky = row.get("sky_status")
    if isinstance(sky, str) and sky.strip():
        weather.append(f"{sky.strip()} (all-sky)")
    if weather:
        out["_weather"] = " · ".join(weather)
    return out


def _has_wx(D: pd.DataFrame) -> bool:
    return "env_wx_airt" in D and pd.to_numeric(D["env_wx_airt"], errors="coerce").notna().any()


def _has_env(D: pd.DataFrame) -> bool:
    return "env_time" in D and D["env_time"].notna().any()


def write_env_sheet(wb: Workbook, D: pd.DataFrame) -> None:
    """The day's laser data log and sky status on the 5-min local grid, with the raw
    files recorded in each slot."""
    import env_log
    env = D.attrs.get("env_dir")
    T = env_log.day_table(D, Path(env)) if env else pd.DataFrame()
    if T.empty:
        return
    ws = wb.create_sheet("Data log (5 นาที)")
    ws.sheet_view.showGridLines = False
    wx = "wx_airt" in T and T["wx_airt"].notna().any()
    ws["A1"] = (f"Data log เครื่องเลเซอร์" + (" + สถานีอากาศ" if wx else "") + " + สถานะท้องฟ้า (all-sky) "
                f"ทุก {env_log.GRID_MIN} นาที — {D['end'].min():%d/%m/%Y}")
    _style(ws["A1"], bold=True, size=12, align=NOWRAP, border=False)
    ws["A2"] = (f"ที่มา: {env} · แถวสีฟ้า = มีไฟล์ raw วัดในช่วงนั้น · แต่ละช่อง {env_log.GRID_MIN} นาทีสรุปจากทุกแถว "
                "log ในช่องนั้น (ค่าเฉลี่ย · ลมกระโชก = สูงสุด · ฝน = รวม · ยิง/หลังคาเปิด = มีแถวใดแถวหนึ่ง)")
    _style(ws["A2"], size=8, align=NOWRAP, border=False)
    spec = [("เวลา", "slot", 13, "dd/mm hh:mm"), ("เลเซอร์", "fire", 8, None), ("QS (µs)", "qs", 8, "0"),
            ("หลังคา", "roof", 8, None), ("DTEMF (°C)", "dtemf", 9, "0.00"), ("LTEMF (°C)", "ltemf", 9, "0.00"),
            ("overload", "overload", 8, None), ("อุณหภูมินอกห้อง (°C)", "out_t", 10, "0.0"),
            ("ความชื้นนอกห้อง (%)", "out_rh", 10, "0.0")]
    if wx:
        spec += [("อากาศ (°C)\nสถานี", "wx_airt", 9, "0.0"), ("ความชื้น (%)\nสถานี", "wx_rh", 9, "0"),
                 ("ความกดอากาศ\n(hPa)", "wx_bp", 10, "0.0"), ("ลม (m/s)", "wx_ws", 8, "0.0"),
                 ("ลมกระโชก\n(m/s)", "wx_gust", 9, "0.0"), ("ทิศลม (°)", "wx_wd", 8, "0"),
                 ("ฝน (mm)", "wx_rain", 8, "0.00"), ("แสงอาทิตย์\n(W/m²)", "wx_slr", 10, "0"),
                 ("ฟ้าผ่า\n(ครั้ง)", "wx_strikes", 8, "0")]
    spec += [("ท้องฟ้า (all-sky)", "sky", 12, None), ("ไฟล์ raw", "files", 40, None)]
    r = 4
    for j, (lab, key, w, _) in enumerate(spec, start=1):
        _style(ws.cell(row=r, column=j, value=lab), bold=True, fill=HEAD_FILL, color="FFFFFF")
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.row_dimensions[r].height = 30
    for i, row in T.iterrows():
        run = bool(row.get("files"))
        logged = "fire" in T and pd.notna(row.get("fire"))
        for j, (lab, key, w, fmt) in enumerate(spec, start=1):
            v = row.get(key)
            if key == "slot":
                v = v.to_pydatetime()
            elif key == "fire":
                v = env_log.FIRE_TEXT.get(int(v)) if pd.notna(v) else None
            elif key == "roof":
                v = env_log.ROOF_TEXT.get(str(v).upper(), v) if isinstance(v, str) and v else None
            elif key == "overload":
                v = ("ใช่" if bool(v) else "-") if logged else None
            elif key == "files":
                v = v or None
            elif isinstance(v, float) and not np.isfinite(v):
                v = None
            elif isinstance(v, (np.integer, np.floating)):
                v = v.item()
            _style(ws.cell(row=r + 1 + i, column=j, value=v),
                   fill=RUN_FILL if run else None, fmt=fmt, align=LEFT if key == "files" else CENTER,
                   bold=(key == "sky" and str(v).lower() == "cloudy"))
    ws.freeze_panes = ws.cell(row=r + 1, column=2)
    ws.auto_filter.ref = f"A{r}:{get_column_letter(len(spec))}{r + len(T)}"
    _print_setup(ws, title_rows=f"{r}:{r}")


# ---- Sheets ----------------------------------------------------------------------------
def _style(c, *, bold=False, size=9, fill=None, color="000000", align=CENTER, border=True, fmt=None):
    c.font = Font(name=FONT, size=size, bold=bold, color=color)
    # Thai text and ∥/⊥ in one cell: Excel drops the symbols unless they get their own run
    from raw_quality_sheet import _has_thai, _rich, SYMBOLS
    v = c.value
    if isinstance(v, str) and not v.startswith("=") and _has_thai(v) and any(x in v for x in SYMBOLS):
        c.value = _rich(v, bold=bold, size=size, color=color)
    c.alignment = align
    if fill is not None:
        c.fill = fill
    if border:
        c.border = BOX
    if fmt:
        c.number_format = fmt


def _lines(text, chars_per_line: float) -> int:
    return max(1, math.ceil(len(str(text or "")) / max(chars_per_line, 1.0)))


def _print_setup(ws, title_rows: Optional[str] = None) -> None:
    """A4 landscape, one page wide: the log is signed on paper (Report / Checked / Approved)."""
    ws.page_setup.orientation = "landscape"
    ws.page_setup.paperSize = ws.PAPERSIZE_A4
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_margins.left = ws.page_margins.right = 0.4
    ws.page_margins.top = ws.page_margins.bottom = 0.5
    if title_rows:
        ws.print_title_rows = title_rows


# widths as the operator left them in the 22 Sep 2026 log (time, HV and input-range columns widened)
COLS = [
    ("Time of experiment\n(สิ้นสุด)", "end", 20.33, "dd/mm hh:mm"),
    ("ช่วงบันทึก (header)", "_window", 20, None),
    ("นาที", "window_min", 6, "0"),
    ("ไฟล์", "file", 16, None),
    ("ชุดค่าตั้ง", "block", 8, "0"),
    ("Signal (QS)\nP&S channel", "_qs", 10, None),
    ("พลังงานเลเซอร์ (mJ)", "_energy", 11, None),
    ("Applied PMT (V)\nP&S channel", "hv_par", 34.11, "0"),
    ("ND filter (OD)\nช่อง ∥", "_nd", 10, None),
    ("Bin Range (m)", "bin_m", 10, "0.00"),
    ("Pretrigger (bin)", "pretrigger", 10, "0"),
    ("signal (bin)", "signal_bins", 9, "0"),
    ("Total (bin)", "total_bins", 9, "0"),
    ("Altitude (km)", "altitude_km", 10, "0.0"),
    ("laser time (s)", "laser_s", 10, "0"),
    ("Shot (pulse)", "shots", 10, "0"),
    ("Discriminator (mV)", "disc_mv", 11, "0.0000"),
    ("Input range (mV)", "range_mv", 18.66, "0"),
    ("Sliding roof", "_roof", 10, None),
    ("สภาพอากาศ / % ฝน", "_weather", 13, None),
    ("ความชื้น", "_humid", 9, None),
    ("ผู้รับผิดชอบ", "_person", 11, None),
    ("หมายเหตุ", "_note", 34, None),
]
MANUAL = {"_qs", "_energy", "_nd", "_roof", "_weather", "_humid", "_person", "_note"}
# from the laser-control PC's data log (env_log), shown when the day has one
WX_COLS = [("อากาศ (°C)\nสถานี", "env_wx_airt", 8, "0.0"), ("ลม (m/s)\nสถานี", "env_wx_ws", 8, "0.0"),
           ("ฝน (mm)\nระหว่างวัด", "env_wx_rain", 9, "0.00")]
ENV_COLS = [("เลเซอร์\n(data log)", "_fire", 9, None), ("DTEMF (°C)", "env_dtemf", 8, "0.0"),
            ("LTEMF (°C)", "env_ltemf", 8, "0.0"), ("อุณหภูมินอก (°C)", "env_out_t", 10, "0.0")]
QC_COLS = [("∥ peak (mV)", "par_peak_mv", 10, "0"), ("⊥ peak (mV)", "perp_peak_mv", 10, "0"),
           ("∥ PMT (µA)", "par_pmt_uA", 10, "0"), ("⊥ PMT (µA)", "perp_pmt_uA", 10, "0"),
           ("∥ bg (MHz)", "par_bg_photon_mhz", 10, "0.00"), ("⊥ bg (MHz)", "perp_bg_photon_mhz", 10, "0.00"),
           ("∥ ถึง (km)", "_ptop", 9, "0.0"), ("⊥ ถึง (km)", "_stop", 9, "0.0"),
           ("NRB / PBL", "_use_nrb", 14, None), ("δ", "_use_delta", 14, None),
           ("Raw QC: เฉพาะไฟล์นี้", "_why", 44, None)]
SUMMARY_WIDTHS = [8, 23.66, 21.55, 46, 12, 12, 13, 13, 13, 15, 11, 11, 12]


def write_sheet(D: pd.DataFrame, out: Path, *, case: str = "", folder: str = "", qc: bool = False,
                block_notes: Optional[Dict[int, str]] = None, file_notes: Optional[Dict[str, str]] = None,
                findings: Optional[List[str]] = None, notes: Optional[List[str]] = None,
                manual: Optional[Dict] = None, meta: Optional[Dict[Tuple[str, str], str]] = None) -> None:
    """Write the log. ``findings`` are the summary's automatic lines, ``notes`` the
    operator's; ``manual`` (from read_manual) refills the hand-typed cells; ``meta`` is
    what the generator wrote itself, stored hidden for the next run."""
    B = block_table(D)
    block_notes = block_notes or {}
    file_notes = file_notes or {}
    kept = (manual or {}).get("files", {})
    reasons = file_reasons(D) if qc else {}
    meta = dict(meta or {})
    wb = Workbook(); ws = wb.active; ws.title = "Log"
    ws.sheet_view.showGridLines = False
    cols = (COLS + (ENV_COLS if _has_env(D) else []) + (WX_COLS if _has_wx(D) else [])
            + (QC_COLS if qc else []))
    n_col = len(cols)

    def hdr(r, c, text, span=1, bold=True, fill=None):
        _style(ws.cell(row=r, column=c, value=text), bold=bold, fill=fill, align=LEFT)
        if span > 1:
            ws.merge_cells(start_row=r, start_column=c, end_row=r, end_column=c + span - 1)
            for k in range(c, c + span):
                ws.cell(row=r, column=k).border = BOX

    date_txt = f"{D['end'].min():%d-%b-%y}" if len(D) else ""
    hdr(1, 1, "Project :"); hdr(1, 2, "polarization system optimization", span=6, bold=False)
    hdr(1, n_col - 1, "Ref:"); hdr(1, n_col, "LiDAR-DCT-04")
    hdr(2, 1, "Testing Conditions :"); hdr(2, 2, case or "ดูชุดค่าตั้งด้านล่าง", span=12, bold=False)
    hdr(2, n_col - 1, "Date:"); hdr(2, n_col, date_txt)
    hdr(3, 1, "Raw folder :"); hdr(3, 2, folder, span=n_col - 2, bold=False)

    # ---- settings blocks -------------------------------------------------------------
    r = 5
    _style(ws.cell(row=r, column=1, value="ชุดค่าตั้งที่ใช้ในวันนี้ (แยกอัตโนมัติจาก header)"),
           bold=True, size=11, align=NOWRAP, border=False)
    r += 1
    bh = ["ชุด", "ช่วงเวลา", "ไฟล์วัด", "ไฟล์ทดสอบ", "Bin (m)", "Pretrigger", "signal", "Total",
          "Altitude (km)", "Shot", "laser time (s)", "ทุกๆ (นาที)", "HV (V)", "Disc (mV)", "Range (mV)",
          "ทดลองอะไร"]
    for j, h in enumerate(bh, start=1):
        _style(ws.cell(row=r, column=j, value=h), bold=True, fill=HEAD_FILL, color="FFFFFF")
    note_end = min(16 + 6, n_col)
    note_chars = sum(w for _, _, w, _ in cols[15:note_end]) * 0.9
    for i, row in B.iterrows():
        rr = r + 1 + i
        vals = [int(row["block"]), f"{row['first']:%H:%M} – {row['last']:%H:%M}", int(row["measurements"]),
                int(row["tests"]), row["bin_m"], row["pretrigger"], row["signal_bins"], row["total_bins"],
                round(row["altitude_km"], 1), row["shots"], row["laser_s"],
                None if not np.isfinite(row["cadence_min"]) else row["cadence_min"],
                _hv_text(row["hv"], row["hv_perp"]), row["disc_mv"], row["range_mv"]]
        fill = PatternFill("solid", fgColor=BLOCK_FILLS[(int(row["block"]) - 1) % len(BLOCK_FILLS)])
        note = block_notes.get(int(row["block"]), "")
        vals.append(note)
        for j, v in enumerate(vals, start=1):
            _style(ws.cell(row=rr, column=j, value=v), fill=fill if j == 1 else INPUT_FILL if j == 16 else None,
                   bold=(j == 1), align=LEFT if j == 16 else CENTER,
                   fmt="0.00" if j == 5 else ("0.0" if j == 9 else None))
        ws.merge_cells(start_row=rr, start_column=16, end_row=rr, end_column=note_end)
        for k in range(16, note_end + 1):
            ws.cell(row=rr, column=k).border = BOX
        ws.row_dimensions[rr].height = max(15.0, 13.0 * _lines(note, note_chars))
    r += len(B) + 2

    # ---- per-file rows ---------------------------------------------------------------
    for j, (label, key, w, fmt) in enumerate(cols, start=1):
        _style(ws.cell(row=r, column=j, value=label), bold=True,
               fill=INPUT_FILL if key in MANUAL else HEAD_FILL,
               color="000000" if key in MANUAL else "FFFFFF")
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.row_dimensions[r].height = 34
    first = r + 1
    for i, row in D.iterrows():
        rr = first + i
        mine = kept.get(str(row["file"]), {})
        autos = auto_manual(row)
        blk_fill = PatternFill("solid", fgColor=BLOCK_FILLS[(int(row["block"]) - 1) % len(BLOCK_FILLS)])
        for j, (label, key, w, fmt) in enumerate(cols, start=1):
            hand = from_log = False
            if key == "_window":
                v = (f"{row['start']:%H:%M:%S} – {row['stop']:%H:%M:%S}"
                     if pd.notna(row["start"]) and pd.notna(row["stop"]) else "")
            elif key == "_note":
                hhmm = f"{row['end']:%H:%M}" if pd.notna(row["end"]) else ""
                v = mine.get("_note", "; ".join(x for x in [file_notes.get(hhmm, ""),
                                                            TEST_NOTE if row["test"] else ""] if x))
            elif key == "hv_par":
                v = _hv_text(row["hv_par"], row.get("hv_perp"))
                if "hv_par" in mine and _norm(mine["hv_par"]) != _norm(v):
                    v, hand = mine["hv_par"], True       # the operator's HV: the header missed a change
            elif key == "_why":
                v = reasons.get(str(row["file"])) or None
            elif key in ("_ptop", "_stop", "_use_nrb", "_use_delta"):
                src = {"_ptop": "par_top_m", "_stop": "perp_top_m",
                       "_use_nrb": "use_nrb", "_use_delta": "use_delta"}[key]
                v = row.get(src)
                if key in ("_ptop", "_stop"):
                    v = None if v is None or not np.isfinite(v) or row["test"] else float(v) / 1000
                elif isinstance(v, str):
                    v = {"USABLE": "ใช้ได้", "LIMITED": "ใช้ได้มีข้อจำกัด", "UNUSABLE": "ใช้ไม่ได้"}.get(v, v)
                else:
                    v = None
            elif key == "_fire":
                import env_log
                f = row.get("env_fire")
                v = env_log.FIRE_TEXT.get(int(f)) if pd.notna(f) else None
            elif key in MANUAL:
                v = mine.get(key)
                if v is None and key in autos:
                    v, from_log = autos[key], True
                    meta[("auto", f"{row['file']}|{key}")] = _norm(v)
            else:
                v = row.get(key)
                if isinstance(v, (float, np.floating)) and not np.isfinite(v):
                    v = None
                elif isinstance(v, (np.integer,)):
                    v = int(v)
                elif isinstance(v, pd.Timestamp):
                    v = v.to_pydatetime()
            fill = (blk_fill if key == "block" else
                    AUTO_FILL if from_log else
                    INPUT_FILL if key in MANUAL or hand else
                    TEST_FILL if row["test"] else None)
            _style(ws.cell(row=rr, column=j, value=v), fill=fill, fmt=fmt,
                   align=LEFT if key in ("file", "_note", "_weather", "_why") else CENTER,
                   bold=(key == "block"))
    last = first + len(D) - 1
    ws.freeze_panes = ws.cell(row=first, column=5)
    ws.auto_filter.ref = f"A{r}:{get_column_letter(n_col)}{last}"
    fr = last + 2
    for k, txt in enumerate(["Report By : ……………………………  Date : ………",
                             "Checked By : ……………………………  Date : ………",
                             "Approved By : ……………………………  Date : ………"]):
        _style(ws.cell(row=fr, column=1 + k * 6, value=txt), bold=True, align=NOWRAP, border=False)
    _style(ws.cell(row=fr + 2, column=1,
                   value="ค่าที่อ่านจาก header ของไฟล์ (สีขาว) · ช่องสีเหลือง = กรอกเอง (รันใหม่แล้วค่าที่กรอกยังอยู่) · "
                         + ("ช่องสีเขียวอ่อน = เติมจาก data log เลเซอร์ / สถานีอากาศ / all-sky (แก้ทับได้) · ความชื้น (%) = สถานีอากาศ ถ้ามี ไม่งั้นเซนเซอร์นอกห้อง · "
                            if _has_env(D) or "sky_status" in D else "")
                         + f"แถวสีเทา = {TEST_NOTE} · laser time = shot ÷ {LASER_HZ:g} Hz · "
                         "Altitude = signal bin × bin range · HV ที่ปรับระหว่างวันอาจไม่เข้า header — "
                         "แก้ในช่อง HV ได้ ช่องที่แก้จะเป็นสีเหลือง"),
           size=8, align=NOWRAP, border=False)
    _print_setup(ws, title_rows=f"{r}:{r}")

    if qc:
        write_summary(wb, D, B, block_notes, findings or [], case=case, notes=notes)
    write_env_sheet(wb, D)
    if meta:
        ms = wb.create_sheet(META_SHEET)
        for (kind, key), val in meta.items():
            ms.append([kind, key, val])
        ms.sheet_state = "hidden"
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)


def write_summary(wb: Workbook, D: pd.DataFrame, B: pd.DataFrame, block_notes: Dict[int, str],
                  findings: List[str], *, case: str = "", notes: Optional[List[str]] = None) -> None:
    """A sheet that answers "how did the day go": the day verdict, each block's numbers,
    what the Raw QC found, and room for what the operator learned."""
    import raw_quality_check as rq
    ws = wb.create_sheet("สรุป (Summary)", 0)
    ws.sheet_view.showGridLines = False
    for j, w in enumerate(SUMMARY_WIDTHS, start=1):
        ws.column_dimensions[get_column_letter(j)].width = w
    ws["A1"] = f"สรุปการทดลอง {D['end'].min():%d/%m/%Y}" + (f" — {case}" if case else "")
    _style(ws["A1"], bold=True, size=14, align=NOWRAP, border=False)
    r = 3
    dd = rq.day_decision(D)
    n_cal = int(D["day_cal_files"].dropna().iloc[0]) if "day_cal_files" in D and D["day_cal_files"].notna().any() else 0
    for txt in [f"ไฟล์ทั้งหมด {dd['n_files']} (+{dd['n_test']} ไฟล์ทดสอบ) · ชุดค่าตั้ง {len(B)} ชุด",
                f"NRB / PBL: {dd['nrb_verdict']} — ใช้ได้ {dd['nrb'][rq.USABLE]} · มีข้อจำกัด {dd['nrb'][rq.LIMITED]} · "
                f"ใช้ไม่ได้ {dd['nrb'][rq.UNUSABLE]} · ช่วงที่ใช้ได้ {', '.join(dd['nrb_periods']) or '-'}",
                f"δ: {dd['delta_verdict']} — ใช้ได้ {dd['delta'][rq.USABLE]} · มีข้อจำกัด {dd['delta'][rq.LIMITED]} · "
                f"ใช้ไม่ได้ {dd['delta'][rq.UNUSABLE]} · ไฟล์ที่คาลิเบรต δ ได้ {n_cal}",
                "ข้อจำกัดของทั้งวัน: " + ("; ".join(sorted(set(dd["nrb_common"]) | set(dd["delta_common"]))) or "-")]:
        _style(ws.cell(row=r, column=1, value=txt), size=10, align=NOWRAP, border=False)
        r += 1
    r += 1
    M = block_metrics(D)
    heads = ["ชุด", "ช่วงเวลา", "ไฟล์", "ทดลองอะไร", "peak ∥ (mV)", "peak ⊥ (mV)", "PMT สูงสุด (µA)",
             "bg คืน ∥ (MHz)", "bg คืน ⊥ (MHz)", "SNR ⊥ 5 km (คืน)", "∥ ถึง (km)", "⊥ ถึง (km)", "เจอเมฆ (ไฟล์)"]
    for j, h in enumerate(heads, start=1):
        _style(ws.cell(row=r, column=j, value=h), bold=True, fill=HEAD_FILL, color="FFFFFF")
    for i, row in M.iterrows():
        b = B[B.block == row["block"]].iloc[0]
        note = block_notes.get(int(row["block"]), "")
        vals = [int(row["block"]), f"{b['first']:%H:%M} – {b['last']:%H:%M}", int(row["files"]),
                note, row["par_peak"], row["perp_peak"], row["pmt_max"],
                row["night_bg_par"], row["night_bg_perp"], row["night_snr5_perp"],
                row["par_top_km"], row["perp_top_km"], int(row["clouds"])]
        for j, v in enumerate(vals, start=1):
            if isinstance(v, float) and not np.isfinite(v):
                v = "-"
            _style(ws.cell(row=r + 1 + i, column=j, value=v), align=LEFT if j == 4 else CENTER,
                   fill=(PatternFill("solid", fgColor=BLOCK_FILLS[(int(row["block"]) - 1) % len(BLOCK_FILLS)])
                         if j == 1 else None),
                   fmt="0.00" if j in (8, 9) else ("0.0" if j in (5, 6, 7, 10, 11, 12) else None))
        ws.row_dimensions[r + 1 + i].height = max(26.4, 13.0 * _lines(note, SUMMARY_WIDTHS[3] * 0.9))
    r += len(M) + 2
    if findings:
        _style(ws.cell(row=r, column=1, value=AUTO_FINDINGS_TITLE), bold=True, size=11, align=NOWRAP, border=False)
        r += 1
        width = sum(SUMMARY_WIDTHS) * 1.1           # characters per line across A:M (Thai marks take no width)
        for k, t in enumerate(findings, start=1):
            _style(ws.cell(row=r, column=1, value=f"{k}. {t}"), size=10, align=LEFT, border=False)
            ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=13)
            ws.row_dimensions[r].height = 4 + 15 * _lines(f"{k}. {t}", width)
            r += 1
        r += 1
    # the operator's own lessons: kept across re-runs (read_manual)
    _style(ws.cell(row=r, column=1, value=MANUAL_NOTES_TITLE), bold=True, size=11, align=NOWRAP, border=False)
    r += 1
    rows = list(notes or [])
    for k in range(max(MANUAL_NOTE_ROWS, len(rows) + 2)):
        t = rows[k] if k < len(rows) else None
        _style(ws.cell(row=r, column=1, value=f"{k + 1}. {t}" if t else None), size=10, align=LEFT, fill=INPUT_FILL)
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=13)
        for kk in range(2, 14):
            ws.cell(row=r, column=kk).border = BOX
        ws.row_dimensions[r].height = 30
        r += 1
    _print_setup(ws)


def write_report(folder, out, Q: pd.DataFrame, *, conditions: str = "", conditions_auto: str = "",
                 presets: Optional[Dict[str, Optional[tuple]]] = None, summary: Optional[pd.DataFrame] = None,
                 score: Optional[Dict[str, int]] = None, block_notes: Optional[Dict[int, str]] = None,
                 file_notes: Optional[Dict[str, str]] = None, notes: Optional[List[str]] = None) -> Path:
    """The experiment report of a raw folder (Summary + Log) from a Raw QC frame *Q*
    (raw_quality_check.check_folder). Text typed into an earlier copy at *out* is carried
    over, and that copy is kept in <out folder>/_backup/. Returns the path written."""
    H = read_folder(Path(folder))
    if H.empty:
        raise ValueError("No readable Licel raw file in this folder.")
    D = merge_qc(H, Q)
    B = block_table(D)
    out = Path(out)
    manual = read_manual(out)
    auto = auto_block_notes(D, B, presets)
    final: Dict[int, str] = {}
    meta: Dict[Tuple[str, str], str] = {("conditions", "B2"): _norm(conditions_auto)}
    for _, b in B.iterrows():
        blk, start = int(b["block"]), f"{b['first']:%H:%M}"
        meta[("block", start)] = _norm(auto.get(blk, ""))
        final[blk] = (block_notes or {}).get(blk) or manual["blocks"].get(start) or auto.get(blk, "")
    case = conditions or manual["conditions"] or conditions_auto
    kept_notes = manual["notes"] + [n for n in (notes or []) if n not in manual["notes"]]
    if out.exists():
        bak = out.parent / "_backup" / out.name
        bak.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out, bak)
    import env_log
    write_sheet(D, out, case=case, folder=str(folder), qc=True, block_notes=final, file_notes=file_notes,
                findings=auto_findings(D, summary=summary, score=score) + env_log.findings(D), notes=kept_notes,
                manual=manual, meta=meta)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("-o", "--out")
    ap.add_argument("--case", default="")
    ap.add_argument("--qc", action="store_true", help="add the Raw QC measurements (slower: reads the data)")
    ap.add_argument("--block-note", action="append", default=[], metavar="N=text",
                    help="what setting block N was testing")
    ap.add_argument("--note", action="append", default=[], metavar="HH:MM=text", help="note for one file")
    ap.add_argument("--finding", action="append", default=[], help="a line for the summary sheet's notes")
    a = ap.parse_args()
    folder = Path(a.folder)
    D = read_folder(folder)
    if D.empty:
        raise SystemExit("No readable Licel raw file in this folder.")
    bn = {int(x.split("=", 1)[0]): x.split("=", 1)[1] for x in a.block_note}
    fn_notes = {x.split("=", 1)[0]: x.split("=", 1)[1] for x in a.note}
    from day_folder import out_dir_for
    out = Path(a.out) if a.out else out_dir_for(folder) / f"DCT-04-Log-{D['end'].min():%Y-%m-%d}.xlsx"
    if a.qc:
        import raw_quality_check as rq
        Q = rq.check_folder(folder)
        summ = rq.summarize(Q)
        write_report(folder, out, Q, conditions=a.case, conditions_auto=conditions_text(D["end"].min()),
                     summary=summ, score=rq.score(summ), block_notes=bn, file_notes=fn_notes, notes=a.finding)
    else:
        write_sheet(D, out, case=a.case, folder=str(folder), block_notes=bn, file_notes=fn_notes)
    print(block_table(D).to_string(index=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
