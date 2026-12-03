"""Unattended processing: fetch new TR40 and Mini-MPL files, then run every changed day through
the GUI's own steps with their defaults.

    python auto_pipeline.py                      # fetch the last lookback_days, process what changed
    python auto_pipeline.py --no-fetch --day 2026-10-06 --force
    python auto_pipeline.py --dry-run            # what would be fetched and processed

Per local day (only days that have ended, unless --include-today), when its raw/ or mpl/ files
differ from the last successful run:
  1. Step 1 MPL        <day>/mpl -> out/MPL-<day>.xlsx                    (when MPL files exist)
  2. Step 2 Raw QC     <day>/raw -> out/RawQC-<day>.xlsx + DCT-04-Log      (when raw files exist)
  3. setting blocks    from the raw headers (experiment_log_sheet.read_folder); with more than one
                       real block each one is copied to raw/block<N>-<settings>/ and run on its own
  4. per block         Step 3 Depolarization -> 4 ALT -> 5 Fernald -> 7 Validation (needs the MPL book)
  5. pictures          Step 6 Display "Save ALL" archive per block ("pics": true in the config, or --pics),
                       plus the particle-type pictures (TR40 two-axis classes per block, Mini-MPL of the day)
Each step group runs in its own Python process with a time limit, through the same page code the
GUI runs; pop-up messages go to the log instead of the screen. Results: <day>/out/AUTO-<day>.md
and README.md + runs.csv at the top of the root. The run's own records (state.json, runs.csv,
logs/<run>/, fetched.csv, block copies) live in "state_dir" (default <root>/_auto), so a shared
results folder holds results only. "skip_days" are never fetched or run; "test_days" (TR40 tests) are
not run and get no TR40 fetch, but their Mini-MPL is fetched. The Mini-MPL .nc of every day is fetched
into the normal day folder (<month>/<day>/mpl), also days without TR40; those days are not run (fetch
only). "mpl_all_days": false limits the Mini-MPL to days with TR40 raw.

With "publish_dir" in the config (a folder the OneDrive client syncs), every day this pipeline ran
is copied to <publish_dir>/<month>/<day>/ ("publish_parts", default out + pic; "publish_month_style"
"yyyy-mm" or "month-name" = October-2026) with a README.md index, and OneDrive uploads it. Days
whose state is "manual" (processed by hand) are never run or published.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
STATE: Path = Path("_auto")   # the run's own records; main() sets it from the config (auto_fetch.state_dir)
MIN_BLOCK_FILES = 3          # a setting block with fewer measurement files is a test, not a run
# A fired laser puts tens to hundreds of mV on the parallel analog near field; files recorded
# with the laser off (or the beam blocked) read 0.01–0.04 mV (Loop-24h, 5–10 Oct 2026).
NO_SIGNAL_PEAK_MV = 1.0
TIMEOUT_S = {"head": 1800, "chain": 3600, "pics": 5400}
PIC_SIZE = (9.71, 6.0, 600)  # Golden ratio, 600 dpi: the size the operator saves the archive at
NO_WINDOW = 0x08000000 if os.name == "nt" else 0
# --progress (the auto-run window): machine-readable lines beside the log, see emit()
PROGRESS = False


def emit(kind: str, *parts) -> None:
    """@@P <pct> <text> · @@T <days> · @@D <day> <status> — read by auto_run_gui.py."""
    if PROGRESS:
        print("@@" + kind + " " + " ".join(str(p) for p in parts), flush=True)


# Day folders sit at <root>/<day> or, with "month_folders": "month-name", at <root>/<Month-YYYY>/<day>.
# Set once per process (main from the config, a worker from --layout).
LAYOUT: Optional[str] = None
# Afterpulse A(R) files for Step 3 ("afterpulse": {"par": csv, "perp": csv} in the config; empty = off;
# a relative path is taken from the repo folder). Set once per process (main from the config, a
# worker from --afterpulse, which gets the resolved paths).
AFTERPULSE: Dict[str, str] = {}
# Step 4 two layer tops + delta of each layer ("alt_two_layer": true in the config; default off).
ALT_TWO_LAYER = False
# Depolarization cross-calibration K (config "delta_cal_K"); None = the Depol page default
# (aerosol_typing.K_DEFAULT), 0 = typing sheets off. Set once per process like AFTERPULSE.
DELTA_CAL_K: Optional[float] = None
# Step 5 Fernald aerosol lidar ratio (config "fernald_lidar_ratio"): "monthly" (default) = the measured
# Mini-MPL + AERONET value for the day's month (fernald_engine.lidar_ratio_for_month), or a number in sr.
# "fernald_delta_sa": true turns the delta-band S_a(R) back on (default off). Set once per process.
FERNALD_SA = "monthly"
FERNALD_DELTA_SA = False


def fernald_sa(day: str) -> float:
    if str(FERNALD_SA).strip().lower() in ("", "monthly"):
        from fernald_engine import lidar_ratio_for_month
        return lidar_ratio_for_month(int(day[5:7]))
    return float(FERNALD_SA)


def _sa_measured_months() -> set:
    from fernald_engine import SA_MEASURED_BY_MONTH
    return set(SA_MEASURED_BY_MONTH)


def dpath(root: Path, day: str) -> Path:
    import day_folder
    return day_folder.day_path(root, day, LAYOUT)


# ---- small helpers ------------------------------------------------------------------------
def _licel(folder: Path) -> List[Path]:
    import nrb_engine as ne
    try:
        return sorted(f for f in folder.iterdir() if f.is_file() and ne.parse_licel_raw_timestamp(f.name))
    except OSError:
        return []


def _mpl(folder: Path) -> List[Path]:
    try:
        return sorted(f for f in folder.iterdir() if f.is_file() and f.suffix.lower() == ".nc")
    except OSError:
        return []


def signature(dayd: Path) -> str:
    """What the day's inputs are: names and sizes of its raw and MPL files."""
    h = hashlib.sha1()
    for f in _licel(dayd / "raw") + _mpl(dayd / "mpl"):
        h.update(f"{f.parent.name}/{f.name}:{f.stat().st_size};".encode())
    return h.hexdigest()


def _read_json(p: Path, default):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    tmp.replace(p)


class Lock:
    """One run at a time (Task Scheduler and a manual run must not overlap)."""

    def __init__(self, sd: Path, stale_h: float = 8.0):
        self.p = sd / "run.lock"
        self.stale_h = stale_h

    def __enter__(self):
        self.p.parent.mkdir(parents=True, exist_ok=True)
        if self.p.exists():
            age_h = (time.time() - self.p.stat().st_mtime) / 3600
            if age_h < self.stale_h:
                raise SystemExit(f"another run holds {self.p} ({age_h:.1f} h old) — remove it if no run is going")
        self.p.write_text(f"{os.getpid()} {datetime.now():%Y-%m-%d %H:%M:%S}", encoding="utf-8")
        return self

    def __exit__(self, *exc):
        self.p.unlink(missing_ok=True)


# ---- setting blocks -------------------------------------------------------------------------
def plan_blocks(raw: Path) -> Tuple[List[Dict], Dict]:
    """The day's real setting blocks and the plan of the main one (for Raw QC).

    Returns (blocks, plan). Each block: {"n": number, "files": [names], "tag": folder tag};
    an empty "tag" means the whole raw/ folder is one block and runs as it is."""
    import experiment_log_sheet as els
    D = els.read_folder(raw)
    if D.empty:
        return [], {}
    real = D[~D["test"]]
    groups = [(int(b), g) for b, g in real.groupby("block") if len(g) >= MIN_BLOCK_FILES]
    # Raw QC needs a plan even on a day of test files only: take it from the biggest block
    main = max(groups or [(int(b), g) for b, g in D.groupby("block")], key=lambda bg: len(bg[1]))[1]
    plan = dict(shots=str(int(round(float(main["shots"].median()), -2))), bin=f"{main['bin_m'].iloc[0]:g}",
                hv_par=str(int(main["hv_par"].iloc[0])),
                hv_perp=str(int(main["hv_perp"].iloc[0])) if main["hv_perp"].notna().all() else str(int(main["hv_par"].iloc[0])),
                alt=f"{main['altitude_km'].iloc[0]:.0f}")
    if not groups:
        return [], plan
    whole = len(groups) == 1 and len(groups[0][1]) == len(real)
    hw_split = "hw" in real and real["hw"].nunique() > 1      # a hardware change (e.g. a new filter) in this day
    blocks = []
    for n, g in groups:
        b = g.iloc[0]
        hv = f"{int(b['hv_par'])}" + (f"-{int(b['hv_perp'])}" if b["hv_perp"] == b["hv_perp"] and int(b["hv_perp"]) != int(b["hv_par"]) else "")
        tag = "" if whole else f"block{n}-{b['bin_m']:g}m-{int(b['total_bins'])}bin-HV{hv}"
        if tag and hw_split:
            tag += f"-{b['hw'] or 'before'}"
        blocks.append({"n": n, "files": list(g["file"]), "tag": tag})
    return blocks, plan


def laser_return_mv(raw: Path, files: List[str]) -> float:
    """Median parallel analog peak (background removed, whole profile) of the block's files."""
    import numpy as np
    import raw_quality_check as rqc
    peaks = [m["par_peak_all_mv"] for f in files if (m := rqc.measure_file(raw / f))]
    return float(np.median(peaks)) if peaks else float("nan")


def block_folder(raw: Path, blk: Dict, day: str) -> Path:
    """raw/ itself, or <state>/blocks/<day>/<tag>/ holding copies of the block's files (copied once,
    never moved), so the results folder keeps only the real raw files."""
    if not blk["tag"]:
        return raw
    d = STATE / "blocks" / day / blk["tag"]
    d.mkdir(parents=True, exist_ok=True)
    for name in blk["files"]:
        if not (d / name).exists():
            shutil.copy2(raw / name, d / name)
    return d


# ---- the worker: one group of GUI steps in this process -------------------------------------------
def worker(mode: str, root: Path, day: str, *, block: Optional[str], suffix: str, plan: Dict,
           case: str) -> int:
    """Run Step 1 + Raw QC ("head"), Steps 3/4/5/7 on a block ("chain") or the picture
    archive ("pics") through the GUI pages, then print one AUTO-RESULT line."""
    import warnings
    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(HERE))
    import main_v2

    dayd = dpath(root, day)
    RAW, MPL, OUT = dayd / "raw", dayd / "mpl", dayd / "out"
    OUT.mkdir(parents=True, exist_ok=True)
    mpl_book = OUT / f"MPL-{day}.xlsx"
    boxes: List[Tuple[str, str, str]] = []

    def _box(kind):
        def f(title="", msg="", *a, **k):
            boxes.append((kind, str(title), str(msg)))
            print(f"   [{kind}] {title}: {str(msg)[:300]}", flush=True)
        return f
    main_v2.messagebox.showinfo = _box("info")
    main_v2.messagebox.showwarning = _box("warning")
    main_v2.messagebox.showerror = _box("ERROR")
    app = main_v2.App()
    app.withdraw()

    if mode == "pics":
        p = app.pages["step4"]
        p.cmyk_var.set(False)
        nrb, alt = OUT / f"NRB-{day}{suffix}.xlsx", OUT / f"ALT-{day}{suffix}.xlsx"
        p._load_prototype_files([str(nrb)])
        if mpl_book.exists():
            p._load_mpl_files([str(mpl_book)])
        if alt.exists():
            p._load_alt_files([str(alt)])
        app.update()
        counts = p.save_archive(dayd / "pic" / f"picture-{day}{suffix}", PIC_SIZE)
        print("AUTO-RESULT " + json.dumps({"steps": [{"name": "6 Pictures", "status": "ok", "detail": counts}],
                                           "failed": []}, default=str), flush=True)
        app.destroy()
        return 0

    def setup_mpl(p):
        p.date.set(day)
        p._on_folder_picked(str(MPL))          # as "Browse…": root and output follow the day folder
        return p.run

    def setup_rawqc(p):
        if not p.folder.get().strip():
            p.folder.set(str(RAW))
        p.preset.set("Custom")
        p.plan_shots.set(plan.get("shots", "")); p.plan_bin.set(plan.get("bin", ""))
        p.plan_hv.set(plan.get("hv_par", "")); p.plan_hv_perp.set(plan.get("hv_perp", ""))
        p.plan_alt.set(plan.get("alt", ""))
        p.case_name.set(case)
        return p.run

    def setup_depol(p):
        p.co_folder.set(block)
        p.channel_mode.set("2-PMT file (par+perp)")
        p._on_channel_mode_change()
        p.out_path.set(str(OUT / f"NRB-{day}{suffix}.xlsx"))
        p.auto_detect_bins()                    # the "Auto detect" button
        # afterpulse A(R) per channel, as typed into the page's "Afterpulse ∥/⊥" fields
        for key, var in (("par", p.afterpulse_co_file), ("perp", p.afterpulse_cross_file)):
            f = (AFTERPULSE or {}).get(key) or ""
            if f and Path(f).is_file():
                var.set(f)
                print(f"   afterpulse {key}: {Path(f).name}", flush=True)
            elif f:
                print(f"   [WARN] afterpulse {key}: {f} not found — this channel runs without it", flush=True)
        if DELTA_CAL_K is not None:
            p.delta_cal_K.set(f"{DELTA_CAL_K:g}")
        print(f"   delta cross-cal K: {p.delta_cal_K.get() or 'off'} (typing sheets)", flush=True)
        return p.run

    def setup_alt(p):
        p.out_path.set(str(OUT / f"ALT-{day}{suffix}.xlsx"))
        if ALT_TWO_LAYER:
            p.alt_two_layer.set(True)
        if not mpl_book.exists():               # the default dual mode needs the MPL's rmin/rmax
            p.detection_mode.set("auto_no_mpl")
            print("   ALT: no MPL book for this day -> auto_no_mpl", flush=True)
        return p.run_pbl

    def setup_fernald(p):
        p._sync_from_state()
        p.sa_sr.set(fernald_sa(day))
        p.use_delta_sa.set(bool(FERNALD_DELTA_SA))
        print(f"   Fernald: S_a {fernald_sa(day):g} sr ({'monthly measured' if str(FERNALD_SA).lower() in ('', 'monthly') else 'config'})"
              + (", delta-band S_a(R) on" if FERNALD_DELTA_SA else ""), flush=True)
        return p.run

    def setup_validation(p):
        p.case1_label.set(f"{day}{suffix}")
        p.case1_proto.set(str(OUT / f"NRB-{day}{suffix}.xlsx")); p.case1_mpl.set(str(mpl_book))
        p.case2_proto.set(""); p.out_path.set("")
        p.time_filter.set("all")
        return p.run

    if mode == "head":
        steps = []
        if _mpl(MPL):
            steps.append(("step1", "1 MPL", setup_mpl))
        if _licel(RAW):
            steps.append(("rawqc", "2 Raw QC", setup_rawqc))
    else:
        steps = [("step6", "3 Depolarization", setup_depol), ("step3", "4 ALT", setup_alt),
                 ("step5", "5 Fernald", setup_fernald)]
        if mpl_book.exists():
            app.app_state.set_step1(str(mpl_book))
            steps.append(("step7", "7 Validation", setup_validation))

    results: List[Dict] = []
    st = {"i": -1, "t0": time.time(), "ticks": 0}

    def console_text(p):
        try:
            return p.console.text.get("1.0", "end")
        except Exception:
            return ""

    def finish_step(p, name, forced=None):
        txt = console_text(p)
        bad = forced or ("[FAILED]" in txt) or any(k == "ERROR" for k, *_ in boxes)
        tail = [l for l in txt.splitlines() if l.strip()][-4:]
        results.append({"name": name, "status": "failed" if bad else "ok",
                        "seconds": round(time.time() - st["t0"]), "tail": tail,
                        "errors": [f"{t}: {m}" for k, t, m in boxes if k == "ERROR"]})
        print(f"== {name}: {'FAILED' if bad else 'done'} in {time.time() - st['t0']:.0f} s", flush=True)
        for l in tail:
            print("   | " + l[:220], flush=True)
        boxes.clear()

    def next_step():
        st["i"] += 1
        if st["i"] >= len(steps):
            app.after(200, app.quit)
            return
        pid, name, setup = steps[st["i"]]
        print(f"== {name} ...", flush=True)
        st["t0"] = time.time()
        app.show_step(pid)
        p = app.pages[pid]
        try:
            run = setup(p)
            app.update()
            run()
        except Exception:
            traceback.print_exc()
            finish_step(p, name, forced=True)
            app.after(100, next_step)
            return
        app.update()
        if str(p.run_btn.cget("state")) != "disabled":          # run() refused before starting
            finish_step(p, name)
            app.after(100, next_step)
            return
        st["ticks"] = 0
        app.after(500, lambda: poll(p, name))

    def poll(p, name):
        st["ticks"] += 1
        if str(p.run_btn.cget("state")) == "normal":
            app.after(300, lambda: (finish_step(p, name), next_step()))
            return
        app.after(500, lambda: poll(p, name))

    app.after(500, next_step)
    app.mainloop()
    failed = [r["name"] for r in results if r["status"] != "ok"]
    print("AUTO-RESULT " + json.dumps({"steps": results, "failed": failed}, ensure_ascii=False), flush=True)
    try:
        app.destroy()
    except Exception:
        pass
    return 1 if failed else 0


def run_worker(mode: str, root: Path, day: str, logdir: Path, *, block: str = "", suffix: str = "",
               plan: Optional[Dict] = None, case: str = "auto") -> Dict:
    """Start one worker process, wait for it (with a time limit), return its AUTO-RESULT."""
    # "=" form: a suffix such as "-block1" would otherwise be read as an option
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", mode, f"--root={root}", f"--day={day}",
           f"--suffix={suffix}", f"--block={block}", f"--plan={json.dumps(plan or {})}", f"--case={case}",
           f"--layout={LAYOUT or ''}", f"--afterpulse={json.dumps(AFTERPULSE or {})}", f"--alt_two_layer={int(bool(ALT_TWO_LAYER))}",
           f"--delta_cal_k={'' if DELTA_CAL_K is None else DELTA_CAL_K}",
           f"--fernald_sa={FERNALD_SA}", f"--fernald_delta_sa={int(bool(FERNALD_DELTA_SA))}"]
    log = logdir / f"{day}{suffix}_{mode}.log"
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        try:
            p = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, timeout=TIMEOUT_S[mode], env=env,
                               cwd=str(HERE), creationflags=NO_WINDOW)
            code = p.returncode
        except subprocess.TimeoutExpired:
            code = None
    text = log.read_text(encoding="utf-8", errors="replace")
    res = {"steps": [], "failed": [f"{mode} (no result)"]}
    for line in text.splitlines():
        if line.startswith("AUTO-RESULT "):
            try:
                res = json.loads(line[len("AUTO-RESULT "):])
            except ValueError:
                pass
    if code is None:
        res["failed"] = res.get("failed", []) + [f"{mode} timed out after {TIMEOUT_S[mode] // 60} min"]
    res["seconds"] = round(time.time() - t0)
    res["log"] = str(log)
    return res


# ---- what the day's outputs say -----------------------------------------------------------------
def _sheet_rows(path: Path, sheet: str) -> List[Dict]:
    import openpyxl
    try:
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        ws = wb[sheet] if sheet in wb.sheetnames else None
        if ws is None:
            return []
        it = ws.iter_rows(values_only=True)
        hdr = next(it)
        rows = [dict(zip(hdr, r)) for r in it if any(v is not None for v in r)]
        wb.close()
        return rows
    except Exception:
        return []


def day_metrics(dayd: Path, day: str, suffixes: List[str]) -> Dict:
    import numpy as np
    import openpyxl
    out: Dict = {"rawqc": None, "blocks": {}}
    log = dayd / "out" / f"DCT-04-Log-{day}.xlsx"
    if log.exists():
        try:
            ws = openpyxl.load_workbook(log, read_only=True, data_only=True).worksheets[0]
            for row in ws.iter_rows(values_only=True):
                m = re.search(r"คะแนน Raw QC ผ่าน (\d+) / (\d+)", " ".join(str(v) for v in row if v is not None))
                if m:
                    out["rawqc"] = f"{m.group(1)}/{m.group(2)}"
                    break
        except Exception:
            pass
    for sfx in suffixes:
        b: Dict = {}
        q = [r for r in _sheet_rows(dayd / "out" / f"NRB-{day}{sfx}.xlsx", "QC_calibration") if r.get("status") == "ok"]
        if q:
            cs = [r["C"] for r in q if r.get("cal_status") == "ok" and isinstance(r.get("C"), (int, float))]
            b["profiles"] = len(q)
            b["C"] = (float(np.median(cs)), len(cs)) if cs else None
            b["fallback_glue"] = sum(r.get("par_glue_fit_mode") == "fixed_gain_fallback" for r in q)
        v = _sheet_rows(dayd / "out" / f"Validation-NRB-{day}{sfx}.xlsx", "Case_comparison")
        if v:
            v = v[0]
            b["mpl"] = {k: v.get(k) for k in ("Profiles matched", "Profiles valid", "Ratio CV % (median)",
                                              "Regression slope (median)", "Regression r2 (median)",
                                              "Layer |ours - MPL| (median m)")}
        a = _sheet_rows(dayd / "out" / f"Fernald-{day}{sfx}.xlsx", "Fernald_AOD")
        if a:
            from fernald_engine import AOD_META_COLUMNS
            vals = [x for k, x in a[0].items() if k not in AOD_META_COLUMNS and isinstance(x, (int, float))
                    and np.isfinite(x)]
            b["aod_median"] = float(np.median(vals)) if vals else None
        st = _sheet_rows(dayd / "out" / f"Fernald-{day}{sfx}.xlsx", "Fernald_status")
        if st:
            from collections import Counter
            c = Counter(r.get("status") for r in st)
            b["fernald_screen"] = (c.get("ok", 0), c.get("cloud", 0), c.get("low_signal", 0) + c.get("no_signal", 0))
        out["blocks"][sfx or "day"] = b
    return out


def _f(x, fmt="{:.2f}"):
    return "—" if x is None or (isinstance(x, float) and x != x) else fmt.format(x)


def write_summary(dayd: Path, day: str, rec: Dict) -> Path:
    """<day>/out/AUTO-<day>.md: what ran, what failed, the numbers worth a glance."""
    m = rec.get("metrics", {})
    L = [f"# สรุปการประมวลผลอัตโนมัติ {day}", "",
         f"- รันเมื่อ {rec['time']} · สถานะ **{rec['status']}**",
         f"- ไฟล์ raw {rec['n_raw']} · ไฟล์ MPL {rec['n_mpl']} · ชุดค่าตั้ง {len(rec['blocks']) or '-'}",
         f"- คะแนน Raw QC {m.get('rawqc') or '—'} (รายละเอียดใน DCT-04-Log-{day}.xlsx)",
         "- ลบ afterpulse A(R): " + (" · ".join(f"{'∥' if k == 'par' else '⊥'} {Path(f).name}"
                                              for k, f in sorted(AFTERPULSE.items())) if AFTERPULSE else "ปิด"),
         "- ALT สองชั้น (ALT_lower_m / ALT_upper_m + δ ของแต่ละชั้น): " + ("เปิด" if ALT_TWO_LAYER else "ปิด"),
         "- คาลิเบรต δ กับ Mini-MPL + จำแนกชนิด (ชีต Depol_delta_v_cal / R_att / Depol_delta_p / Aerosol_class): K = "
         + ("ค่าเริ่มต้นของหน้า Depolarization" if DELTA_CAL_K is None else ("ปิด" if DELTA_CAL_K <= 0 else f"{DELTA_CAL_K:g}")),
         f"- Fernald lidar ratio S_a = {fernald_sa(day):g} sr ("
         + (("ค่าที่วัดจาก Mini-MPL + AERONET ของเดือนนี้" if int(day[5:7]) in _sa_measured_months()
              else "ค่าเริ่มต้น ยังไม่ได้วัดเดือนนี้") if str(FERNALD_SA).lower() in ("", "monthly") else "ค่าจาก config")
         + (", S_a ตาม δ เปิด" if FERNALD_DELTA_SA else "") + ")", ""]
    if rec.get("warnings"):
        L += ["## ⚠ ต้องดู", *[f"- {w}" for w in rec["warnings"]], ""]
    for blk in rec["blocks"]:
        if "no_signal" in blk:
            continue
        sfx = blk["suffix"]
        b = m.get("blocks", {}).get(sfx or "day", {})
        L.append(f"## {blk['tag'] or 'ทั้งวัน'}")
        c = b.get("C")
        L.append(f"- โปรไฟล์ {b.get('profiles', '—')} · C {_f(c[0]) if c else '—'}"
                 f" ({c[1] if c else 0} ไฟล์) · ใช้ glue gain สำรอง {b.get('fallback_glue', '—')} โปรไฟล์")
        v = b.get("mpl")
        if v:
            L.append(f"- เทียบ MPL: เทียบได้ {v['Profiles valid']}/{v['Profiles matched']} · CV {_f(v['Ratio CV % (median)'], '{:.1f}')} % · "
                     f"slope {_f(v['Regression slope (median)'])} · r² {_f(v['Regression r2 (median)'])} · "
                     f"ALT ต่าง {_f(v['Layer |ours - MPL| (median m)'], '{:.0f}')} m")
        else:
            L.append("- เทียบ MPL: ยังไม่มีข้อมูล MPL ของวันนี้")
        L.append(f"- AOD (median) {_f(b.get('aod_median'), '{:.3f}')}"
                 + (" · Fernald ใช้ {} โปรไฟล์ · ตัดเพราะเมฆ {} · สัญญาณไม่พอ {}".format(*b["fernald_screen"])
                    if b.get("fernald_screen") else ""))
        L.append("")
    if rec["failed"]:
        L += ["## ขั้นตอนที่ไม่ผ่าน", *[f"- {x}" for x in rec["failed"]], "",
              "ดู log ใน " + rec["logdir"]]
    p = dayd / "out" / f"AUTO-{day}.md"
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    return p


def append_runs(rec: Dict) -> None:
    p = STATE / "runs.csv"
    new = not p.exists()
    m = rec.get("metrics", {})
    parts = []
    for blk in rec["blocks"]:
        if "no_signal" in blk:
            parts.append(f"{blk['tag'] or 'day'}: no laser return ({blk['no_signal']:.2f} mV)")
            continue
        b = m.get("blocks", {}).get(blk["suffix"] or "day", {})
        v = b.get("mpl") or {}
        parts.append(f"{blk['tag'] or 'day'}: C {_f((b.get('C') or [None])[0])} CV {_f(v.get('Ratio CV % (median)'), '{:.1f}')}")
    with open(p, "a", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["time", "day", "status", "raw_files", "mpl_files", "blocks", "rawqc", "summary", "failed"])
        w.writerow([rec["time"], rec["day"], rec["status"], rec["n_raw"], rec["n_mpl"], len(rec["blocks"]),
                    m.get("rawqc") or "", " | ".join(parts), "; ".join(rec["failed"])])


# ---- one day ---------------------------------------------------------------------------------
def particle_type_pics(dayd: Path, day: str, suffixes, say) -> List[str]:
    """Daily particle-type pictures next to the Step 6 archive (<day>/pic/particle-type-<day>/):
    TR40 two-axis classes per block (NRB workbook) and the Mini-MPL two-axis view of the day.
    A failure is a warning only — it never fails the day."""
    out, made = dayd / "pic" / f"particle-type-{day}", []
    try:
        import particle_type_gui as ptg
    except Exception as e:
        say(f"   [WARN] particle-type pictures skipped: {e}")
        return made
    for sfx in suffixes:
        wb = dayd / "out" / f"NRB-{day}{sfx}.xlsx"
        if wb.exists():
            try:
                f = out / f"ParticleType-TR40-{day}{sfx}.png"
                ptg.render_png(f, tr40_workbook=wb, title=f"TR40 two-axis aerosol class · {day}{sfx}")
                made.append(f.name)
            except Exception as e:
                say(f"   [WARN] TR40 particle-type picture {wb.name}: {e}")
    try:
        files = [p for p in ptg.scan_mpl(dayd / "mpl").itertuples() if p.day == day] if (dayd / "mpl").is_dir() else []
        if files:
            f = out / f"ParticleType-MPL-{day}.png"
            ptg.render_png(f, mpl_paths=[p.path for p in files],
                           title=f"Mini-MPL two-axis aerosol class (same rules as the TR40) · {day}")
            made.append(f.name)
    except Exception as e:
        say(f"   [WARN] Mini-MPL particle-type picture: {e}")
        files = []
    for sfx in suffixes:                      # TR40 vs Mini-MPL on one grid (MPL averaged in the TR40 windows)
        wb = dayd / "out" / f"NRB-{day}{sfx}.xlsx"
        if wb.exists() and files:
            try:
                f = out / f"ParticleType-compare-{day}{sfx}.png"
                ptg.render_compare_png(f, tr40_workbook=wb, mpl_paths=[p.path for p in files],
                                       title=f"Particle type, TR40 vs Mini-MPL on one grid · {day}{sfx}")
                made.append(f.name)
            except Exception as e:
                say(f"   [WARN] TR40 vs Mini-MPL particle-type picture {wb.name}: {e}")
    if made:
        say(f"   particle-type pictures: {', '.join(made)}")
    return made


def process_day(root: Path, day: str, logdir: Path, *, case: str, pics: bool, say, tick=None, step6: bool = True) -> Dict:
    """One day through every step. *tick(fraction 0..1, text)* hears where it is."""
    tick = tick or (lambda *_: None)
    dayd = dpath(root, day)
    raw, mpl = dayd / "raw", dayd / "mpl"
    n_raw, n_mpl = len(_licel(raw)), len(_mpl(mpl))
    blocks, plan = plan_blocks(raw) if n_raw else ([], {})
    say(f"[{day}] raw {n_raw} · MPL {n_mpl} · blocks: "
        + (", ".join(b["tag"] or f"whole day ({len(b['files'])} files)" for b in blocks) or "none"))
    failed: List[str] = []
    w_head = 0.3 if blocks else 1.0
    per = (1.0 - w_head) / max(1, len(blocks))
    tick(0.0, f"{day}: Step 1 Mini-MPL + Raw QC")
    head = run_worker("head", root, day, logdir, plan=plan, case=case)
    failed += [f"head: {x}" for x in head.get("failed", [])]
    rec_blocks, warnings_ = [], []
    for k, blk in enumerate(blocks):
        sfx = f"-block{blk['n']}" if blk["tag"] else ""
        part = f" (block {k + 1}/{len(blocks)})" if len(blocks) > 1 else ""
        tick(w_head + per * k, f"{day}: Depol → ALT → Fernald → Validation{part}")
        peak = laser_return_mv(raw, blk["files"])
        if not peak >= NO_SIGNAL_PEAK_MV:
            msg = (f"{blk['tag'] or 'ทั้งวัน'}: ไม่มีสัญญาณเลเซอร์ — ยอด analog ช่อง P (median) {peak:.2f} mV "
                   f"ปกติหลายสิบถึงหลายร้อย mV · ข้ามขั้น 3–7")
            warnings_.append(msg)                     # the day's Thai summary keeps the Thai text
            say(f"   [WARN] {blk['tag'] or 'whole day'}: no laser return — parallel analog peak "
                f"(median) {peak:.2f} mV, normally tens to hundreds · Steps 3–7 skipped")
            rec_blocks.append({"n": blk["n"], "tag": blk["tag"], "suffix": sfx, "steps": [], "no_signal": peak})
            continue
        folder = block_folder(raw, blk, day)
        res = run_worker("chain", root, day, logdir, block=str(folder), suffix=sfx)
        failed += [f"{blk['tag'] or 'day'}: {x}" for x in res.get("failed", [])]
        if pics and step6 and (dayd / "out" / f"NRB-{day}{sfx}.xlsx").exists():
            tick(w_head + per * (k + 0.5), f"{day}: saving pictures{part}")
            pr = run_worker("pics", root, day, logdir, suffix=sfx)
            failed += [f"{blk['tag'] or 'day'} pictures: {x}" for x in pr.get("failed", [])]
        rec_blocks.append({"n": blk["n"], "tag": blk["tag"], "suffix": sfx, "steps": res.get("steps", [])})
    if pics:
        tick(0.97, f"{day}: particle-type pictures")
        particle_type_pics(dayd, day, [b["suffix"] for b in rec_blocks if "no_signal" not in b], say)
    no_signal = bool(rec_blocks) and all("no_signal" in b for b in rec_blocks)
    rec = {"time": f"{datetime.now():%Y-%m-%d %H:%M:%S}", "day": day, "n_raw": n_raw, "n_mpl": n_mpl,
           "blocks": rec_blocks, "failed": failed, "warnings": warnings_, "logdir": str(logdir),
           "status": "failed" if failed else "no-signal" if no_signal else "ok"}
    try:
        rec["metrics"] = day_metrics(dayd, day, [b["suffix"] for b in rec_blocks])
    except Exception as e:
        rec["metrics"] = {}
        say(f"   [WARN] could not read the day's numbers: {e}")
    write_summary(dayd, day, rec)
    append_runs(rec)
    tick(1.0, f"{day}: {rec['status']}")
    say(f"[{day}] {rec['status']}" + (f": {'; '.join(failed)}" if failed else ""))
    return rec


# ---- publishing to a synced cloud folder ---------------------------------------------------------
def publish_day(root: Path, day: str, dest: Path, *, parts=("out", "pic"), month_style: str = "yyyy-mm") -> int:
    """Copy the day's folders (*parts* of mpl/out/pic/raw) into <dest>/<month>/<day>/, a folder the
    OneDrive client syncs, so it uploads by itself. Only new or changed files are copied; nothing is
    deleted there. Backups, Excel lock files and the raw/block* working copies stay home.
    Returns the number of files copied."""
    import day_folder
    n = 0
    for sub in parts:
        base = dpath(root, day) / sub
        if not base.is_dir():
            continue
        files = base.iterdir() if sub == "raw" else base.rglob("*")     # raw: the files, not block copies
        for f in files:
            if not f.is_file() or "_backup" in f.relative_to(base).parts or f.name.startswith("~$"):
                continue
            t = day_folder.day_path(dest, day, month_style) / sub / f.relative_to(base)
            if t.exists():
                a, b = f.stat(), t.stat()
                if a.st_size == b.st_size and b.st_mtime >= a.st_mtime - 2:
                    continue
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, t)
            n += 1
    return n


def publish_index(dest: Path) -> None:
    """runs.csv and a README.md with each day's latest status at the top of the results folder."""
    runs = STATE / "runs.csv"
    if not runs.exists():
        return
    shutil.copy2(runs, dest / "runs.csv")
    with open(runs, newline="", encoding="utf-8-sig") as fh:
        latest = {r["day"]: r for r in csv.DictReader(fh)}
    L = ["# ผลประมวลผลอัตโนมัติ TR40 LiDAR", "",
         "แต่ละวันอยู่ใน `<เดือน>/<วัน>/` · `raw/` = ไฟล์ TR40 · `mpl/` = ไฟล์ Mini-MPL · "
         "`out/` = ไฟล์ผล (Excel) และ `AUTO-<วัน>.md` = สรุป · `pic/` = รูป · "
         "ประวัติการรันทั้งหมดใน `runs.csv`", "",
         "| วัน | สถานะ | ไฟล์ raw | ไฟล์ MPL | Raw QC | สรุป |", "|---|---|---|---|---|---|"]
    for d in sorted(latest, reverse=True):
        r = latest[d]
        L.append(f"| {d} | {r['status']} | {r['raw_files']} | {r['mpl_files']} | {r['rawqc'] or '—'} | "
                 f"{(r['summary'] or '').replace('|', '/')} |")
    (dest / "README.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# ---- raw files dropped into a month folder ------------------------------------------------------
def _already_there(f: Path, dst: Path, say) -> bool:
    """True when *dst* exists: the same file (same size and time, or same bytes) is simply there
    already; a different file under that name is reported and left alone."""
    import day_folder
    if not dst.exists():
        return False
    a, b = f.stat(), dst.stat()
    same = a.st_size == b.st_size and abs(a.st_mtime - b.st_mtime) < 2
    if not same and not day_folder._same_bytes(f, dst):
        say(f"   [WARN] {f.name}: {dst.parent} already holds a different file of that name — left as it is")
    return True


def intake(root: Path, *, dry_run: bool, say) -> Dict[str, int]:
    """Licel files put straight into a month folder (<root>/September-2026/a2690810.300151) are
    COPIED into their day's raw/ folder (<root>/<Month-YYYY>/<day>/raw/), as Step 1's day-folder
    card sorts a folder. The instrument's raw files are never moved or deleted: the dropped file
    stays where it is (since 2026-11-17; before that it was moved). A file already in place is
    skipped; one with different bytes is reported and left alone. Logged in
    <state>/_manifest-organize.csv."""
    import auto_fetch
    import day_folder
    import nrb_engine as ne
    if not LAYOUT or not root.is_dir():
        return {}
    counts: Dict[str, int] = {}
    rows = []
    for m in sorted(p for p in root.iterdir() if p.is_dir() and auto_fetch.month_of_folder(p.name)):
        for f in sorted(x for x in m.iterdir() if x.is_file()):
            ts = ne.parse_licel_raw_timestamp(f.name)
            if ts is None:
                continue
            day = f"{ts:%Y-%m-%d}"
            dst = dpath(root, day) / "raw" / f.name
            if _already_there(f, dst, say):
                continue
            counts[day] = counts.get(day, 0) + 1
            if dry_run:
                continue
            day_folder.ensure_day(dst.parent.parent.parent, day)
            shutil.copy2(f, dst)
            rows.append(["copy", str(f), str(dst), f"{datetime.now():%Y-%m-%d %H:%M:%S}"])
    if rows:
        auto_fetch.append_manifest(STATE, rows)
    for d, n in sorted(counts.items()):
        say(f"   copied into {d}/raw: {n} file(s)" + (" (dry run)" if dry_run else ""))
    return counts


# ---- the raw-data inbox (where the instrument's files are put) ------------------------------------
def inbox_dir(cfg: Dict) -> Optional[Path]:
    """The folder the TR40's raw files are put into (since 2026-11-17 "<root>/Raw data"):
    "raw_inbox" in the config, else <root>/Raw data when it exists."""
    p = cfg.get("raw_inbox")
    if p:
        return Path(p)
    d = Path(cfg["root"]) / "Raw data"
    return d if d.is_dir() else None


def intake_inbox(root: Path, inbox: Path, *, dry_run: bool, say) -> Dict[str, int]:
    """Every Licel file in *inbox* (any sub-folder) is COPIED to its day's raw/ folder; the inbox
    stays the untouched archive of the instrument's files (nothing there is ever moved or deleted).
    A file already in place (same size and time, or same bytes) is skipped; one with different
    bytes under the same name is reported and left alone. Logged in <state>/_manifest-organize.csv."""
    import auto_fetch
    import day_folder
    import nrb_engine as ne
    if not LAYOUT or not inbox.is_dir():
        return {}
    counts: Dict[str, int] = {}
    rows = []
    for dirpath, _dirs, names in os.walk(inbox):
        for name in sorted(names):
            ts = ne.parse_licel_raw_timestamp(name)
            if ts is None:
                continue
            f = Path(dirpath) / name
            day = f"{ts:%Y-%m-%d}"
            dst = dpath(root, day) / "raw" / name
            if _already_there(f, dst, say):
                continue
            counts[day] = counts.get(day, 0) + 1
            if dry_run:
                continue
            day_folder.ensure_day(dst.parent.parent.parent, day)
            shutil.copy2(f, dst)
            rows.append(["copy-inbox", str(f), str(dst), f"{datetime.now():%Y-%m-%d %H:%M:%S}"])
    if rows:
        auto_fetch.append_manifest(STATE, rows)
    for d, n in sorted(counts.items()):
        say(f"   {inbox.name} -> {d}/raw: {n} file(s)" + (" (dry run)" if dry_run else ""))
    return counts


# ---- the run ------------------------------------------------------------------------------------
def candidate_days(root: Path, first: date, last: date) -> List[str]:
    out = []
    d = first
    while d <= last:
        dd = dpath(root, f"{d:%Y-%m-%d}")
        if _licel(dd / "raw"):              # Mini-MPL alone is only a comparison: nothing to run
            out.append(f"{d:%Y-%m-%d}")
        d += timedelta(days=1)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", type=Path)
    ap.add_argument("--since"); ap.add_argument("--until"); ap.add_argument("--days", type=int)
    ap.add_argument("--day", action="append", help="process this day (repeatable); implies its fetch window")
    ap.add_argument("--no-fetch", action="store_true", help="skip downloading, process what is already here")
    ap.add_argument("--force", action="store_true", help="re-run days even if their inputs did not change")
    ap.add_argument("--include-today", action="store_true", help="also process today's (unfinished) day")
    ap.add_argument("--pics", action="store_true", help="also write the Step 6 picture archive "
                                                         "(on by default when the config sets \"pics\": true)")
    ap.add_argument("--no-pics", action="store_true", help="skip the picture archive this run")
    ap.add_argument("--no-step6-pics", action="store_true",
                    help="skip the Step 6 picture archive (slow on a syncing OneDrive folder) but still draw "
                         "the particle-type pictures")
    ap.add_argument("--no-publish", action="store_true", help="do not copy results to publish_dir")
    ap.add_argument("--publish-only", action="store_true", help="no fetch, no processing: only publish")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--progress", action="store_true", help="also print @@ progress lines (the auto-run window)")
    # worker mode (internal)
    ap.add_argument("--worker", choices=("head", "chain", "pics"))
    ap.add_argument("--root"); ap.add_argument("--block", default=""); ap.add_argument("--suffix", default="")
    ap.add_argument("--plan", default="{}"); ap.add_argument("--case", default="auto")
    ap.add_argument("--layout", default="")
    ap.add_argument("--afterpulse", default="{}")
    ap.add_argument("--alt_two_layer", type=int, default=0)
    ap.add_argument("--delta_cal_k", default="")
    ap.add_argument("--fernald_sa", default="monthly")
    ap.add_argument("--fernald_delta_sa", type=int, default=0)
    a = ap.parse_args(argv)
    global LAYOUT, AFTERPULSE, ALT_TWO_LAYER, DELTA_CAL_K, FERNALD_SA, FERNALD_DELTA_SA

    if a.worker:
        LAYOUT = a.layout or None
        AFTERPULSE = json.loads(a.afterpulse or "{}")
        ALT_TWO_LAYER = bool(a.alt_two_layer)
        DELTA_CAL_K = float(a.delta_cal_k) if str(a.delta_cal_k).strip() else None
        FERNALD_SA = a.fernald_sa or "monthly"
        FERNALD_DELTA_SA = bool(a.fernald_delta_sa)
        return worker(a.worker, Path(a.root), a.day[0] if isinstance(a.day, list) else a.day,
                      block=a.block, suffix=a.suffix, plan=json.loads(a.plan), case=a.case)

    global PROGRESS
    PROGRESS = a.progress
    import auto_fetch
    cfg = auto_fetch.load_config(a.config)
    LAYOUT = cfg.get("month_folders") or None
    AFTERPULSE = {k: str(v if Path(v).is_absolute() else HERE / v)
                  for k, v in (cfg.get("afterpulse") or {}).items() if k in ("par", "perp") and v}
    ALT_TWO_LAYER = bool(cfg.get("alt_two_layer", False))
    DELTA_CAL_K = float(cfg["delta_cal_K"]) if cfg.get("delta_cal_K") not in (None, "") else None
    FERNALD_SA = str(cfg.get("fernald_lidar_ratio", "monthly") or "monthly")
    if FERNALD_SA.lower() != "monthly":
        float(FERNALD_SA)                       # a bad value stops the run here, not in every worker
    FERNALD_DELTA_SA = bool(cfg.get("fernald_delta_sa", False))
    root = Path(cfg["root"])
    today = date.today()
    if a.day:
        days_req = sorted(datetime.strptime(d, "%Y-%m-%d").date() for d in a.day)
        first, last = days_req[0], days_req[-1]
    else:
        first, last = auto_fetch.window(cfg, a.since, a.until, a.days)
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    global STATE
    STATE = auto_fetch.state_dir(cfg)
    logdir = STATE / "logs" / stamp
    logdir.mkdir(parents=True, exist_ok=True)
    runlog = open(logdir / "run.log", "a", encoding="utf-8")

    def say(msg: str):
        line = f"{datetime.now():%H:%M:%S} {msg}"
        print(line, flush=True)
        runlog.write(line + "\n"); runlog.flush()

    with Lock(STATE):
        say(f"auto run {stamp}: local days {first} .. {last} · root {root}")
        if AFTERPULSE:
            for k, f in AFTERPULSE.items():
                say(f"   afterpulse A(R) {k}: {Path(f).name}" + ("" if Path(f).is_file() else " — NOT FOUND, that channel runs without it"))
        else:
            say("   afterpulse A(R): off (no \"afterpulse\" files in the config)")
        say(f"   ALT two layer tops: {'on' if ALT_TWO_LAYER else 'off'} (config \"alt_two_layer\")")
        say("   delta cross-cal K: " + ("Depol page default" if DELTA_CAL_K is None else f"{DELTA_CAL_K:g}")
            + " (config \"delta_cal_K\"; 0 = typing sheets off)")
        from fernald_engine import describe_lidar_ratio_table, SA_DEFAULT_SR
        say("   Fernald lidar ratio: " + (f"monthly measured ({describe_lidar_ratio_table()}, else {SA_DEFAULT_SR:g} sr)"
                                         if FERNALD_SA.lower() == "monthly" else f"{float(FERNALD_SA):g} sr")
            + f", delta-band S_a(R) {'on' if FERNALD_DELTA_SA else 'off'} (config \"fernald_lidar_ratio\", \"fernald_delta_sa\")")
        emit("P", 0, "Starting — copying raw files dropped into month folders")
        intake(root, dry_run=a.dry_run, say=say)
        inbox = inbox_dir(cfg)
        if inbox is not None:
            emit("P", 1, f"Copying new raw files from {inbox.name}")
            if not inbox.is_dir():
                say(f"[WARN] raw inbox {inbox} not found")
            else:
                if str(cfg.get("raw_inbox_mode", "copy")).lower() == "move":
                    say("   note: raw_inbox_mode \"move\" is no longer used — raw files are always copied")
                intake_inbox(root, inbox, dry_run=a.dry_run, say=say)
        fetching = not (a.no_fetch or a.publish_only)
        lo = 30.0 if fetching else 2.0                   # % where the processing starts
        if fetching:
            # --day: fetch those days only, not every day between the first and the last
            spans = [(d, d) for d in days_req] if a.day else [(first, last)]
            for i, (f0, f1) in enumerate(spans):
                s0, s1 = 2 + 28 * i / len(spans), 2 + 28 * (i + 1) / len(spans)

                def fprog(source, done, total, s0=s0, s1=s1):
                    a0, a1 = (s0, s0 + (s1 - s0) * 0.15) if source == "tr40" else (s0 + (s1 - s0) * 0.15, s1)
                    name = "TR40" if source == "tr40" else "Mini-MPL"
                    if not total:
                        emit("P", f"{a0:.1f}", f"Listing {name} files in the cloud")
                    else:
                        emit("P", f"{a0 + (a1 - a0) * done / total:.1f}", f"Downloading {name} {done}/{total}")
                counts = auto_fetch.fetch(cfg, first=f0, last=f1, dry_run=a.dry_run, log=say, progress=fprog)
                for d, c in counts.items():
                    say(f"   fetched {d}: raw +{c['raw']} · mpl +{c['mpl']}")
        state_p = STATE / "state.json"
        state = _read_json(state_p, {})
        # skip_days (the hand-processed September campaign), test_days (TR40 tests, e.g. the afterpulse
        # test) and "manual" days are never run here
        skip = set(cfg.get("skip_days", [])) | set(cfg.get("test_days", []))
        days = [d for d in candidate_days(root, first, last)
                if (a.include_today or d < f"{today:%Y-%m-%d}") and (not a.day or d in a.day)
                and d not in skip and state.get(d, {}).get("status") != "manual"]
        todo = []
        for d in ([] if a.publish_only else days):
            sig = signature(dpath(root, d))
            prev = state.get(d, {})
            if a.force or prev.get("signature") != sig or prev.get("status") in (None, "failed", "crashed"):
                todo.append((d, sig))
        say(f"days with data: {len(days)} · to process: {len(todo)}"
            + (f" ({', '.join(d for d, _ in todo)})" if todo else ""))
        emit("T", ",".join(d for d, _ in todo) or "-")
        emit("P", f"{lo:.1f}", f"{len(todo)} day(s) to process" if todo else "Nothing to process")
        if a.dry_run:
            for d, _ in todo:
                blocks, plan = plan_blocks(dpath(root, d) / "raw")
                say(f"   {d}: " + (", ".join(b["tag"] or f"whole day ({len(b['files'])} files)" for b in blocks)
                                   or "MPL only") + (f" · plan {plan}" if plan else ""))
            emit("P", 100, "Preview done (nothing downloaded or processed)")
            return 0
        pics = (a.pics or bool(cfg.get("pics"))) and not a.no_pics
        for i, (d, sig) in enumerate(todo):
            d0, d1 = lo + (99 - lo) * i / len(todo), lo + (99 - lo) * (i + 1) / len(todo)
            emit("D", d, "running")

            def tick(frac, text, d0=d0, d1=d1, i=i):
                emit("P", f"{d0 + (d1 - d0) * frac:.1f}", f"Day {i + 1}/{len(todo)} · {text}")
            try:
                rec = process_day(root, d, logdir, case=cfg.get("case_label", "auto"), pics=pics, step6=not a.no_step6_pics, say=say,
                                  tick=tick)
                state[d] = {"signature": sig, "status": rec["status"], "time": rec["time"],
                            "failed": rec["failed"]}
            except Exception as e:
                say(f"[{d}] crashed: {e}")
                traceback.print_exc(file=runlog)
                state[d] = {"signature": sig, "status": "crashed", "time": f"{datetime.now():%Y-%m-%d %H:%M:%S}"}
            emit("D", d, state[d]["status"])
            _write_json(state_p, state)
        # every day in the window, not only the ones run now: a day processed before publishing
        # was switched on, or whose copy failed last time, catches up here
        pub = cfg.get("publish_dir")
        if pub and Path(pub).resolve() != root.resolve() and not a.no_publish:
            dest = Path(pub)
            try:
                dest.mkdir(parents=True, exist_ok=True)
                total = 0
                parts = tuple(cfg.get("publish_parts", ("out", "pic")))
                for d in (d for d in days if d in state):                # days this pipeline ran
                    n = publish_day(root, d, dest, parts=parts, month_style=cfg.get("publish_month_style", "yyyy-mm"))
                    if n:
                        say(f"   published {d}: {n} files")
                    total += n
                publish_index(dest)
                say(f"published to {dest}: {total} new or changed files")
            except OSError as e:
                say(f"[WARN] publishing to {dest} failed: {e}")
        elif not a.dry_run:
            try:
                publish_index(root)                       # results live in root: index it there
            except OSError as e:
                say(f"[WARN] could not write the index: {e}")
        say("auto run finished")
        emit("P", 100, "Done")
    runlog.close()
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    raise SystemExit(main())
