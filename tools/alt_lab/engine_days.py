"""Run today's pbl_engine (--two_layer, the Auto run settings) on days whose team-folder ALT workbooks were
made by an older version, without touching the team folder: inputs are rebuilt from the day's ALT and NRB
workbooks (read-only) and the outputs go to results/engine_days/ALT-<day><block>-two_layer.xlsx.

  python tools/alt_lab/engine_days.py 2026-09-15 2026-10-29 ...      (every ALT-<day>*.xlsx block of each day)
"""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

H = Path(__file__).parent
REPO = Path(__file__).resolve().parents[2]
root = Path(json.load(open(REPO / "auto_config.local.json", encoding="utf-8"))["root"])
out_dir = H / "results" / "engine_days"
out_dir.mkdir(parents=True, exist_ok=True)

for day in sys.argv[1:]:
    o = root / f"{pd.Timestamp(day):%B-%Y}" / day / "out"
    for alt_wb in sorted(o.glob(f"ALT-{day}*.xlsx")):
        tag = alt_wb.stem[4:]                                   # <day> or <day>-blockN
        nrb_wb = o / f"NRB-{tag}.xlsx"
        if not nrb_wb.exists():
            print(tag, "no NRB workbook"); continue
        nrb_in = pd.read_excel(alt_wb, sheet_name="Input_NRB_raw")
        rr = pd.read_excel(alt_wb, sheet_name="Input_rmin-rmax")
        snr = pd.read_excel(nrb_wb, sheet_name="SNR")
        tmp = out_dir / f"input-{tag}.xlsx"
        with pd.ExcelWriter(tmp, engine="openpyxl") as w:
            nrb_in.to_excel(w, sheet_name="NRB", index=False)
            rr.to_excel(w, sheet_name="rmin-rmax", index=False)
            if snr.shape[1] == nrb_in.shape[1]:
                snr.columns = nrb_in.columns
                snr.to_excel(w, sheet_name="SNR", index=False)
        out = out_dir / f"ALT-{tag}-two_layer.xlsx"
        cmd = [sys.executable, str(REPO / "pbl_engine.py"), "--nrb", str(tmp), "--sheet", "NRB",
               "--rminrmax_sheet", "rmin-rmax", "--out", str(out), "--detection_mode", "dual", "--profile_rmin", "0",
               "--profile_rmax", "4000", "--tol_m", "250", "--cloud_cap_method", "v2", "--nrb_cloud_cap",
               "--cloud_threshold", "0.3", "--depol_file", str(nrb_wb), "--depol_sheet", "Depol_delta_v",
               "--depol_confirm", "--two_layer"]
        if snr.shape[1] == nrb_in.shape[1]:
            cmd += ["--snr_cap", "--snr_sheet", "SNR", "--snr_cap_min", "3"]
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        print(tag, "engine exit", p.returncode, f"-> {out.name}" if p.returncode == 0 else p.stderr[-600:])
