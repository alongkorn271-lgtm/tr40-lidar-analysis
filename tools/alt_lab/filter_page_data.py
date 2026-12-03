"""Compact data for the before/after filter page: background points, the 1 Dec calibration step and median
SNR profiles (midday 13:00-14:30, night 00:00-05:00) every 150 m to 11.4 km. Writes results/filter_page_data.json."""
import json
import sys
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

H = Path(__file__).parent
sys.path.insert(0, str(H))
from filter_check import day_books, FILTER_AT  # noqa: E402
from filter_summary import SNR_DAYS, wide  # noqa: E402

B = pd.read_csv(H / "results" / "filter_background.csv", parse_dates=["t"])
bg = [[round(h, 2), round(p, 5), round(q, 5), int(a)] for h, p, q, a in zip(B.hour, B.bg_ph_par, B.bg_ph_perp, B.after)]
cstep = []
for f in day_books("2026-12-01", "NRB"):
    q = pd.read_excel(f, sheet_name="QC_calibration")
    for t, c, s in zip(pd.to_datetime(q.time), q.C, q.cal_status):
        if s == "ok":
            cstep.append([round(t.hour + t.minute / 60, 2), round(float(c), 3)])
grid = np.arange(150, 11401, 150)
acc = {}
for day in SNR_DAYS:
    for f in day_books(day, "NRB"):
        wb = openpyxl.load_workbook(f, read_only=True, data_only=True)
        r, t, Sco = wide(wb, "SNR_co", 3100)
        _, _, Scr = wide(wb, "SNR_cross", 3100)
        wb.close()
        for j, tt in enumerate(t):
            h = tt.hour + tt.minute / 60
            per = "midday" if 13 <= h <= 14.5 else ("night" if h < 5 else None)
            if per is None:
                continue
            k = (per, "after" if tt >= FILTER_AT else "before")
            for ch, S in (("par", Sco), ("perp", Scr)):
                acc.setdefault(k + (ch,), []).append(np.interp(grid, r, S[:, j], left=np.nan, right=np.nan))
        print(f.name, flush=True)
snr = {"|".join(k): {"n": len(v), "y": [None if not np.isfinite(x) else round(float(x), 2)
                                        for x in np.nanmedian(np.vstack(v), axis=0)]} for k, v in acc.items()}
out = {"bg": bg, "cstep": cstep, "grid_m": grid.tolist(), "snr": snr}
(H / "results" / "filter_page_data.json").write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
print("ok", {k: v["n"] for k, v in snr.items()})
