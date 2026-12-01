"""Cache, per November day, what the ALT engine saw: NRB input (ALT workbook Input_NRB_raw),
SNR (NRB workbook 'SNR'), the reported ALT columns, and the MPL PBL/cloud per profile.
Read-only on the team folder; writes cache/<day>.npz + cache/<day>_alt.csv."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

H = Path(__file__).parent
C = H / "cache"
C.mkdir(exist_ok=True)
REPO = Path(__file__).resolve().parents[2]
root = Path(json.load(open(REPO / "auto_config.local.json", encoding="utf-8"))["root"])


def wide(path, sheet):
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = wb[sheet].iter_rows(values_only=True)
    hdr = next(rows)
    data = np.array([[np.nan if v is None else v for v in r] for r in rows], dtype=float)
    wb.close()
    return data[:, 0], [pd.Timestamp(h) for h in hdr[1:]], data[:, 1:]


def table(path, sheet):
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = list(wb[sheet].iter_rows(values_only=True))
    wb.close()
    return pd.DataFrame(rows[1:], columns=rows[0])


want = sys.argv[1:]
for dd in sorted(p for p in (root / "November-2026").iterdir() if p.is_dir() and re.match(r"\d{4}-\d{2}-\d{2}$", p.name)):
    day = dd.name
    if want and day not in want:
        continue
    out = dd / "out"
    alt, nrb, mpl = out / f"ALT-{day}.xlsx", out / f"NRB-{day}.xlsx", out / f"MPL-{day}.xlsx"
    if not (alt.exists() and nrb.exists()):
        continue
    if (C / f"{day}.npz").exists() and "--force" not in sys.argv:
        print(day, "cached"); continue
    r, t, Y = wide(alt, "Input_NRB_raw")
    rs, ts, S = wide(nrb, "SNR")
    Smap = {tt: S[:, j] for j, tt in enumerate(ts)}
    Sa = np.full_like(Y, np.nan)
    for j, tt in enumerate(t):                       # match by nearest time (within 2 min)
        k = min(ts, key=lambda x: abs(x - tt)) if ts else None
        if k is not None and abs(k - tt) <= pd.Timedelta("2min"):
            Sa[:, j] = np.interp(r, rs, Smap[k], left=np.nan, right=np.nan)
    a = table(alt, "ALT_results")
    a.to_csv(C / f"{day}_alt.csv", index=False, encoding="utf-8-sig")
    if mpl.exists():
        m = table(mpl, "rmin-rmax")[["Time", "PBL from MPL (m)", "Cloud1 base (m)"]]
        m.to_csv(C / f"{day}_mpl.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(C / f"{day}.npz", r=r, Y=Y, S=Sa, t=np.array([x.value for x in t]))
    print(day, Y.shape, "snr cols", int(np.isfinite(Sa).any(axis=0).sum()), flush=True)
print("done")
