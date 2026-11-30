"""Cache the Fernald aerosol backscatter (beta_aer, m^-1 sr^-1) up to 6 km for each November day
(Fernald-<day>.xlsx in the team folder, read-only) -> cache_pol/<day>_fern.npz."""
import json, re, sys
from pathlib import Path
import numpy as np, openpyxl, pandas as pd

H = Path(__file__).parent
REPO = Path(__file__).resolve().parents[2]
root = Path(json.load(open(REPO / "auto_config.local.json", encoding="utf-8"))["root"])
MAXROW = 1602                                   # 3.75 m bins -> 6 km
for dd in sorted(p for p in (root / "November-2026").iterdir() if p.is_dir() and re.match(r"\d{4}-\d{2}-\d{2}$", p.name)):
    day, f = dd.name, dd / "out" / f"Fernald-{dd.name}.xlsx"
    dst = H / "cache_pol" / f"{day}_fern.npz"
    if not f.exists() or not (H / "cache" / f"{day}.npz").exists():
        continue
    if dst.exists() and "--force" not in sys.argv:
        print(day, "cached"); continue
    wb = openpyxl.load_workbook(f, read_only=True, data_only=True)
    rows = wb["Fernald_beta_aer"].iter_rows(max_row=MAXROW, values_only=True)
    hdr = next(rows)
    d = np.array([[np.nan if v is None else v for v in r] for r in rows], dtype=float)
    wb.close()
    t = np.array([pd.Timestamp(h).value for h in hdr[1:]])
    np.savez_compressed(dst, t=t, r=d[:, 0], beta_aer=d[:, 1:])
    print(day, d.shape, flush=True)
print("done")
