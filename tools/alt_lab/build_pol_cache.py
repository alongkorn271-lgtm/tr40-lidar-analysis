"""Cache the per-channel NRB (∥ = co, ⊥ = cross), their SNR and delta_v up to 6 km for each
November day (NRB workbook). Read-only on the team folder -> cache/<day>_pol.npz."""
import json, re, sys
from pathlib import Path
import numpy as np, openpyxl, pandas as pd

H = Path(__file__).parent; C = H / "cache"
REPO = Path(__file__).resolve().parents[2]
root = Path(json.load(open(REPO / "auto_config.local.json", encoding="utf-8"))["root"])
SHEETS = ["NRB_co", "NRB_cross", "SNR_co", "SNR_cross", "Depol_delta_v"]
MAXROW = 1602                      # 3.75 m bins -> 6 km

MONTHS = [a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--month=")] or ["November-2026"]
for dd in sorted(p for m in MONTHS for p in (root / m).iterdir() if p.is_dir() and re.match(r"\d{4}-\d{2}-\d{2}$", p.name)):
    day = dd.name
    files = [dd / "out" / f"NRB-{day}.xlsx"]          # or one workbook per setting block (-block<n>)
    if not files[0].exists():
        files = sorted((dd / "out").glob(f"NRB-{day}-block*.xlsx"))
    if not files or not (C / f"{day}.npz").exists():
        continue
    if (H / "cache_pol" / f"{day}_pol.npz").exists() and "--force" not in sys.argv:
        print(day, "cached"); continue
    out, t = {}, []
    for f in files:
        wb = openpyxl.load_workbook(f, read_only=True, data_only=True)
        tf = None
        for s in SHEETS:
            rows = wb[s].iter_rows(max_row=MAXROW, values_only=True)
            hdr = next(rows)
            d = np.array([[np.nan if v is None else v for v in r] for r in rows], dtype=float)
            tt = [pd.Timestamp(h) for h in hdr[1:]]
            if tf is None:
                tf = tt
                out.setdefault("r", d[:, 0])
            assert tt == tf, (day, s)
            out[s] = np.hstack([out[s], d[:, 1:]]) if s in out else d[:, 1:]
        t += tf
        wb.close()
    np.savez_compressed(H / "cache_pol" / f"{day}_pol.npz", t=np.array([x.value for x in t]), **out)
    print(day, out["NRB_co"].shape, flush=True)
print("done")
