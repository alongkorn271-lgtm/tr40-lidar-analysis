"""November 2026: Mini-MPL's own PBL (5 min) and our ALT (per TR40 file), read-only from the
auto-run outputs. Writes mpl_pbl.csv and alt.csv next to this script."""
import json
import re
from pathlib import Path

import openpyxl
import pandas as pd

HERE = Path(__file__).parent
REPO = Path(__file__).resolve().parents[2]
root = Path(json.load(open(REPO / "auto_config.local.json", encoding="utf-8"))["root"])
month = root / "November-2026"


def sheet(path, name):
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = list(wb[name].iter_rows(values_only=True))
    wb.close()
    return pd.DataFrame(rows[1:], columns=rows[0])


M, A = [], []
for dd in sorted(p for p in month.iterdir() if p.is_dir() and re.match(r"\d{4}-\d{2}-\d{2}$", p.name)):
    out = dd / "out"
    for f in sorted(out.glob(f"MPL-{dd.name}*.xlsx")):
        m = sheet(f, "rmin-rmax")
        m = m[["Time", "PBL from MPL (m)", "N clouds", "Cloud1 base (m)"]].copy()
        m["day"] = dd.name
        M.append(m)
        break
    for f in sorted(out.glob(f"ALT-{dd.name}*.xlsx")):
        a = sheet(f, "ALT_results")
        keep = ["Time", "Detection_mode", "ALT_selected_source", "Status", "ALT_TR40_m", "ALT_MPL_m",
                "ALT_guided_m", "ALT_profile_m", "ALT_same_method_MPL_m"]
        a = a[[c for c in keep if c in a.columns]].copy()
        a["day"], a["file"] = dd.name, f.name
        A.append(a)
    print(dd.name, "mpl" if M and M[-1]["day"].iat[0] == dd.name else "-",
          "alt" if A and A[-1]["day"].iat[0] == dd.name else "-", flush=True)

pd.concat(M, ignore_index=True).to_csv(HERE / "results" / "mpl_pbl.csv", index=False, encoding="utf-8-sig")
pd.concat(A, ignore_index=True).to_csv(HERE / "results" / "alt.csv", index=False, encoding="utf-8-sig")
print("done")
