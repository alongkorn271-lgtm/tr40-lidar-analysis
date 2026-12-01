"""S4/S5 check: run pbl_engine.py --two_layer on a few November days (inputs rebuilt from the team's
ALT/NRB workbooks, outputs in results/engine_check/) and compare its ALT_lower_m / ALT_upper_m /
layer delta with the offline bench (results/two_top.csv), and its S5 columns (labels, PBL_m,
RL_top_m) with results/s5_labels.csv (run s5_labels.py first). Read-only on the team folder."""
import json, subprocess, sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).parent
REPO = Path(__file__).resolve().parents[2]
root = Path(json.load(open(REPO / "auto_config.local.json", encoding="utf-8"))["root"])
days = sys.argv[1:] or ["2026-11-02", "2026-11-16", "2026-11-22"]
out_dir = H / "results" / "engine_check"
out_dir.mkdir(parents=True, exist_ok=True)
bench = pd.read_csv(H / "results" / "two_top.csv", parse_dates=["time"])
s5 = pd.read_csv(H / "results" / "s5_labels.csv", parse_dates=["Time"]).set_index("Time")
S5 = ["day_period", "two_layer_kept", "layer1_label", "layer2_label", "PBL_rule", "PBL_m", "RL_top_m", "layer_gap_rise"]
rows = []
for day in days:
    o = root / "November-2026" / day / "out"
    alt_wb, nrb_wb = o / f"ALT-{day}.xlsx", o / f"NRB-{day}.xlsx"
    nrb_in = pd.read_excel(alt_wb, sheet_name="Input_NRB_raw")
    rr = pd.read_excel(alt_wb, sheet_name="Input_rmin-rmax")
    snr = pd.read_excel(nrb_wb, sheet_name="SNR")
    tmp = out_dir / f"input-{day}.xlsx"
    with pd.ExcelWriter(tmp, engine="openpyxl") as w:
        nrb_in.to_excel(w, sheet_name="NRB", index=False)
        rr.to_excel(w, sheet_name="rmin-rmax", index=False)
        if snr.shape[1] == nrb_in.shape[1]:
            snr.columns = nrb_in.columns
            snr.to_excel(w, sheet_name="SNR", index=False)
    out = out_dir / f"ALT-{day}-two_layer.xlsx"
    cmd = [sys.executable, str(REPO / "pbl_engine.py"), "--nrb", str(tmp), "--sheet", "NRB", "--rminrmax_sheet", "rmin-rmax",
           "--out", str(out), "--detection_mode", "dual", "--profile_rmin", "0", "--profile_rmax", "4000", "--tol_m", "250",
           "--cloud_cap_method", "v2", "--nrb_cloud_cap", "--cloud_threshold", "0.3",
           "--depol_file", str(nrb_wb), "--depol_sheet", "Depol_delta_v", "--depol_confirm",
           "--snr_cap", "--snr_sheet", "SNR", "--snr_cap_min", "3", "--two_layer"]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(day, "engine exit", p.returncode, "|", " ".join(l for l in p.stdout.splitlines() if "two_layer" in l or "WARN" in l)[:300])
    if p.returncode:
        print(p.stderr[-1500:]); continue
    A = pd.read_excel(out, sheet_name="ALT_results")
    B = bench[bench.day == day]
    for _, a in A.iterrows():
        b = B.iloc[(B.time - pd.Timestamp(a.Time)).abs().argmin()] if len(B) else None
        if b is None or abs(b.time - pd.Timestamp(a.Time)) > pd.Timedelta("2min"):
            continue
        rows.append(dict(day=day, time=a.Time, eng_lower=a.ALT_lower_m, bench_lower=b.lower, eng_upper=a.ALT_upper_m,
                         bench_upper=b.upper, eng_d1=a.layer1_delta_v, bench_d1=b.d1, eng_d2=a.layer2_delta_v, bench_d2=b.d2,
                         depol_alt=a.ALT_depol_m, dp1=a.layer1_delta_p, dp2=a.layer2_delta_p,
                         **{f"eng_{c}": a.get(c) for c in S5},
                         **{f"bench_{c}": (s5.loc[b.time, c] if b.time in s5.index else np.nan) for c in S5}))
C = pd.DataFrame(rows)
C.to_csv(out_dir / "engine_vs_bench.csv", index=False, encoding="utf-8-sig")
for k in ("lower", "upper"):
    d = (C[f"eng_{k}"] - C[f"bench_{k}"]).abs()
    both = C[f"eng_{k}"].notna() & C[f"bench_{k}"].notna()
    print(f"{k}: profiles {len(C)} · both found {both.sum()} · identical (< 1 m) {(d[both] < 1).mean() * 100:.0f} % · "
          f"max |diff| {d[both].max():.0f} m · found only by one {int((C[f'eng_{k}'].notna() ^ C[f'bench_{k}'].notna()).sum())}")
for k in ("d1", "d2"):
    m = C[f"eng_{k}"].notna() & C[f"bench_{k}"].notna()
    print(f"{k}: median |diff| {np.median(np.abs(C.loc[m, f'eng_{k}'] - C.loc[m, f'bench_{k}'])):.2e} over {m.sum()}")
print("ALT_depol_m now: min", C.depol_alt.min(), "· share at 401 m", f"{(C.depol_alt.round() == 401).mean() * 100:.0f} %",
      "· median", C.depol_alt.median())
print("delta_p (R_att) layer1 / layer2 medians:", round(C.dp1.median(), 4), round(C.dp2.median(), 4))

print("S5 columns, engine vs bench (same profile):")
for c in S5:
    e, b = C[f"eng_{c}"], C[f"bench_{c}"]
    if c in ("PBL_m", "RL_top_m", "layer_gap_rise"):
        same = ((e - b).abs() < (1e-6 if c == "layer_gap_rise" else 1)) | (e.isna() & b.isna())
    else:
        same = (e.astype(str) == b.astype(str)) | (e.isna() & b.isna())
    print(f"  {c:15s} same {same.mean() * 100:5.1f} %" + ("" if same.all() else
          "  e.g. " + "; ".join(f"{t:%d %H:%M} {x}/{y}" for t, x, y in zip(C.time[~same][:3], e[~same][:3], b[~same][:3]))))
