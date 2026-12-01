"""Afterpulse test 25-27 Nov 2026 (+23-25 Nov normal runs for context), WITH the Licel
pretrigger: bins 0..1023 are recorded before the laser fires (background), the range axis
starts after them. Per-channel features + laser log. Read-only on the team folder."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import licel_binary_reader as lb  # noqa: E402
import nrb_engine as ne  # noqa: E402
import env_log  # noqa: E402
cfg = json.load(open(REPO / "auto_config.local.json", encoding="utf-8"))
inbox, envdir = Path(cfg["raw_inbox"]), Path(cfg["env_log_dir"])
H = Path(__file__).parent
files = sorted(f for f in inbox.iterdir() if f.is_file() and f.name[:6] in ("a26B23", "a26B24", "a26B25", "a26B26", "a26B27"))
lay = ne.detect_acquisition_layout(files[0])
PRE, DR = int(lay["pretrigger_bins"]), float(lay["bin_width_m"])
print(len(files), "files | layout", lay, flush=True)
TRIM = 24                                       # last pretrigger bins can carry the trigger edge

rows, sig = [], {}
for f in files:
    rf = lb.parse_raw_file(f)
    assert int(ne.detect_acquisition_layout(f)["pretrigger_bins"]) == PRE
    arr = lb.raw_file_to_array(rf)
    r = 3.75 + (np.arange(arr.shape[0]) - PRE) * DR          # bin PRE -> 3.75 m
    pre = slice(0, PRE - TRIM)
    t0 = pd.to_datetime(rf.start_time, dayfirst=True); t1 = pd.to_datetime(rf.stop_time, dayfirst=True)
    row = dict(file=f.name, start=t0, stop=t1, shots=rf.shots, hv_par=rf.datasets[0].hv)
    for c0, ch in ((0, "par"), (4, "perp")):
        a, p = arr[:, c0], arr[:, c0 + 2]
        pd_ = ne.dead_time_correct_mhz(p, 4.8)
        a0, b0 = np.mean(a[pre]), np.mean(pd_[pre])
        row[f"{ch}_a_pre_mV"], row[f"{ch}_a_pre_sd"] = a0, np.std(a[pre])
        row[f"{ch}_p_pre_MHz"], row[f"{ch}_p_pre_sd"] = b0, np.std(pd_[pre])
        s = r >= 0
        row[f"{ch}_a_peak_mV"] = np.max(a[s & (r < 3000)]) - a0
        row[f"{ch}_a_peak_m"] = r[s][np.argmax(a[s & (r < 30000)][: int(3000 / DR)])] if True else np.nan
        for lo, hi in ((0, 30), (30, 150), (150, 600), (600, 1500), (1500, 5000), (5000, 10000), (10000, 20000), (20000, 29000)):
            m = (r >= lo) & (r < hi)
            row[f"{ch}_a_{lo}_{hi}"] = np.mean(a[m]) - a0
            row[f"{ch}_p_{lo}_{hi}"] = np.mean(pd_[m]) - b0
        sig[(f.name, ch)] = (a[r >= 0] - a0, pd_[r >= 0] - b0)
    rows.append(row)
D = pd.DataFrame(rows)
rr = 3.75 + np.arange(len(sig[(D.file[0], "par")][0])) * DR
np.savez_compressed(H / "signals.npz", r=rr, names=np.array(D.file),
                    **{f"{ch}_{k}": np.array([sig[(n, ch)][j] for n in D.file]).astype(np.float32)
                       for ch in ("par", "perp") for j, k in ((0, "a"), (1, "p"))})
L = env_log.load_laser(envdir, "2026-11-23", "2026-11-27")
def win(t0, t1, col, fn):
    s = L[(L.time >= t0 - pd.Timedelta("3min")) & (L.time <= t1 + pd.Timedelta("1min"))][col]
    return fn(s) if len(s) else np.nan
D["fired"] = [win(a, b, "fire", lambda s: int((s == 1).any())) for a, b in zip(D.start, D.stop)]
D["roof_open"] = [win(a, b, "roof", lambda s: int((s == "ON").any())) for a, b in zip(D.start, D.stop)]
D["qs"] = [win(a, b, "qs", lambda s: float(s.max())) for a, b in zip(D.start, D.stop)]
D["in_t"] = [win(a, b, "in_t", lambda s: float(s.median())) for a, b in zip(D.start, D.stop)]
D.to_csv(H / "ap_features2.csv", index=False, encoding="utf-8-sig")
print("saved", len(D))
