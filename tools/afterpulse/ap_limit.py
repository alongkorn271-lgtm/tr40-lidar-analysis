"""How far does the roof-closed test constrain afterpulse in normal operation?
2-sigma upper limit per flash photo-electron (test nights), scaled by the normal near-field flash."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
REPO = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(REPO))
import licel_binary_reader as lb, nrb_engine as ne  # noqa: E402
H = Path(__file__).parent
inbox = Path(json.load(open(REPO / "auto_config.local.json", encoding="utf-8"))["raw_inbox"])
F = pd.read_csv(H / "ap_features2.csv", parse_dates=["stop"]); h = F.stop.dt.hour
NS, PRE, T0, GLUE = 25e-9, 1024, 1021, {"par": 86.0, "perp": 95.0}

def stack(files):
    S, n = {}, 0
    for f in files:
        rf = lb.parse_raw_file(inbox / f); arr = lb.raw_file_to_array(rf); n += rf.shots
        for c0, ch in ((0, "par"), (4, "perp")):
            A, P = S.setdefault(ch, [0, 0])
            S[ch] = [A + arr[:, c0] * rf.shots, P + ne.dead_time_correct_mhz(arr[:, c0 + 2], 4.8) * rf.shots]
    return {ch: (A / n, P / n) for ch, (A, P) in S.items()}, n

test, nt = stack(F[(F.roof_open == 0) & ((h >= 19) | (h < 6))].file)
norm, nn = stack(F[(F.roof_open == 1) & ((h >= 19) | (h < 6))].file[:20])
wins = [("0.2-1 µs (30-150 m after flash)", 8, 40), ("1-3 µs (150-450 m)", 40, 120),
        ("3-10 µs (0.45-1.5 km)", 120, 400), ("30-37 µs (4.5-5.5 km)", 1200, 1467)]
for ch in ("par", "perp"):
    a, p = test[ch]; bp = p[:PRE - 24].mean()
    flash = (p[T0 - 2:T0 + 3] - bp).sum() * 1e6 * NS                     # pe/shot in the test flash
    an, pn = norm[ch]; ban = an[:PRE - 24].mean()
    # normal near-field flash from the analog (rail-limited -> lower bound), 150 m of signal around t0
    nflash = (an[T0 - 2:T0 + 40] - ban).clip(min=0).sum() * GLUE[ch] * 1e6 * NS
    print(f"== {ch}: test flash {flash:.4f} pe/shot · normal near-field (analog, ≥) {nflash:,.0f} pe/shot · scale ×{nflash / flash:,.0f}")
    for name, lo, hi in wins:
        seg = p[T0 + lo:T0 + hi]
        exc = seg.mean() - bp
        cnt = max(seg.mean() * 1e6 * NS * nt * len(seg), 1)
        sig = np.sqrt(cnt) / (len(seg) * nt * NS) / 1e6                   # MHz
        lim = max(exc, 0) + 2 * sig                                          # 2σ upper limit, MHz
        frac = lim * 1e6 * NS * len(seg) / flash                             # afterpulse pe per flash pe in window
        worst = lim * nflash / flash                                         # MHz in normal operation
        atm = pn[T0 + lo:T0 + hi].mean() - pn[:PRE - 24].mean()
        print(f"   {name:32s} test excess {exc * 1e3:+.3f} kHz (≤ {lim * 1e3:.3f}) · ≤ {frac * 100:.2f} % of flash · "
              f"normal-run ceiling ≤ {worst:,.2f} MHz vs atmosphere {atm:,.2f} MHz ({100 * worst / atm:,.1f} %)")
