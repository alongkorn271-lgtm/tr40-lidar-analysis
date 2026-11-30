"""Average A(R) of the 25-27 Nov 2026 roof-closed test (test nights, both channels), built with the
repo's own afterpulse recipe (afterpulse.compute_afterpulse_from_dat: read -> dead-time -> minus the
trimmed pretrigger mean) per channel, shot-weighted over the files. Writes loadable CSVs + a workbook.
--out DIR (default: AR_out next to this script). The copy Auto run uses is in
'file excel and pdf/afterpulse/AfterpulseTest-2026-11-25_27/' (config "afterpulse")."""
import json, sys
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd
REPO = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(REPO))
import nrb_engine as ne  # noqa: E402
import afterpulse as ap  # noqa: E402
H = Path(__file__).parent
cfg = json.load(open(REPO / "auto_config.local.json", encoding="utf-8"))
inbox = Path(cfg["raw_inbox"])
out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else H / "AR_out"
out.mkdir(parents=True, exist_ok=True)
F = pd.read_csv(H / "ap_features2.csv", parse_dates=["start", "stop"]); h = F.stop.dt.hour
use = F[(F.roof_open == 0) & ((h >= 19) | (h < 6))].reset_index(drop=True)
PRE, TRIM, DT, NS = 1024, 24, 4.8, 25e-9
TAG = "2026-11-25_27"

res = {}
for ch, label in (("parallel", "par"), ("perpendicular", "perp")):
    S, W, cnt = None, 0, None
    for f in use.file:
        p_ = inbox / f
        df = ne.read_tr40_dat_ascii(p_, dr_m=3.75, pretrigger_bins=PRE, first_signal_range_m=3.75, channel=ch)
        r = df["range_m"].to_numpy(float)
        ph = ne.dead_time_correct_mhz(df["photon_MHz"].to_numpy(float), DT)
        _, bgp = ne.extract_pretrigger_background(p_, pretrigger_bins=PRE, channel=ch)
        bg = float(np.nanmean(ne.dead_time_correct_mhz(ne.trim_pretrigger_tail(bgp, TRIM), DT)))
        shots = int(use.loc[use.file == f, "shots"].iloc[0])
        A = ph - bg
        S = A * shots if S is None else S + A * shots
        raw_counts = df["photon_MHz"].to_numpy(float) * 1e6 * NS * shots
        cnt = raw_counts if cnt is None else cnt + raw_counts
        W += shots
    A = S / W
    err = np.sqrt(np.maximum(cnt, 1.0)) / (W * NS) / 1e6
    res[label] = (r, A, err)
    if label == "par":       # cross-check against the repo function on one file
        r1, A1 = ap.compute_afterpulse_from_dat(inbox / use.file[0], pretrigger_bins=PRE)
        print("check vs compute_afterpulse_from_dat (1 file, par): max |diff| of A from that file only "
              f"is not comparable to the mean; ranges equal: {np.allclose(r1, r)}")

flash = {"par": 0.0174, "perp": 0.0327}                    # pe/shot in bins 1020-1023 (ap_new.py)
meta = dict(created=f"{datetime.now():%Y-%m-%d %H:%M}", files=len(use), shots=int(use.shots.sum()),
            first=str(use.stop.min()), last=str(use.stop.max()))
for label, (r, A, err) in res.items():
    D = pd.DataFrame({"range_m": r, "afterpulse_MHz": A, "stderr_MHz": err,
                      "afterpulse_per_flash_pe_MHz": A / flash[label]})
    D.to_csv(out / f"AfterpulseA_R-{label}-{TAG}.csv", index=False, float_format="%.6g")
    m = lambda lo, hi: (np.nanmean(A[(r >= lo) & (r < hi)]), np.nanmean(err[(r >= lo) & (r < hi)]) / np.sqrt(((r >= lo) & (r < hi)).sum()))
    print(f"{label}: bins {len(r)} · A(3.75 m) {A[0]:+.5f} MHz · mean 0-150 m {m(0,150)[0]:+.6f} ± {m(0,150)[1]:.6f} · "
          f"150-1500 m {m(150,1500)[0]:+.6f} ± {m(150,1500)[1]:.6f} · 4.5-5.5 km {m(4500,5500)[0]:+.6f} ± {m(4500,5500)[1]:.6f} MHz · "
          f"max |A| beyond 30 m {np.nanmax(np.abs(A[r > 30])):.5f}")

# what switching it on would do: subtract it from a normal night's photon profile
f0 = F[(F.roof_open == 1) & ((h >= 19) | (h < 6))].file.iloc[0]
df0 = ne.read_tr40_dat_ascii(inbox / f0, dr_m=3.75, pretrigger_bins=PRE, first_signal_range_m=3.75)
r0 = df0["range_m"].to_numpy(float); s0 = ne.dead_time_correct_mhz(df0["photon_MHz"].to_numpy(float), DT)
A0 = ap.get_afterpulse("load", r0, out / f"AfterpulseA_R-par-{TAG}.csv")
for lo, hi in ((150, 600), (1500, 5000), (4500, 5500), (10000, 20000)):
    mm = (r0 >= lo) & (r0 < hi)
    print(f"   if enabled on {f0} ({lo}-{hi} m): A {np.mean(A0[mm]):+.6f} MHz vs photon {np.mean(s0[mm]):.3f} MHz "
          f"({100 * np.mean(A0[mm]) / np.mean(s0[mm]):+.4f} %)")

lim = pd.DataFrame([
    ("par", "0.2-1 µs (30-150 m after flash)", 0.34, 4.3), ("par", "1-3 µs (150-450 m)", 0.54, 2.3),
    ("par", "3-10 µs (0.45-1.5 km)", 0.97, 3.2), ("par", "30-37 µs (4.5-5.5 km)", 0.69, 203.1),
    ("perp", "0.2-1 µs (30-150 m after flash)", 0.13, 0.7), ("perp", "1-3 µs (150-450 m)", 0.40, 1.5),
    ("perp", "3-10 µs (0.45-1.5 km)", 0.49, 6.4), ("perp", "30-37 µs (4.5-5.5 km)", 0.39, 2251.8)],
    columns=["channel", "time after flash", "afterpulse ≤ % of test flash (2σ)", "ceiling in a normal run, % of atmosphere"])
readme = [
    ["A(R) เฉลี่ยจากการทดสอบ afterpulse 25–27 พ.ย. 2026 (TR40, ปิดหลังคา, เลเซอร์ยิงทุกรอบ, QS 260)"],
    [f"สร้างเมื่อ {meta['created']} · ไฟล์กลางคืนช่วงทดสอบ {meta['files']} ไฟล์ · {meta['shots']:,} shot · {meta['first']} → {meta['last']}"],
    ["วิธีคำนวณ: แบบเดียวกับ afterpulse.compute_afterpulse_from_dat — อ่านไฟล์ → dead-time (τ 4.8 ns) → ลบค่าเฉลี่ย pretrigger "
     "(1024 bin, ตัด 24 bin ท้าย) → เฉลี่ยถ่วงจำนวน shot · แกนระยะเหมือน pipeline (bin 1024 = 3.75 m, ช่องละ 3.75 m)"],
    ["คอลัมน์: range_m · afterpulse_MHz (ใช้กับ pipeline ได้: GUI Step 3 Depolarization → ช่อง Afterpulse ∥/⊥) · stderr_MHz (Poisson) · "
     "afterpulse_per_flash_pe_MHz (หารด้วยขนาดแสงวาบของการทดสอบ)"],
    ["ผล: ตอนยิงมีแสงรั่วเข้าน้อยมาก ∥ 0.017 / ⊥ 0.033 pe/shot (ช่อง 1020–1023 ก่อนจุดศูนย์ระยะ) — เล็กกว่าสัญญาณช่วงใกล้ตอนวัดจริง "
     "~2×10⁶ เท่า (∥) / ~2×10⁵ เท่า (⊥) · หลัง 0.2 µs ไม่เจอ afterpulse (ดู Upper_limits)"],
    ["การใช้ใน Auto run: ตั้งแต่ 30/11/2569 Auto run ลบ A(R) นี้ใน Step 3 (config \"afterpulse\") เพื่อให้ทุกเทอมของ NRB ครบ — ค่า ≈ 0 ทุกระยะ NRB จึงแทบไม่เปลี่ยน (< 0.01 %) และไม่ใช่ afterpulse ตอนวัดจริง (afterpulse แปรตามขนาดแสงวาบ ซึ่งตอนวัดจริงใหญ่กว่ามาก)"],
    ["สิ่งที่บอกได้: ถ้า afterpulse แปรตามแสงวาบแบบเส้นตรง ช่วงใกล้–1.5 km afterpulse ≤ ไม่กี่ % ของสัญญาณ · ที่ 4.5–5.5 km "
     "(คาลิเบรต δ / อ้างอิง Fernald) ยังสรุปไม่ได้ — ต้องวัดใหม่ด้วยแสงวาบที่ใหญ่ขึ้นแบบควบคุม (~0.4 pe/shot ∥, ~7 pe/shot ⊥)"],
    ["สคริปต์ที่สร้าง: tools/afterpulse/ap_make_AR.py ใน repo · ไฟล์ชุดนี้อยู่ใน repo ที่ 'file excel and pdf/afterpulse/AfterpulseTest-2026-11-25_27/' — รายละเอียดใน DCT-04-Log 25–27 พ.ย. (สิ่งที่ได้จากวันนี้)"],
]
with pd.ExcelWriter(out / f"AfterpulseA_R-{TAG}.xlsx", engine="openpyxl") as xw:
    pd.DataFrame(readme, columns=["README"]).to_excel(xw, sheet_name="README", index=False)
    for label, (r, A, err) in res.items():
        pd.DataFrame({"range_m": r, "afterpulse_MHz": A, "stderr_MHz": err,
                      "afterpulse_per_flash_pe_MHz": A / flash[label]}).to_excel(xw, sheet_name=f"A_R_{label}", index=False)
    lim.to_excel(xw, sheet_name="Upper_limits", index=False)
    use[["file", "start", "stop", "shots", "qs", "in_t"]].to_excel(xw, sheet_name="Files", index=False)
print("written:", sorted(p.name for p in out.iterdir()), "->", out)
