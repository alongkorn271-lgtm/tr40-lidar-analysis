"""How does the analog/photon glue behave after the 532 nm 0.2 nm filter (2026-12-01 18:30 local)?

From the Auto run NRB workbooks (read-only), per profile and channel:
  path        which glue the profile got (QC glue_mode | glue_fit_mode): own night fit, the night's gain by day,
              photon only (PMT over-current, day guard), ...
  solar_dc    pre-trigger analog above the dark offset, mV (QC; the PMT limit is 5 mV)
  agree_zone  in the blend zone (QC blend_r1..r2): median(PhotonDT - b) / median(AnalogScaled - b_a), b / b_a = the
              medians at 20-29 km. 1 = the two halves of the glued profile meet without a step.
  agree_win   the same over the bins whose photon signal (PhotonDT - b) is 10-40 MHz, 300 m - 8 km
  gain_free   least squares PhotonDT vs Analog with a free offset over that window: the gain this profile itself
              shows, against the gain used (QC slope; by day = the night's gain)
Days: 16-24 + 28-30 Nov, 1 Dec (both blocks), 2 Dec. Writes results/glue_check.csv and prints the table.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

H = Path(__file__).parent
sys.path.insert(0, str(H))
from filter_check import FILTER_AT, day_books  # noqa: E402

DAYS = [f"2026-11-{d:02d}" for d in (16, 17, 18, 19, 20, 21, 22, 23, 24, 28, 29, 30)] + ["2026-12-01", "2026-12-02"]


def sheet(wb, name):
    rows = wb[name].iter_rows(values_only=True)
    hdr = next(rows)
    d = np.array([[np.nan if v is None else v for v in r] for r in rows], dtype=float)
    return [pd.Timestamp(h) for h in hdr[1:]], d[:, 0], d[:, 1:]


def book(f: Path):
    q = pd.read_excel(f, sheet_name="QC_calibration")
    q["t"] = pd.to_datetime(q["time"], errors="coerce")
    wb = openpyxl.load_workbook(f, read_only=True, data_only=True)
    out = []
    for ch in ("par", "perp"):
        t, r, A = sheet(wb, f"Analog_{ch}")
        _, _, P = sheet(wb, f"PhotonDT_{ch}")
        _, _, S = sheet(wb, f"AnalogScaled_{ch}")
        far = (r >= 20000) & (r <= 29000)
        for j, tt in enumerate(t):
            k = (q.t - tt).abs().idxmin()
            if abs(q.t[k] - tt) > pd.Timedelta("2min"):
                continue
            row = {"t": tt, "ch": ch, "path": f"{q[f'{ch}_glue_mode'][k]} | {q[f'{ch}_glue_fit_mode'][k]}",
                   "solar_dc": q[f"{ch}_solar_dc_mv"][k], "slope": q[f"{ch}_slope"][k], "bg": q[f"bg_{ch}_mhz"][k]}
            p, s, a = P[:, j], S[:, j], A[:, j]
            b, ba = np.nanmedian(p[far]), np.nanmedian(s[far])
            r1, r2 = q[f"{ch}_blend_r1_used_m"][k], q[f"{ch}_blend_r2_used_m"][k]
            z = (r >= r1) & (r <= r2) & np.isfinite(p) & np.isfinite(s)
            if z.sum() > 10 and np.nanmedian(s[z]) - ba > 0:
                row["agree_zone"] = (np.nanmedian(p[z]) - b) / (np.nanmedian(s[z]) - ba)
            w = (r >= 300) & (r <= 8000) & np.isfinite(p) & np.isfinite(s) & np.isfinite(a) & (p - b >= 10) & (p - b <= 40)
            if w.sum() > 20:
                if np.nanmedian(s[w]) - ba > 0:
                    row["agree_win"] = (np.nanmedian(p[w]) - b) / (np.nanmedian(s[w]) - ba)
                if np.ptp(a[w]) > 0:
                    row["gain_free"] = float(np.polyfit(a[w], p[w], 1)[0])
            out.append(row)
    wb.close()
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rows = []
    for day in DAYS:
        for f in day_books(day, "NRB"):
            rows += book(f)
        print(day, "done", flush=True)
    D = pd.DataFrame(rows)
    D["after"] = D.t >= FILTER_AT
    h = D.t.dt.hour + D.t.dt.minute / 60
    D["period"] = np.select([(h >= 9) & (h < 16), (h >= 20) | (h < 5)], ["day", "night"], "twilight")
    D["glued"] = ~D.path.str.contains("photon_only")
    D.to_csv(H / "results" / "glue_check.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    for ch in ("par", "perp"):
        d = D[D.ch == ch]
        g = d.groupby(["period", "after"])
        gl = d[d.glued].groupby(["period", "after"])
        T = pd.DataFrame({
            "n": g.size(), "glued %": (g.glued.mean() * 100).round(0),
            "solar DC mV": g.solar_dc.median().round(2),
            "gain used": gl.slope.median().round(1), "gain free": gl.gain_free.median().round(1),
            "agree zone": gl.agree_zone.median().round(3),
            "zone IQR": gl.agree_zone.apply(lambda s: f"{s.quantile(.25):.2f}-{s.quantile(.75):.2f}"),
            "agree 10-40": gl.agree_win.median().round(3)})
        print(f"\n=== {ch}")
        print(T.to_string())


if __name__ == "__main__":
    main()
