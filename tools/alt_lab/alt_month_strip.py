"""Our ALT through the whole of November 2026, day after day.

Top: daily medians of our ALT (TR40 alone, ALT_upper_m) by day (10-17 h) and by night (21-06 h), with the MPL
pbls for reference. Below: four strips of eight days with the TR40 parallel NRB as background (each profile
scaled by its own 0.2-1 km median, 0.1-1.2, dark = more aerosol), our upper top (solid) and lower top
(dashed, two layers kept), and the MPL pbls every 5 min (thin orange). Days without TR40 data are blank.
Reads the bench cache (build_cache.py). Writes results/alt_month_strip.png.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).parent
sys.path.insert(0, str(H))
import alt_lab as L  # noqa: E402

C_OURS, C_MPL = "#1f4e9c", "#e08a00"
THAI = "Leelawadee UI"
SLOT_MIN = 30
ROWS = [("2026-11-01", 8), ("2026-11-09", 8), ("2026-11-17", 8), ("2026-11-25", 8)]


def load():
    prof, alt, mpl = [], [], []
    for f in sorted(L.C.glob("2026-11-*.npz")):
        day = f.stem
        z = np.load(f)
        r, Y, t = z["r"], z["Y"], pd.to_datetime(z["t"])
        band = (r >= 200) & (r <= 1000)
        ref = np.nanmedian(np.where(Y[band] > 0, Y[band], np.nan), axis=0)
        keep = (r >= 150) & (r <= 4000)
        for j, tt in enumerate(t):
            prof.append((tt, Y[keep, j] / ref[j]))
        a = pd.read_csv(L.C / f"{day}_alt.csv", parse_dates=["Time"])
        if "ALT_conf" not in a:
            a["ALT_conf"] = ""
        alt.append(a[["Time", "ALT_upper_m", "ALT_lower_m", "two_layer_kept", "ALT_conf"]])
        mp = L.C / f"{day}_mpl.csv"
        if mp.exists():
            m = pd.read_csv(mp, parse_dates=["Time"])
            mpl.append(m[["Time", "PBL from MPL (m)"]].rename(columns={"PBL from MPL (m)": "pbls"}))
    r_keep = r[keep]
    A = pd.concat(alt).sort_values("Time").reset_index(drop=True)
    A["lower"] = np.where(A.two_layer_kept.fillna(False).astype(bool), A.ALT_lower_m, np.nan)
    M = pd.concat(mpl).sort_values("Time").reset_index(drop=True)
    M["pbls"] = pd.to_numeric(M.pbls, errors="coerce")
    return prof, r_keep, A, M


def with_breaks(t, y, gap="2h"):
    """Insert NaN where consecutive points are more than `gap` apart, so lines do not bridge data gaps."""
    t, y = pd.DatetimeIndex(t), np.asarray(y, float)
    if len(t) == 0:
        return t, y
    tt, yy = [t[0]], [y[0]]
    for i in range(1, len(t)):
        if t[i] - t[i - 1] > pd.Timedelta(gap):
            tt.append(t[i - 1] + pd.Timedelta("1min")); yy.append(np.nan)
        tt.append(t[i]); yy.append(y[i])
    return pd.DatetimeIndex(tt), np.array(yy)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    prof, r, A, M = load()
    times = pd.DatetimeIndex([p[0] for p in prof])

    fig = plt.figure(figsize=(19, 27))
    gs = fig.add_gridspec(5, 1, height_ratios=[0.9, 1.4, 1.4, 1.4, 1.0], hspace=0.38,
                          left=0.045, right=0.99, top=0.955, bottom=0.095)
    # 1) daily medians
    ax = fig.add_subplot(gs[0])
    days = pd.date_range("2026-11-01", "2026-11-30", freq="D")
    A["date"] = A.Time.dt.normalize()
    A["h"] = A.Time.dt.hour
    M["date"] = M.Time.dt.normalize()
    M["h"] = M.Time.dt.hour
    rows = []
    for d in days:
        a = A[A.date == d]
        a_n = A[((A.date == d) & (A.h >= 21)) | ((A.date == d + pd.Timedelta("1D")) & (A.h < 6))]
        m = M[M.date == d]
        m_n = M[((M.date == d) & (M.h >= 21)) | ((M.date == d + pd.Timedelta("1D")) & (M.h < 6))]
        rows.append(dict(d=d, ours_day=a[(a.h >= 10) & (a.h < 17)].ALT_upper_m.median(), ours_night=a_n.ALT_upper_m.median(),
                         mpl_day=m[(m.h >= 10) & (m.h < 17)].pbls.median(), mpl_night=m_n.pbls.median(), n=len(a)))
    S = pd.DataFrame(rows)
    x = S.d + pd.Timedelta("12h")
    ax.plot(x, S.ours_day / 1000, "o-", color=C_OURS, lw=1.8, ms=6, label="our ALT, day (10-17 h)")
    ax.plot(x, S.ours_night / 1000, "s--", color=C_OURS, lw=1.2, ms=5, mfc="white", label="our ALT, night (21-06 h)")
    ax.plot(x, S.mpl_day / 1000, "o-", color=C_MPL, lw=1.4, ms=5, alpha=0.9, label="MPL pbls, day")
    ax.plot(x, S.mpl_night / 1000, "s--", color=C_MPL, lw=1.0, ms=4, mfc="white", alpha=0.9, label="MPL pbls, night")
    for _, rr in S[S.n == 0].iterrows():
        ax.axvspan(rr.d, rr.d + pd.Timedelta("1D"), color="#efefef", lw=0)
    ax.set_xlim(days[0], days[-1] + pd.Timedelta("1D"))
    ax.set_ylim(0, 3.5)
    ax.set_ylabel("height (km AGL)")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set_title("Daily medians of our ALT (TR40 alone) and the MPL pbls, November 2026 (grey days: no TR40 data)",
                 loc="left", fontsize=11, fontweight="bold")
    ax.legend(frameon=False, ncol=4, fontsize=9.5, loc="upper left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    # 2) strips of eight days
    for k, (start, ndays) in enumerate(ROWS):
        ax = fig.add_subplot(gs[k + 1])
        t0 = pd.Timestamp(start)
        t1 = t0 + pd.Timedelta(days=ndays)
        grid = pd.date_range(t0, t1, freq="10min")
        mid = grid[:-1] + pd.Timedelta("5min")
        img = np.full((r.size, mid.size), np.nan)
        sel = np.where((times >= t0 - pd.Timedelta("1h")) & (times <= t1 + pd.Timedelta("1h")))[0]
        if sel.size:
            tt = times[sel]
            for c, m in enumerate(mid):
                # the latest profile that had started by this cell (file time = end of a ~5-min acquisition),
                # held until the next one or SLOT_MIN at most
                j = int(np.searchsorted(tt, m + pd.Timedelta("5min"), side="right")) - 1
                if j < 0:
                    continue
                dt = (m - tt[j]).total_seconds() / 60
                if -5 <= dt <= SLOT_MIN - 5:
                    img[:, c] = prof[sel[j]][1]
        ax.set_facecolor("white")
        ax.pcolormesh(mid, r / 1000, img, cmap="Greys", vmin=0.1, vmax=1.2, shading="nearest", rasterized=True)
        m = M[(M.Time >= t0) & (M.Time < t1)]
        ax.plot(m.Time, m.pbls / 1000, ".", color=C_MPL, ms=2.2, alpha=0.45, zorder=2)     # MPL pbls: faint dots
        a = A[(A.Time >= t0) & (A.Time < t1)]
        tl, yl = with_breaks(a.Time, a.lower / 1000)
        ax.plot(tl, yl, "--", color="#5b8fd6", lw=1.1, alpha=0.95, zorder=3)
        tu, yu = with_breaks(a.Time, a.ALT_upper_m / 1000)
        ax.plot(tu, yu, "-", color=C_OURS, lw=1.9, zorder=4)
        u = (a.ALT_conf.astype(str).str.lower() == "uncertain").to_numpy()     # ALT_conf: hollow = uncertain
        ax.plot(a.Time[~u], a.ALT_upper_m[~u] / 1000, "o", color=C_OURS, ms=3.0, zorder=4)
        ax.plot(a.Time[u], a.ALT_upper_m[u] / 1000, "o", mfc="white", mec=C_OURS, mew=0.8, ms=3.4, ls="none", zorder=5)
        for d in pd.date_range(t0, t1, freq="D"):
            ax.axvline(d, color="#b8b8b8", lw=0.6)
        ax.set_xlim(t0, t1)
        ax.set_ylim(0.15, 4)
        ax.set_ylabel("km AGL")
        ax.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
        ax.tick_params(axis="x", labelsize=8)
        ax.set_title(f"{t0:%d %b} - {(t1 - pd.Timedelta('1D')):%d %b %Y}", loc="left", fontsize=10.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if k == 0:
            from matplotlib.lines import Line2D
            ax.legend(handles=[Line2D([], [], color=C_OURS, marker="o", ms=4, lw=1.5, label="our ALT (upper top, TR40 alone)"),
                               Line2D([], [], color=C_OURS, marker="o", mfc="white", ms=4.5, ls="none",
                                      label="our ALT, uncertain (ALT_conf)"),
                               Line2D([], [], color="#5b8fd6", ls="--", lw=1.1, label="our lower top (two layers kept)"),
                               Line2D([], [], color=C_MPL, marker=".", ls="none", ms=6, label="MPL pbls (every 5 min, faint dots)")],
                      frameon=False, ncol=4, fontsize=9, loc="upper right")
    fig.suptitle("ALT of the TR40 through November 2026", x=0.045, ha="left", fontsize=15, fontweight="bold")
    day_mad = np.nanmedian(np.abs(S.ours_day - S.mpl_day))
    night_bias = np.nanmedian(S.ours_night - S.mpl_night)
    fig.text(0.045, 0.06, "\n".join([
        "อ่านอย่างไร: แถวบน = ค่ากลางรายวันของ ALT ของเรา (น้ำเงิน) กับ pbls ของ MPL (ส้ม) แยกกลางวัน (จุดทึบ) และกลางคืน (จุดโปร่ง) · "
        "วันสีเทา = TR40 ไม่มีข้อมูล (7, 8, 11, 15, 25–29 พ.ย.; 25–27 = ทดสอบ afterpulse)",
        "แถวล่าง 4 แถว = ข้อมูลต่อกันทีละ 8 วัน · พื้นหลังสีเทา = สัญญาณช่อง parallel ของ TR40 (เข้ม = ละอองมาก · ขาว = อากาศสะอาดหรือไม่มีข้อมูล) · "
        "เส้นแนวตั้งบาง = เที่ยงคืน",
        "เส้นน้ำเงินทึบ = ALT ของเรา (ยอดชั้นบน หาจาก TR40 อย่างเดียว) · จุดทึบ = อัลกอริทึมมั่นใจ · จุดโปร่ง = ไม่แน่ใจ (ALT_conf) · "
        "น้ำเงินประ = ยอดชั้นล่างเมื่อมีสองชั้น · จุดส้มจาง = pbls ของ MPL ทุก 5 นาที",
        f"ผล: กลางวัน ALT ของเรากับ pbls ของ MPL ใกล้กัน (ต่างกลาง ๆ {day_mad:.0f} m ต่อวัน) · กลางคืน ALT ของเราต่ำกว่า "
        f"({night_bias:+.0f} m) เพราะ MPL มักกระโดดไปจับชั้นที่ลอยสูง 2.5–4 km",
        "ALT ขึ้นลงตามวัน: กลางวันชั้นผสมหนาขึ้น (ราว 1.5–2.5 km) · กลางคืนถึงเช้าคงที่ราว 1–1.5 km (ยอดชั้นละออง/residual ไม่ใช่ PBL ตามอุณหภูมิ)"]),
        va="top", ha="left", fontsize=10.2, fontfamily=THAI, color="#222222", linespacing=1.6)
    out = H / "results" / "alt_month_strip.png"
    fig.savefig(out, dpi=115, facecolor="white")
    print(S[["d", "ours_day", "ours_night", "mpl_day", "mpl_night", "n"]].round(0).to_string(index=False))
    print("figure:", out)


if __name__ == "__main__":
    main()
