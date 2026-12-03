"""Figures: what our ALT is and how it compares (Nov 2026 TR40), with a Thai explanation under every panel.

Definitions shown on the figures
  our ALT (ALT_upper_m)   TR40 alone: the height where the parallel NRB falls most steeply (height-adaptive Haar
                          on the FFT-smoothed profile), the highest edge at least 70 % as strong as the strongest,
                          searched 0.3-4 km below clouds and where SNR >= 3. ALT_lower_m = the lower top when two
                          layers are kept.
  MPL-guided ALT          ALT_TR40_m as written by the ALT step ("dual" mode): the edge searched only within
                          MPL pbls +/- 300 m, so it is not independent of the MPL.
  MPL pbls                SigmaMPL's "PBL": in practice the aerosol / residual-layer top.
  radiosonde PBL          Chiang Mai 48327, parcel method (theta_v = surface + 0.5 K), 07:00 and 19:00 local.
  AOD check               AOD has no height, so it cannot check ALT directly; instead the share of the Fernald
                          extinction (150 m - 5 km) that lies below our ALT.

Writes results/alt_compare_overview.png and results/alt_compare_example_<day>.png.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).parent
REPO = H.parents[1]
sys.path.insert(0, str(H))
sys.path.insert(0, str(REPO))
import alt_lab as L  # noqa: E402

ROOT = Path(json.load(open(REPO / "auto_config.local.json", encoding="utf-8"))["root"]) / "November-2026"
C_OURS, C_LOW, C_GUIDED, C_MPL, C_SONDE = "#1f4e9c", "#1f4e9c", "#d1495b", "#6f6e69", "#e08a00"
THAI = "Leelawadee UI"          # a Windows font with Thai glyphs, for the explanations under the panels


def tr40_month():
    """Per TR40 profile: our tops, the MPL-guided ALT, MPL pbls and the usable-reference flag (bench rules)."""
    profs = L.load()
    rows = []
    alt = {}
    for p in profs:
        d = p["day"]
        if d not in alt:
            alt[d] = pd.read_csv(L.C / f"{d}_alt.csv", parse_dates=["Time"])
        a = alt[d]
        j = int(np.argmin(np.abs(a.Time - p["t"])))
        r = a.iloc[j]
        rows.append(dict(day=d, t=p["t"], hour=p["t"].hour + p["t"].minute / 60, ours=r.get("ALT_upper_m"),
                         lower=r.get("ALT_lower_m") if bool(r.get("two_layer_kept", False)) else np.nan,
                         guided=r.get("ALT_TR40_m"), mpl=p["mpl"],
                         unc=str(r.get("ALT_conf", "")).lower() == "uncertain",
                         ref=bool(np.isfinite(p["mpl"]) and not p["lowcloud"] and 300 <= p["mpl"] <= 3700
                                  and not (np.isfinite(p["mpl_spread"]) and p["mpl_spread"] > 500))))
    return pd.DataFrame(rows), profs


def aod_share(D: pd.DataFrame) -> np.ndarray:
    out = []
    for day, g in D.groupby("day"):
        f = ROOT / day / "out" / f"Fernald-{day}.xlsx"
        if not f.exists():
            continue
        A = pd.read_excel(f, sheet_name="Fernald_alpha_aer")
        r = A.iloc[:, 0].to_numpy(float)
        cols = {pd.Timestamp(c): c for c in A.columns[1:]}
        for _, row in g.iterrows():
            if not np.isfinite(row.ours):
                continue
            k = min(cols, key=lambda t: abs(t - row.t)) if cols else None
            if k is None or abs(k - row.t) > pd.Timedelta("2min"):
                continue
            a = pd.to_numeric(A[cols[k]], errors="coerce").to_numpy(float)
            m = (r >= 150) & (r <= 5000) & np.isfinite(a)
            if m.sum() < 10 or np.trapezoid(a[m], r[m]) <= 0:
                continue
            below = m & (r <= row.ours)
            out.append(np.trapezoid(a[below], r[below]) / np.trapezoid(a[m], r[m]))
    return np.array(out)


def stats(x, y):
    d = (np.asarray(x, float) - np.asarray(y, float))
    d = d[np.isfinite(d)]
    return np.median(np.abs(d)), np.median(d), d.size


def scatter(ax, x, y, color, title, xlabel, ylabel, hollow=None):
    """1 point per profile; points flagged in `hollow` (ALT_conf "uncertain") are drawn as open circles."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    h = np.zeros(len(x), bool) if hollow is None else np.asarray(hollow, bool)
    ax.scatter(x[ok & ~h] / 1000, y[ok & ~h] / 1000, s=10, color=color, alpha=0.55, edgecolors="none")
    if h.any():
        ax.scatter(x[ok & h] / 1000, y[ok & h] / 1000, s=13, facecolors="none", edgecolors=color, linewidths=0.7,
                   alpha=0.7)
    ax.plot([0, 4], [0, 4], color="#9a9a9a", lw=0.8, ls="--")
    mad, bias, n = stats(y, x)
    ax.set_title(f"{title}\nmedian |Δ| {mad:.0f} m · bias {bias:+.0f} m · n {n}", loc="left", fontsize=9.5)
    ax.set_xlim(0, 4); ax.set_ylim(0, 4)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)


def caption(fig, ax, lines, dy=0.058):
    """Thai explanation under a panel (figure coordinates, below the x-axis label)."""
    pos = ax.get_position()
    fig.text(pos.x0, pos.y0 - dy, "\n".join(lines), va="top", ha="left", fontsize=9.3, fontfamily=THAI,
             color="#222222", linespacing=1.5)


def overview(D: pd.DataFrame, S: pd.DataFrame, share: np.ndarray, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 15.0))
    fig.subplots_adjust(left=0.05, right=0.985, top=0.935, bottom=0.19, hspace=0.55, wspace=0.3)
    for ax in axes.ravel():
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    R = D[D.ref]
    scatter(axes[0, 0], R.mpl, R.ours, C_OURS, "1  Our ALT (TR40 alone) vs MPL pbls · open = uncertain",
            "MPL pbls (km)", "our ALT (km)", hollow=R.unc if "unc" in R else None)
    scatter(axes[0, 1], R.mpl, R.guided, C_GUIDED, "2  MPL-guided ALT vs MPL pbls (searched at pbls ± 300 m)",
            "MPL pbls (km)", "MPL-guided ALT (km)")
    scatter(axes[0, 2], R.guided, R.ours, "#4b7f52", "3  Our ALT vs the MPL-guided ALT", "MPL-guided ALT (km)", "our ALT (km)")
    # diurnal medians
    ax = axes[1, 0]
    b = np.arange(0, 25, 2)
    mid = 0.5 * (b[:-1] + b[1:])
    for col, color, ls, label in (("ours", C_OURS, "-", "our ALT (upper top)"), ("lower", C_LOW, "--", "our lower top (two layers)"),
                                  ("guided", C_GUIDED, ":", "MPL-guided ALT"), ("mpl", C_MPL, "-", "MPL pbls")):
        med = [np.nanmedian(D[col][(D.hour >= a) & (D.hour < c)]) / 1000 if ((D.hour >= a) & (D.hour < c)).any() else np.nan
               for a, c in zip(b[:-1], b[1:])]
        ax.plot(mid, med, ls, color=color, lw=1.8, marker="o", ms=3.5, label=label)
    ax.set_xticks(range(0, 25, 3)); ax.set_xlim(0, 24); ax.set_ylim(0, 3)
    ax.set_xlabel("local time (h)"); ax.set_ylabel("height (km AGL)")
    ax.set_title("4  By time of day, Nov 2026 (median per 2 h, all profiles)", loc="left", fontsize=9.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    # radiosonde
    ax = axes[1, 1]
    labels = ["sonde PBL\n(parcel)", "MPL lower\ntop", "MPL upper\ntop", "MPL pbls", "team PBLH\n(temperature)"]
    cols = ["parcel", "mpl_ALT_lower_m", "mpl_ALT_upper_m", "mpl_pbls_m", "mpl_team_pbl_m"]
    colors = [C_SONDE, C_LOW, C_OURS, C_MPL, "#8a5a9e"]
    w = 0.38
    for k, (h, hatch) in enumerate(((7, ""), (19, "//"))):
        g = S[(S.launch_local_h == h) & S.mpl_ALT_upper_m.notna()]
        vals = [np.nanmedian(g[c]) / 1000 for c in cols]
        q1 = [np.nanpercentile(g[c], 25) / 1000 for c in cols]
        q3 = [np.nanpercentile(g[c], 75) / 1000 for c in cols]
        x = np.arange(len(cols)) + (k - 0.5) * w
        ax.bar(x, vals, w * 0.92, color=colors, alpha=0.9 if h == 7 else 0.55, hatch=hatch, edgecolor="white",
               label=f"{h:02d}:00 local (n {len(g)})")
        ax.errorbar(x, vals, yerr=[np.array(vals) - q1, np.array(q3) - vals], fmt="none", ecolor="#3a3a3a", lw=0.8, capsize=2)
    t = S[S.ALT_upper_m.notna()] if "ALT_upper_m" in S else S.iloc[0:0]
    ax.set_xticks(np.arange(len(cols))); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("height (km AGL), median and IQR"); ax.set_ylim(0, 3)
    ax.set_title("5  Against the Chiang Mai radiosonde (48327), Mini-MPL year\n"
                 f"(TR40 overlaps only {len(t)} soundings: too few)", loc="left", fontsize=9.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    # AOD share
    ax = axes[1, 2]
    ax.hist(share * 100, bins=np.arange(0, 105, 5), color=C_OURS, alpha=0.8, edgecolor="white")
    ax.axvline(np.median(share) * 100, color="#0b0b0b", lw=1.2)
    ax.set_xlabel("share of the aerosol extinction (150 m - 5 km) below our ALT (%)")
    ax.set_ylabel("TR40 profiles")
    ax.set_title(f"6  AOD consistency (Fernald, 62 sr; AOD itself has no height)\n"
                 f"median {np.median(share) * 100:.0f} % of the aerosol extinction is below our ALT\n"
                 f"≥ 70 % below it in {np.mean(share >= 0.7) * 100:.0f} % of {share.size} profiles", loc="left", fontsize=9.5)
    fig.suptitle("ALT (aerosol layer top) of the TR40, November 2026: our own, MPL-free ALT against the references",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.01, 0.012,
             "our ALT = ALT_upper_m: steepest fall of the parallel NRB (height-adaptive Haar), highest edge ≥ 70 % of the "
             "strongest, 0.3-4 km, below clouds, SNR ≥ 3, TR40 data only · MPL-guided ALT = ALT_TR40_m, searched at MPL pbls ± 300 m\n"
             "panels 1-3 use profiles with a usable MPL reference (no MPL cloud < 3 km, pbls steady, 0.3-3.7 km) · "
             "radiosonde PBL = parcel method (θv = surface + 0.5 K)", fontsize=8, color="#444444")

    # explanations (Thai) under every panel, with the numbers of this run
    m1, b1, _ = stats(R.ours, R.mpl)
    U = R.unc.to_numpy(bool) if "unc" in R else np.zeros(len(R), bool)
    mg = stats(R.ours[~U], R.mpl[~U])[0]
    mu = stats(R.ours[U], R.mpl[U])[0] if U.any() else np.nan
    m2, _, _ = stats(R.guided, R.mpl)
    m3, _, _ = stats(R.ours, R.guided)
    night = D[D.hour < 8]
    aft = D[(D.hour >= 12) & (D.hour < 18)]
    dn = np.nanmedian(night.ours - night.mpl)
    da = np.nanmedian(aft.ours - aft.mpl)
    g7 = S[(S.launch_local_h == 7) & S.mpl_ALT_upper_m.notna()]
    g19 = S[(S.launch_local_h == 19) & S.mpl_ALT_upper_m.notna()]
    caption(fig, axes[0, 0], [
        "อ่านอย่างไร: 1 จุด = 1 โปรไฟล์ · แกนนอน = pbls ของ MPL · แกนตั้ง = ALT ของเรา",
        "เส้นประ = สองค่าเท่ากัน · ใช้เฉพาะโปรไฟล์ที่ค่า MPL เชื่อถือได้",
        f"ผล: จุดส่วนใหญ่เกาะเส้นประ ต่างกันกลาง ๆ {m1:.0f} m · ALT ของเราต่ำกว่าเล็กน้อย ({b1:+.0f} m)",
        "จุดที่หลุดไกล = สองเครื่องจับคนละชั้น (เช่น วันที่มีละอองสองชั้น)",
        f"จุดโปร่ง = อัลกอริทึมบอกว่า 'ไม่แน่ใจ' (ALT_conf) · ทึบต่าง {mg:.0f} m · โปร่งต่าง {mu:.0f} m"])
    caption(fig, axes[0, 1], [
        "ALT ที่อิง MPL: ค้นหาขอบเฉพาะช่วง pbls ของ MPL ±300 m",
        f"จึงเกาะเส้นประแน่นกว่า (ต่างกลาง ๆ {m2:.0f} m) เพราะถูกบังคับให้อยู่ใกล้ MPL",
        "ไม่ได้แปลว่าแม่นกว่า และใช้เป็นค่าอ้างอิงอิสระไม่ได้ (วนอ้างอิงตัวเอง)",
        "ค่านี้คือ ALT_TR40_m ที่รายงานในไฟล์ ALT"])
    caption(fig, axes[0, 2], [
        f"สองค่าเหมือนกันเกือบทุกโปรไฟล์ (ต่างกลาง ๆ {m3:.0f} m)",
        "แปลว่าไม่ต้องพึ่ง MPL ก็ได้ ALT เท่ากัน",
        "จุดที่ต่างกัน = ตอน pbls ของ MPL กระโดดขึ้นไป 2.5–4 km (มักเป็นกลางคืน)",
        "ค่าที่อิง MPL ตามขึ้นไปด้วย ส่วน ALT ของเราอยู่ที่ยอดชั้นที่ TR40 เห็นจริง"])
    caption(fig, axes[1, 0], [
        "ค่ากลางทุก 2 ชั่วโมงของทั้งเดือน (ทุกโปรไฟล์ ไม่คัด)",
        f"กลางคืน–เช้า (0–8 น.) ALT ของเราต่ำกว่า pbls ของ MPL ราว {abs(dn):.0f} m",
        f"บ่าย (12–18 น.) ใกล้กัน ({da:+.0f} m) · เส้นประน้ำเงิน = ยอดชั้นล่างเมื่อมีสองชั้น",
        "ช่วงเช้า MPL มักรายงานชั้นที่ลอยสูง ส่วน TR40 จับยอดของชั้นหลัก"])
    caption(fig, axes[1, 1], [
        "แท่ง = ค่ากลาง · ขีด = ช่วง 25–75 % · สีส้ม = PBL จากบอลลูนเชียงใหม่ (วิธี parcel ใช้อุณหภูมิ)",
        f"เทียบกับยอดชั้นของ MPL ในเวลาเดียวกัน (เช้า {len(g7)} ครั้ง · เย็น {len(g19)} ครั้ง; TR40 ซ้อนได้น้อยเกินไป)",
        f"ผล: PBL ตามอุณหภูมิตื้นมาก (เช้า {np.nanmedian(g7.parcel):.0f} m · เย็น {np.nanmedian(g19.parcel):.0f} m)"
        " ยอดชั้นของ lidar สูงกว่าราว 1 km",
        "= ยอดชั้นละออง ไม่ใช่ PBL · PBLH ของทีม (ใช้อุณหภูมิ) ตรงกับบอลลูน · ช่วงบ่ายไม่มีบอลลูนวัดอุณหภูมิ"])
    caption(fig, axes[1, 2], [
        "AOD บอกความสูงไม่ได้ จึงตรวจ ALT ตรง ๆ ไม่ได้",
        "ใช้ profile extinction ของ Fernald ดูว่าละอองกี่ % อยู่ใต้ ALT (เส้นดำ = ค่ากลาง)",
        f"ผล: ค่ากลาง {np.median(share) * 100:.0f} % อยู่ใต้ ALT · {np.mean(share >= 0.7) * 100:.0f} % ของโปรไฟล์เกิน 70 %",
        "ส่วนที่เหลือเหนือ ALT = ละอองจางหรือชั้นที่ลอยอยู่",
        "จึงสรุปได้ว่า ALT คือยอดของชั้นละอองหลัก"])
    fig.savefig(out, dpi=130, facecolor="white")


def example(day: str, D: pd.DataFrame, profs, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    z = np.load(L.C / f"{day}.npz")
    r, Y, t = z["r"], z["Y"], pd.to_datetime(z["t"])
    keep = (r >= 150) & (r <= 4000)
    band = (r >= 200) & (r <= 1000)
    ref = np.nanmedian(np.where(Y[band] > 0, Y[band], np.nan), axis=0)
    img = Y[keep] / ref[None, :]                     # each profile scaled by its own 0.2-1 km median
    lo, hi = 0.1, 1.2                                # 1 = the boundary-layer level, fading to white above the layer
    g = D[D.day == day]
    fig, ax = plt.subplots(figsize=(14, 7.4))
    ax.pcolormesh(t, r[keep] / 1000, img, cmap="Greys", vmin=lo, vmax=hi, shading="nearest", rasterized=True)
    ax.set_facecolor("white")
    ax.plot(g.t, g.ours / 1000, "-", color=C_OURS, lw=1.8)
    u = g.unc.to_numpy(bool) if "unc" in g else np.zeros(len(g), bool)
    ax.plot(g.t[~u], g.ours[~u] / 1000, "o", color=C_OURS, ms=4.5, label="our ALT (upper top, TR40 alone) · confident")
    ax.plot(g.t[u], g.ours[u] / 1000, "o", mfc="white", mec=C_OURS, mew=1.1, ms=5, ls="none",
            label="our ALT · uncertain (ALT_conf)")
    ax.plot(g.t, g.lower / 1000, "o--", color=C_OURS, lw=1.2, ms=3, label="our lower top (two layers kept)")
    ax.plot(g.t, g.guided / 1000, "s:", color=C_GUIDED, lw=1.4, ms=3.5, label="MPL-guided ALT (pbls ± 300 m)")
    ax.plot(g.t, g.mpl / 1000, "-", color=C_SONDE, lw=1.4, alpha=0.9, label="MPL pbls")
    ax.set_ylim(0.15, 4)
    ax.set_ylabel("height (km AGL)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_xlabel("local time (UTC+7) · background: TR40 parallel NRB, each profile scaled by its 0.2-1 km median "
                  "(0.1-1.2, dark = more aerosol)")
    ax.set_title(f"How the ALT lines are found · {day}", loc="left", fontsize=12, fontweight="bold")
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0.0, -0.13), ncol=4)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.93, bottom=0.33)
    fig.text(0.06, 0.185, "\n".join([
        "พื้นหลังสีเทา = สัญญาณช่อง parallel ของ TR40 แต่ละโปรไฟล์ปรับสเกลด้วยค่ากลางที่ 0.2–1 km "
        "(เข้ม = ละอองมาก · ขาว = อากาศสะอาด) ขอบบนของส่วนเข้มคือยอดชั้นละออง",
        "เส้นน้ำเงินทึบ = ALT ของเรา (TR40 อย่างเดียว ไม่ใช้ MPL) · จุดทึบ = มั่นใจ · จุดโปร่ง = ไม่แน่ใจ · น้ำเงินประ = ยอดชั้นล่างเมื่อมีสองชั้น · "
        "จุดแดง = ALT ที่ค้นรอบ pbls ของ MPL ±300 m · เส้นส้ม = pbls ของ MPL",
        "วิธีดู: ช่วงที่เส้นส้มกระโดดสูง (เช่น กลางคืน–เช้า) จุดแดงจะตามไปด้วย แต่เส้นน้ำเงินยังอยู่ที่ขอบบนของส่วนเข้ม",
        "ช่วงบ่ายสามเส้นใกล้กัน · จุดที่เส้นน้ำเงินตกลงไปกลางชั้นเข้ม = ALT ไปจับขอบภายในชั้นแทนยอดชั้น (ยังพลาดอยู่บ้าง)"]),
        va="top", ha="left", fontsize=9.6, fontfamily=THAI, color="#222222", linespacing=1.55)
    fig.savefig(out, dpi=130, facecolor="white")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    D, profs = tr40_month()
    S = pd.read_csv(H / "results" / "radiosonde_pbl.csv", parse_dates=["t_local"])
    share = aod_share(D)
    R = D[D.ref]
    for a, b, name in (("ours", "mpl", "our ALT vs MPL"), ("guided", "mpl", "MPL-guided vs MPL"), ("ours", "guided", "ours vs guided")):
        mad, bias, n = stats(R[a], R[b])
        print(f"{name}: median |Δ| {mad:.0f} m, bias {bias:+.0f} m, n {n}")
    if "unc" in R:
        for nm, msk in (("confident", ~R.unc), ("uncertain", R.unc)):
            mad, bias, n = stats(R.ours[msk], R.mpl[msk])
            print(f"our ALT vs MPL where {nm}: median |Δ| {mad:.0f} m, bias {bias:+.0f} m, n {n}")
    print(f"AOD share below our ALT: median {np.median(share) * 100:.0f} %, >= 70 % in {np.mean(share >= 0.7) * 100:.0f} % of {share.size}")
    overview(D, S, share, H / "results" / "alt_compare_overview.png")
    for day in ("2026-11-20", "2026-11-24"):
        example(day, D, profs, H / "results" / f"alt_compare_example_{day}.png")
    print("figures in", H / "results")


if __name__ == "__main__":
    main()
