"""Before / after the 0.2 nm filter (2026-12-01 18:30 local): the numbers and figures for the team summary.

Before = November 2026 (+ 1 Dec block 1), after = 1 Dec block 2 (18:59-23:29) + 2 Dec (00:05-14:00).
Reads the Auto run outputs (read-only) and the bench results of filter_background.py / filter_check.py:
  SNR reach   per profile, the first 150-m block above 0.5 km whose median SNR (NRB SNR_co / SNR_cross) falls
              below 3, searched to 15 km (16-24 + 30 Nov and the December days, to keep the read short)
  C           depol molecular calibration per file (NRB QC_calibration), all November days
  Fernald     profiles kept (Fernald_status) and AOD median (Fernald_AOD), all November days
  ALT vs MPL  our ALT_upper_m against the MPL pbls (bench rules: no MPL cloud < 3 km, pbls 300-3700 m, spread
              <= 500 m), all November days, from the bench cache (build_cache.py)
  typing      class shares at 0.5-2.5 km by night (NRB Aerosol_class) and the TR40 vs Mini-MPL agreement on
              aerosol bins (particle_type_gui.compare_stats, the number on the daily compare picture)
Writes results/filter_summary.json, results/filter_summary_c_step.png, results/filter_summary_snr.png.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

H = Path(__file__).parent
REPO = H.parents[1]
sys.path.insert(0, str(H))
sys.path.insert(0, str(REPO))
from filter_check import day_books, FILTER_AT, ROOT  # noqa: E402

C = H / "cache"
SNR_DAYS = [f"2026-11-{d:02d}" for d in (16, 17, 18, 19, 20, 21, 22, 23, 24, 30)] + ["2026-12-01", "2026-12-02"]
ALL_DAYS = sorted({p.name for m in ("November-2026", "December-2026") for p in (ROOT / m).iterdir()
                   if p.is_dir() and p.name[:4] == "2026"})
MAXROW_15KM = 4002


def period(t: pd.Timestamp) -> str:
    h = t.hour + t.minute / 60
    return "day" if 9 <= h < 16 else ("night" if (h >= 20 or h < 5) else "twilight")


def wide(wb, sheet, maxrow):
    rows = wb[sheet].iter_rows(max_row=maxrow, values_only=True)
    hdr = next(rows)
    d = np.array([[np.nan if v is None else v for v in r] for r in rows], dtype=float)
    return d[:, 0], [pd.Timestamp(h) for h in hdr[1:]], d[:, 1:]


def reach(r, snr):
    edges = np.arange(500, 15001, 150)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (r >= a) & (r < b)
        if m.sum() and not np.nanmedian(snr[m]) >= 3:
            return float(a)
    return 15000.0


def snr_part():
    rows, prof = [], []
    for day in SNR_DAYS:
        for f in day_books(day, "NRB"):
            wb = openpyxl.load_workbook(f, read_only=True, data_only=True)
            r, t, Sco = wide(wb, "SNR_co", MAXROW_15KM)
            _, t2, Scr = wide(wb, "SNR_cross", MAXROW_15KM)
            wb.close()
            for j, tt in enumerate(t):
                rows.append(dict(t=tt, after=tt >= FILTER_AT, period=period(tt),
                                 reach_co=reach(r, Sco[:, j]), reach_cross=reach(r, Scr[:, j])))
                prof.append((tt, r, Sco[:, j], Scr[:, j]))
            print("snr", f.name, flush=True)
    return pd.DataFrame(rows), prof


def c_part():
    rows = []
    for day in ALL_DAYS:
        for f in day_books(day, "NRB"):
            q = pd.read_excel(f, sheet_name="QC_calibration")
            q["t"] = pd.to_datetime(q["time"])
            rows.append(q[["t", "C", "C_used", "cal_status", "cal_ratio", "bg_par_mhz"]])
    Q = pd.concat(rows, ignore_index=True)
    Q["after"] = Q.t >= FILTER_AT
    Q["period"] = Q.t.map(period)
    return Q


def fernald_part():
    rows = []
    for day in ALL_DAYS:
        for f in day_books(day, "Fernald"):
            st = pd.read_excel(f, sheet_name="Fernald_status")
            a = pd.read_excel(f, sheet_name="Fernald_AOD")
            aod = {pd.Timestamp(c): pd.to_numeric(a[c].iloc[0], errors="coerce") for c in a.columns[4:]}
            for _, s in st.iterrows():
                t = pd.Timestamp(s.Time)
                rows.append(dict(t=t, status=s.status, aod=aod.get(t, np.nan)))
    F = pd.DataFrame(rows)
    F["after"] = F.t >= FILTER_AT
    F["period"] = F.t.map(period)
    return F


def alt_part():
    rows = []
    for day in ALL_DAYS:
        fa, fm = C / f"{day}_alt.csv", C / f"{day}_mpl.csv"
        if not fa.exists():
            continue
        a = pd.read_csv(fa, parse_dates=["Time"])
        m = pd.read_csv(fm, parse_dates=["Time"]) if fm.exists() else pd.DataFrame(columns=["Time"])
        for _, x in a.iterrows():
            w = m[(m.Time >= x.Time - pd.Timedelta("10min")) & (m.Time <= x.Time + pd.Timedelta("5min"))]
            pb = pd.to_numeric(w.get("PBL from MPL (m)", pd.Series(dtype=float)), errors="coerce")
            cb = pd.to_numeric(w.get("Cloud1 base (m)", pd.Series(dtype=float)), errors="coerce")
            mpl = float(pb.median()) if pb.notna().any() else np.nan
            spread = float(pb.max() - pb.min()) if pb.notna().sum() > 1 else np.nan
            ref = np.isfinite(mpl) and not (cb < 3000).any() and 300 <= mpl <= 3700 and not (np.isfinite(spread) and spread > 500)
            rows.append(dict(t=x.Time, upper=x.get("ALT_upper_m"), conf=x.get("ALT_conf", ""), mpl=mpl, ref=bool(ref)))
    A = pd.DataFrame(rows)
    A["after"] = A.t >= FILTER_AT
    A["period"] = A.t.map(period)
    return A


def typing_part():
    import particle_type_gui as P
    shares, agree = [], []
    names = {0: "clean", 1: "dense", 2: "light", 3: "mixed", 4: "dust", 5: "cloud", 6: "none"}
    for day in SNR_DAYS:
        mpl = sorted((ROOT / f"{pd.Timestamp(day):%B-%Y}" / day / "mpl").glob("*.nc"))
        for f in day_books(day, "NRB"):
            wb = openpyxl.load_workbook(f, read_only=True, data_only=True)
            if "Aerosol_class" not in wb.sheetnames:
                wb.close(); continue
            r, t, K = wide(wb, "Aerosol_class", 700)
            wb.close()
            band = (r >= 500) & (r <= 2500)
            for j, tt in enumerate(t):
                if period(tt) == "night":
                    c = K[band, j]
                    shares.append(dict(t=tt, after=tt >= FILTER_AT, **{v: float(np.mean(c == k)) for k, v in names.items()}))
            if mpl:
                d = P.compare_data(f, mpl)
                s = P.compare_stats(d, 6.0)
                after = pd.DatetimeIndex(d["t_end"]).min() >= FILTER_AT
                agree.append(dict(book=f.name, after=bool(after), agree=s["all"], n=s["n"]))
                print("typing", f.name, round(s["all"]), flush=True)
    return pd.DataFrame(shares), pd.DataFrame(agree)


def med(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    return float(s.median()) if len(s) else None


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    S, prof = snr_part()
    Q = c_part()
    F = fernald_part()
    A = alt_part()
    T, G = typing_part()
    B = pd.read_csv(H / "results" / "filter_background.csv", parse_dates=["t"])
    P = pd.read_csv(H / "results" / "filter_check_K_pairs.csv", parse_dates=["t"])
    X = pd.read_csv(H / "results" / "filter_check.csv", parse_dates=["t"])
    out = {}
    for after in (False, True):
        k = "after" if after else "before"
        o = out[k] = {}
        b = B[B.after == after]
        for per in ("day", "night"):
            bp = b[b.period.str.startswith(per)]
            o[f"bg_par_{per}_med"], o[f"bg_perp_{per}_med"] = med(bp.bg_ph_par), med(bp.bg_ph_perp)
            o[f"bg_par_{per}_max"], o[f"bg_perp_{per}_max"] = float(bp.bg_ph_par.max()), float(bp.bg_ph_perp.max())
            s = S[(S.after == after) & (S.period == per)]
            o[f"reach_co_{per}"], o[f"reach_cross_{per}"], o[f"n_snr_{per}"] = med(s.reach_co), med(s.reach_cross), len(s)
            q = Q[(Q.after == after) & (Q.period == per)]
            o[f"C_{per}"] = med(q.C[q.cal_status == "ok"])
            f = F[(F.after == after) & (F.period == per)]
            o[f"fernald_n_{per}"], o[f"fernald_kept_{per}"] = len(f), int((f.status == "ok").sum())
            o[f"aod_{per}"] = med(f.aod[f.status == "ok"])
            a = A[(A.after == after) & (A.period == per)]
            o[f"alt_good_{per}"] = float((a.conf == "good").mean()) if len(a) else None
            ar = a[a.ref & a.upper.notna()]
            o[f"alt_vs_mpl_{per}"], o[f"alt_n_ref_{per}"] = med((ar.upper - ar.mpl).abs()), len(ar)
        mid = b[b.hour.between(11, 14)]
        o["ntau_bg_par_midday"] = float(mid.bg_ph_par.max() * 4.8e-3) if len(mid) else None
        o["glue_par"], o["glue_perp"] = med(X.glue_par[X.after == after]), med(X.glue_perp[X.after == after])
        hi = P[(P.after == after) & (P.z_m >= 900)]
        o["K"], o["K_profiles"] = med(hi.K), int(hi.t.nunique())
        o["K_by_night"] = {str(d): round(float(v), 2) for d, v in hi.groupby("day").K.median().items()} if after else None
        t = T[T.after == after]
        o["night_class_share"] = {c: round(float(t[c].mean()) * 100, 1) for c in ("clean", "light", "mixed", "dust", "dense")}
        g = G[G.after == after]
        o["agree_mpl"] = float(np.average(g.agree, weights=g.n)) if len(g) and g.n.sum() else None
        o["n_files_raw"] = int(len(b))
        o["n_profiles_alt"] = int(len(A[A.after == after]))
    out["signal_1dec"] = {
        "analog_par_0.5-1km_before_mV": [round(x, 1) for x in B[(B.day == "2026-12-01") & (B.hour >= 17) & ~B.after].sig_an_par],
        "analog_par_0.5-1km_after_mV": [round(x, 1) for x in B[(B.day == "2026-12-01") & B.after].sig_an_par]}
    (H / "results" / "filter_summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))
    figures(B, Q, prof)


def figures(B, Q, prof):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    GREY, BLUE, INK = "#8f8f8f", "#1f4e9c", "#222222"
    # 1) 1 Dec: background and C across the filter change
    b = B[B.day == "2026-12-01"]
    q = Q[(Q.t >= "2026-12-01") & (Q.t < "2026-12-02") & (Q.cal_status == "ok")]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True)
    for ax in (a1, a2):
        ax.axvline(FILTER_AT, color="#d1495b", lw=1.2, ls="--")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    a1.semilogy(b.t, b.bg_ph_par.clip(lower=1e-4), "o-", color=BLUE, ms=3.5, lw=1, label="parallel")
    a1.semilogy(b.t, b.bg_ph_perp.clip(lower=1e-4), "s-", color=GREY, ms=3, lw=1, label="perpendicular")
    a1.set_ylabel("photon background (MHz)")
    a1.legend(frameon=False, fontsize=9, loc="upper left")
    a1.text(FILTER_AT, a1.get_ylim()[1], "  0.2 nm filter in (18:30)", color="#d1495b", va="top", fontsize=9)
    a2.plot(q.t, q.C, "o", color=BLUE, ms=4)
    a2.set_ylabel("depol calibration C")
    a2.set_ylim(1.2, 3.2)
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    a2.set_xlabel("1 Dec 2026, local time (night files with a usable molecular calibration)")
    fig.suptitle("1 Dec 2026: the background and the depolarization calibration step at the filter change",
                 x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(H / "results" / "filter_summary_c_step.png", dpi=125, facecolor="white")
    # 2) SNR profiles at matched hours, before vs after
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
    for ax, (name, sel) in zip(axes, (("midday 13:00-14:30", lambda t: 13 <= t.hour + t.minute / 60 <= 14.5),
                                       ("night 00:00-05:00", lambda t: t.hour < 5))):
        for after, color in ((False, GREY), (True, BLUE)):
            ps = [p for p in prof if (p[0] >= FILTER_AT) == after and sel(p[0])]
            if not ps:
                continue
            r = ps[0][1]
            for k, ls, lab in ((2, "-", "parallel"), (3, "--", "perpendicular")):
                M = np.vstack([p[k] for p in ps])
                ax.plot(np.nanmedian(M, axis=0), r / 1000, ls, color=color, lw=1.6,
                        label=f"{'after' if after else 'before'}, {lab} (n {len(ps)})")
        ax.axvline(3, color="#d1495b", lw=0.9, ls=":")
        ax.set_xscale("log"); ax.set_xlim(0.3, 3e3); ax.set_ylim(0, 15)
        ax.set_xlabel("SNR (median profile)"); ax.set_title(name, loc="left", fontsize=10.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc="upper right")
    axes[0].set_ylabel("height (km)")
    fig.suptitle("Signal-to-noise by height, before vs after the filter (dotted: SNR 3)", x=0.01, ha="left",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(H / "results" / "filter_summary_snr.png", dpi=125, facecolor="white")
    print("figures written")


if __name__ == "__main__":
    main()
