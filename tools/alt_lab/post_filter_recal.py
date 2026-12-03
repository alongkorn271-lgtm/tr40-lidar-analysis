"""After the 532 nm 0.2 nm filter (2026-12-01 18:30 local): re-measure every receiver constant in one go.

Run it once about 7 clear post-filter nights exist. It changes no code: it writes results/recal_post_filter/
(summary.md, proposed.json, the CSVs, a proposed perpendicular tail A(R)) with the current and the proposed
value of each constant and the file that holds it. Apply them after reading the summary.

  python tools/alt_lab/post_filter_recal.py              rebuild the caches for the period, then all TR40 constants
  python tools/alt_lab/post_filter_recal.py --sa         + the Mini-MPL lidar ratio S_a of the period's months:
                                                         downloads AERONET L1.5 (user OK, 2026-12-01), Mini-MPL
                                                         cache, mpl_lidar_ratio.py, sa_well_mixed.py
  --since 2026-12-01T18:30 (default: the filter change) · --until <time> · --no-cache (reuse the caches)
  --min-nights 7 (warn below)

TR40 profiles: Auto run NRB workbooks via cache_pol/ (build_cache.py + build_pol_cache.py). Mini-MPL: the day
folders' .nc (read-only), nights 20:00-04:59, files within +/-15 min, no MPL cloud below 4 km.
  K           delta_MPL / delta_TR40 in 100-m layers (delta_cal.py rules); far field = 1.0-1.5 km (K_DEFAULT)
  K(z)        per 60-m layer 180-900 m on the delta with the new perpendicular tail removed, scaled to 900 m = K
              (aerosol_typing.K_NEAR_TABLE_TAILFREE)
  par shape   TR40 / MPL parallel per 60-m layer, 1 = the 600-1200 m ratio (aerosol_typing.PAR_NEAR_TABLE)
  perp tail   the workbooks already carry the config's perpendicular A(R); the residual excess against the MPL
              shape (perp_tail_AR.py method) is added to it, smoothed the same way, leave-one-night-out checked
  R scale     median (R_MPL - 1) / (R_TR40 - 1), 100-m layers 0.5-2.5 km, both R - 1 > 0.05; R_TR40 = R_att with
              the new parallel shape removed (aerosol_typing.R_SCALE_TR40)
  glue gain   night robust fits (r2 >= 0.95), median of the night medians (raw_quality_check.REF_GAIN, 3.75 m)
  dead time   1/N = 1/(G A) + tau on the raw night rates, fits with r2 >= 0.999 (nrb_engine.DEAD_TIME_NS_*)
  C           the depol molecular calibration of each night (own window only): level and night-to-night CV
  background  daytime pre-trigger photon background (09-16 h)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).parent
REPO = H.parents[1]
sys.path.insert(0, str(H))
sys.path.insert(0, str(REPO))
import aerosol_typing as at  # noqa: E402
import deadtime_check as dtc  # noqa: E402
import delta_cal as dc  # noqa: E402
import filter_background as fb  # noqa: E402
import nearfield_check as nc  # noqa: E402
import nrb_engine as ne  # noqa: E402
import perp_tail_AR as pta  # noqa: E402
from filter_check import day_books  # noqa: E402

CFG = json.load(open(REPO / "auto_config.local.json", encoding="utf-8"))
ROOT = Path(CFG["root"])
OUT = H / "results" / "recal_post_filter"
FILTER_AT = pd.Timestamp("2026-12-01 18:30")
AERONET_SITE = "Chiang_Mai_Met_Sta"
ZC60 = 0.5 * (nc.EDGES[:-1] + nc.EDGES[1:])            # 180, 240, ... 1500 m
LAYERS100 = np.arange(500, 2501, 100)


def log(*a):
    print(*a, flush=True)


def is_night(t: pd.Timestamp) -> bool:
    return t.hour >= 20 or t.hour < 5


def days_in(since: pd.Timestamp, until: pd.Timestamp):
    d0 = (since - pd.Timedelta("5h")).normalize()
    return [d.strftime("%Y-%m-%d") for d in pd.date_range(d0, until.normalize(), freq="D")]


def months_in(days):
    return sorted({pd.Timestamp(d).strftime("%B-%Y") for d in days})


# ---- 1. caches --------------------------------------------------------------------------------------------
def build_caches(days):
    mon = [f"--month={m}" for m in months_in(days)]
    for script, extra in (("build_cache.py", days), ("build_pol_cache.py", [])):
        log(f"cache: {script} {' '.join(mon)}")
        subprocess.run([sys.executable, str(H / script), *mon, "--force", *extra], check=False,
                       env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})


# ---- 2. matched night profiles ------------------------------------------------------------------------------
def matched_profiles(days, since, until):
    """Yields one dict per post-filter night profile with a cloud-free Mini-MPL match."""
    for day in days:
        f = H / "cache_pol" / f"{day}_pol.npz"
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=True)
        tt, rt = pd.to_datetime(z["t"]), z["r"].astype(float)
        M = nc.mpl_day_full(ROOT, day)
        S = dc.mpl_day(ROOT, day)
        if M is None:
            continue
        tm, rm, com, dvm, basem = M
        for j, t0 in enumerate(tt):
            if not (since <= t0 <= until and is_night(t0)):
                continue
            sel = np.abs((tm - t0).total_seconds()) <= nc.MATCH_MIN * 60
            if sel.sum() < 2 or np.any(basem[sel] < 4.0):
                continue
            with np.errstate(invalid="ignore"):
                prof = dict(day=day, t=t0, night=(t0 - pd.Timedelta("12h")).date(), rt=rt, rm=rm,
                            nco=z["NRB_co"][:, j].astype(float), ncr=z["NRB_cross"][:, j].astype(float),
                            dv=z["Depol_delta_v"][:, j].astype(float), sxt=z["SNR_cross"][:, j].astype(float),
                            mco=np.nanmean(com[sel], axis=0), mdv=np.nanmean(dvm[sel], axis=0))
            if S is not None:                                   # delta_cal's MPL delta (cross SNR >= 3)
                tm2, rm2, dvm2, sxm2, _ = S
                s2 = np.abs((tm2 - t0).total_seconds()) <= dc.MATCH_MIN * 60
                if s2.sum() >= 2:
                    with np.errstate(invalid="ignore"):
                        prof["dc_m"] = (rm2, np.nanmean(np.where(sxm2[s2] >= 3, dvm2[s2], np.nan), axis=0))
            yield prof


# ---- 3. constants ------------------------------------------------------------------------------------------
def k_pairs(P):
    rows = []
    for p in P:
        if "dc_m" not in p:
            continue
        rm2, mm = p["dc_m"]
        lm = dc.layer_means(rm2, mm, np.isfinite(mm))
        lt = dc.layer_means(p["rt"], p["dv"], p["sxt"] >= 3)
        for k in range(len(lm)):
            if np.isfinite(lm[k]) and np.isfinite(lt[k]) and lt[k] > 0:
                rows.append(dict(night=p["night"], t=p["t"], z_m=dc.LAYERS[k] + 50, d_mpl=lm[k], d_tr40=lt[k], K=lm[k] / lt[k]))
    return pd.DataFrame(rows)


def old_perp_ar():
    f = (CFG.get("afterpulse") or {}).get("perp") or ""
    f = Path(f) if Path(f).is_absolute() else REPO / f
    if not f.is_file():
        return f, (lambda x: np.zeros_like(np.asarray(x, float)))
    d = pd.read_csv(f)
    r, a = d.iloc[:, 0].to_numpy(float), d.iloc[:, 1].to_numpy(float)
    return f, (lambda x: np.interp(np.asarray(x, float), r, a, left=a[0], right=0.0))


def profile_factors(day):
    """f = NRB_cross / ((Glued_perp - bg) R^2) per profile time (= 1 / (O E)), from the day's workbook(s)."""
    out = {}
    for book in day_books(day, "NRB"):
        xl = pd.ExcelFile(book)
        ncr, gp, qc = pd.read_excel(xl, "NRB_cross"), pd.read_excel(xl, "Glued_perp"), pd.read_excel(xl, "QC_calibration")
        qt = pd.to_datetime(qc["time"], errors="coerce")
        r = ncr.iloc[:, 0].to_numpy(float)
        m = (r >= 300) & (r <= 3000)
        for col in ncr.columns[1:]:
            if col not in gp:
                continue
            t = pd.Timestamp(col)
            k = (qt - t).abs().idxmin()
            if abs(qt[k] - t) > pd.Timedelta("2min"):
                continue
            bg = float(qc["bg_perp_mhz"][k])
            with np.errstate(invalid="ignore", divide="ignore"):
                f = ncr[col].to_numpy(float)[m] / ((gp[col].to_numpy(float)[m] - bg) * r[m] ** 2)
            if np.isfinite(f).any():
                out[t] = float(np.nanmedian(f))
    return out


def near_rows(P, A_old):
    """Per profile and MPL bin (150-1500 m): perpendicular excess as A(R) (MHz), parallel shape, deltas."""
    rows, fac = [], {}
    for p in P:
        if p["day"] not in fac:
            fac[p["day"]] = profile_factors(p["day"])
        ft = fac[p["day"]]
        k = min(ft, key=lambda x: abs(x - p["t"])) if ft else None
        if k is None or abs(k - p["t"]) > pd.Timedelta("2min"):
            continue
        f = ft[k]
        rt, rm = p["rt"], p["rm"]
        bins = rm[(rm >= 150) & (rm <= 1500)]
        nrm = (bins >= pta.NORM[0]) & (bins <= pta.NORM[1])
        Mp = np.interp(bins, rm, p["mco"] * p["mdv"])
        Mc = np.interp(bins, rm, p["mco"])
        Md = np.interp(bins, rm, p["mdv"])
        tdv = np.where(p["sxt"] >= 3, p["dv"], np.nan)
        win = lambda x: np.array([np.nanmean(x[(rt >= b - 15) & (rt < b + 15)]) for b in bins])  # noqa: E731
        with np.errstate(invalid="ignore"):
            T, Tco, Tdv = win(p["ncr"]), win(p["nco"]), win(tdv)
            a = np.nanmedian((T / Mp)[nrm])
            a_co = np.nanmedian((Tco / Mc)[nrm])
        if not (np.isfinite(a) and a > 0 and np.isfinite(a_co) and a_co > 0):
            continue
        e = T - a * Mp
        for i, b in enumerate(bins):
            rows.append(dict(night=p["night"], t=p["t"], z_m=b, T=T[i], M=Mp[i], a=a, f=f, A_res=e[i] / (f * b ** 2),
                             A_old=float(A_old(b)), r_par=Tco[i] / Mc[i] / a_co, dv_tr40=Tdv[i], dv_mpl=Md[i]))
    return pd.DataFrame(rows)


def perp_tail(L: pd.DataFrame):
    med = L.groupby("z_m").A_res.median()
    z = med.index.to_numpy()
    A_new = L.groupby("z_m").A_old.first().reindex(z).to_numpy() + med.to_numpy()
    A_fun, desc = pta.fit_decay(z, A_new)
    parts = []
    for d in sorted(L.night.unique()):                         # leave-one-night-out
        tr, te = L[L.night != d], L[L.night == d].copy()
        m2 = tr.groupby("z_m").A_res.median()
        te["A_res_other"] = te.z_m.map(m2)
        te["T_corr"] = te["T"] - te["f"] * te.A_res_other * te.z_m ** 2
        parts.append(te)
    X = pd.concat(parts)
    X["r_before"] = X["T"] / (X["a"] * X["M"])
    X["r_after"] = X["T_corr"] / (X["a"] * X["M"])
    # K(z) table: leave-one-night-out when there are >= 3 nights, else the all-night residual (in-sample)
    lono = X.night.nunique() >= 3
    T_tab = X.T_corr if lono else X["T"] - X["f"] * X.z_m.map(med) * X.z_m ** 2
    X["K_after"] = X.dv_mpl / (X.dv_tr40 * T_tab / X["T"])
    X.attrs["k_table"] = "leave-one-night-out" if lono else "all nights, in-sample (fewer than 3 nights)"
    return A_fun, desc, med, X


def r_scale(P, par_tab):
    zt = np.array([z for z, _ in par_tab]); vt = np.array([v for _, v in par_tab])
    shape = lambda r: np.where(r >= zt[-1], 1.0, np.interp(r, zt, vt))  # noqa: E731
    rows = []
    for p in P:
        with np.errstate(invalid="ignore", divide="ignore"):
            Rt = at.r_att(p["rt"], p["nco"]) / shape(p["rt"])
            Rm = at.r_att(p["rm"], p["mco"])
        for a, b in zip(LAYERS100[:-1], LAYERS100[1:]):
            mt, mm = (p["rt"] >= a) & (p["rt"] < b), (p["rm"] >= a) & (p["rm"] < b)
            t_, m_ = np.nanmean(Rt[mt]), np.nanmean(Rm[mm])
            if t_ - 1 > 0.05 and m_ - 1 > 0.05:
                rows.append(dict(night=p["night"], z_m=a + 50, R_tr40=t_, R_mpl=m_, ratio=(m_ - 1) / (t_ - 1)))
    return pd.DataFrame(rows)


def qc_rows(days, since, until):
    rows = []
    for day in days:
        for book in day_books(day, "NRB"):
            q = pd.read_excel(book, sheet_name="QC_calibration")
            q["t"] = pd.to_datetime(q["time"], errors="coerce")
            rows.append(q[(q.t >= since) & (q.t <= until)])
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def deadtime_and_bg(days, since, until):
    rows = []
    for day in days:
        raw = fb.month_folder(day)
        files = sorted(p for p in raw.glob("a*") if p.is_file()) if raw.exists() else []
        for p in files:
            try:
                x = dtc.fit_file(p)
            except Exception:
                continue
            t = x["t"]
            if pd.isna(t) or not (since <= t <= until):
                continue
            row = dict(t=t, night=is_night(t), day_09_16=9 <= t.hour < 16)
            for ch in ("par", "perp"):
                an, ph, rng = x[f"_an_{ch}"], x[f"_ph_{ch}"], x["_rng"]
                row[f"bg_{ch}"] = x[f"ptg_ph_{ch}"]
                if row["night"]:
                    dtc.tau_fit.r2 = np.nan
                    N, A = ph - x[f"ptg_ph_{ch}"], an - x[f"ptg_an_{ch}"]
                    tau, _, _ = dtc.tau_fit(np.where(rng, N, np.nan), np.where(rng, A, np.nan))
                    row[f"tau_{ch}"], row[f"r2_{ch}"] = tau, dtc.tau_fit.r2
            rows.append(row)
    return pd.DataFrame(rows)


# ---- 4. S_a (optional) --------------------------------------------------------------------------------------
def fetch_aeronet(month: pd.Timestamp) -> Path:
    end = (month + pd.offsets.MonthEnd(0))
    d = REPO / "MPL data" / f"aeronet_download_{month:%Y-%m}"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"AERONET_{AERONET_SITE}_{month:%Y-%b}_L1.5.lev15"
    url = (f"https://aeronet.gsfc.nasa.gov/cgi-bin/print_web_data_v3?site={AERONET_SITE}&year={month.year}"
           f"&month={month.month}&day=1&year2={end.year}&month2={end.month}&day2={end.day}&AOD15=1&AVG=10&if_no_html=1")
    req = urllib.request.Request(url, headers={"User-Agent": "lidar-analysis-script"})
    with urllib.request.urlopen(req, timeout=120) as r:
        text = r.read().decode("utf-8", "replace")
    if "AOD_532nm" not in text and "AOD_500nm" not in text:
        raise RuntimeError(f"AERONET returned no AOD table for {month:%Y-%m}")
    f.write_text(text, encoding="utf-8")
    log(f"AERONET {month:%Y-%m}: {f.relative_to(REPO)} ({text.count(chr(10))} lines)")
    return f


def lidar_ratio(months):
    env = {**__import__("os").environ, "PYTHONIOENCODING": "utf-8"}
    out = {}
    for mo in months:
        m = pd.Timestamp(mo)
        tag = f"{m:%Y%m}"
        try:
            af = fetch_aeronet(m)
        except Exception as e:
            log(f"[WARN] AERONET {tag}: {e}")
            continue
        subprocess.run([sys.executable, str(H / "build_mpl_cache.py"), tag, "--src", str(ROOT / f"{m:%B-%Y}")], env=env, check=False)
        subprocess.run([sys.executable, str(H / "mpl_lidar_ratio.py"), "--aeronet", str(af), "--months", tag, "--tag", tag],
                       env=env, check=False)
        f = H / "results" / f"mpl_lidar_ratio_{tag}.csv"
        if f.exists():
            D = pd.read_csv(f, parse_dates=["t_lt"])
            D = D[D.S_a.notna()]
            aft = D[(D.t_lt.dt.hour >= 13) & (D.t_lt.dt.hour < 17)]
            out[tag] = dict(n_all=len(D), S_a_all=round(float(D.S_a.median()), 1) if len(D) else None,
                            n_13_17=len(aft), S_a_13_17=round(float(aft.S_a.median()), 1) if len(aft) else None)
    subprocess.run([sys.executable, str(H / "sa_well_mixed.py")], env=env, check=False)
    return out


# ---- main --------------------------------------------------------------------------------------------------
def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--since", default=str(FILTER_AT))
    ap.add_argument("--until", default=None)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--sa", action="store_true")
    ap.add_argument("--min-nights", type=int, default=7)
    a = ap.parse_args()
    since = pd.Timestamp(a.since)
    until = pd.Timestamp(a.until) if a.until else pd.Timestamp.now().floor("min")
    days = days_in(since, until)
    OUT.mkdir(parents=True, exist_ok=True)
    log(f"period {since:%Y-%m-%d %H:%M} .. {until:%Y-%m-%d %H:%M} · days {days[0]} .. {days[-1]}")
    if not a.no_cache:
        build_caches(days)

    P = list(matched_profiles(days, since, until))
    nights = sorted({p["night"] for p in P})
    per_night = pd.Series([p["night"] for p in P]).value_counts().sort_index()
    log(f"matched cloud-free night profiles: {len(P)} on {len(nights)} nights")
    warn = []
    if len(nights) < a.min_nights:
        warn.append(f"only {len(nights)} clear nights (wanted {a.min_nights}): treat the values as provisional")

    prop, rows = {}, []

    def add(name, where, current, new, n, spread=""):
        prop[name] = new
        rows.append((name, where, current, new, n, spread))

    # K
    Kp = k_pairs(P)
    Kp.to_csv(OUT / "K_pairs.csv", index=False, encoding="utf-8-sig")
    if len(Kp):
        far = Kp[(Kp.z_m >= 1000) & (Kp.z_m <= 1500)]
        kn = far.groupby("night").K.median()
        k_new = round(float(far.K.median()), 2)
        add("K_DEFAULT", "aerosol_typing.K_DEFAULT", at.K_DEFAULT, k_new, f"{len(far)} pairs, {kn.size} nights",
            f"night medians {kn.min():.2f}-{kn.max():.2f}, CV {kn.std() / kn.mean() * 100:.0f} %")
    else:
        k_new = at.K_DEFAULT
        warn.append("no K pairs (no matched night with perpendicular SNR)")

    # near range: perpendicular tail, K(z), parallel shape
    f_old, A_old = old_perp_ar()
    L = near_rows(P, A_old)
    L.to_csv(OUT / "near_range_rows.csv", index=False, encoding="utf-8-sig")
    if len(L):
        A_fun, desc, med_res, X = perp_tail(L)
        r = np.arange(1, 8001) * 3.75
        A = np.where(r >= 150, A_fun(r), float(A_fun(150.0)[0]))
        A[A < 0.005 * float(A_fun(200.0)[0])] = 0.0
        tag = f"{since:%Y-%m}"
        csv = OUT / f"AfterpulseA_R-perp-nearfieldtail-{tag}.csv"
        pd.DataFrame({"range_m": r, "afterpulse_MHz": A}).to_csv(csv, index=False)
        a_old = [float(A_old(z)) for z in (150, 200, 300, 500)]
        a_new = [float(np.interp(z, r, A)) for z in (150, 200, 300, 500)]
        g = X.groupby(pd.cut(X.z_m, [150, 210, 270, 330, 390, 450, 540, 660, 780, 900, 1200]), observed=True)
        lono = pd.DataFrame({"perp shape before": g.r_before.median(), "after (LONO)": g.r_after.median()}).round(2)
        lono.to_csv(OUT / "perp_tail_lono.csv", encoding="utf-8-sig")
        add("perp tail A(R)", f"config afterpulse.perp ({f_old.name})", "MHz at 150/200/300/500 m: " + "/".join(f"{v:.0f}" for v in a_old),
            "MHz at 150/200/300/500 m: " + "/".join(f"{v:.0f}" for v in a_new) + f" -> {csv.relative_to(REPO)}",
            f"{L.t.nunique()} profiles", "LONO shape after: " + " ".join(f"{v:.2f}" for v in lono['after (LONO)']))
        zt = np.arange(180, 901, 60)
        Kz = np.array([np.nanmedian(X.K_after[(X.z_m >= z - 30) & (X.z_m < z + 30)]) for z in zt])
        Kz_s = Kz * k_new / Kz[-1] if np.isfinite(Kz[-1]) and Kz[-1] > 0 else Kz
        add("K(z) tail-free", "aerosol_typing.K_NEAR_TABLE_TAILFREE",
            " ".join(f"{z:.0f}:{v:.2f}" for z, v in at.K_NEAR_TABLE_TAILFREE),
            " ".join(f"{z}:{v:.2f}" for z, v in zip(zt, Kz_s)), f"{X.t.nunique()} profiles", f"scaled so 900 m = new K; {X.attrs.get('k_table', '')}")
        zp = np.arange(180, 841, 60)
        rp = [round(float(np.nanmedian(L.r_par[(L.z_m >= z - 30) & (L.z_m < z + 30)])), 2) for z in zp]
        par_tab = tuple(zip(zp.astype(float), rp))
        add("parallel near shape", "aerosol_typing.PAR_NEAR_TABLE", " ".join(f"{z:.0f}:{v:.2f}" for z, v in at.PAR_NEAR_TABLE),
            " ".join(f"{z:.0f}:{v:.2f}" for z, v in par_tab), f"{L.t.nunique()} profiles", "1 = the 600-1200 m ratio")
    else:
        par_tab = at.PAR_NEAR_TABLE
        warn.append("no near-range rows (no workbook factor or MPL match)")

    # R scale
    Rs = r_scale(P, par_tab)
    Rs.to_csv(OUT / "R_scale_pairs.csv", index=False, encoding="utf-8-sig")
    if len(Rs):
        rn = Rs.groupby("night").ratio.median()
        add("R_SCALE_TR40", "aerosol_typing.R_SCALE_TR40", at.R_SCALE_TR40, round(float(Rs.ratio.median()), 2),
            f"{len(Rs)} layer pairs, {rn.size} nights", f"night medians {rn.min():.2f}-{rn.max():.2f}")

    # glue gain, C (QC sheets)
    Q = qc_rows(days, since, until)
    if len(Q):
        Q["is_night"] = Q.t.apply(is_night)
        Q["night"] = (Q.t - pd.Timedelta("12h")).dt.date
        Q.to_csv(OUT / "qc_rows.csv", index=False, encoding="utf-8-sig")
        for ch in ("par", "perp"):
            g = Q[Q.is_night & (Q[f"{ch}_glue_fit_mode"] == "robust_median_gain") & (Q[f"{ch}_fit_quality_r2"] >= 0.95)]
            gn = g.groupby("night")[f"{ch}_slope"].median()
            if gn.size:
                import raw_quality_check as rq
                add(f"glue fallback gain {ch}", "raw_quality_check.REF_GAIN[3.75]", rq.REF_GAIN[3.75][ch],
                    round(float(gn.median()), 1), f"{len(g)} profiles, {gn.size} nights", f"night medians {gn.min():.1f}-{gn.max():.1f}")
        c = Q[Q.is_night & (Q.cal_status == "ok")].groupby("night").C.median()
        if c.size:
            add("depol C (report)", "measured per night", "-", round(float(c.median()), 3), f"{c.size} nights",
                f"night-to-night CV {c.std() / c.mean() * 100:.0f} % (stable C = stable filter transmission ratio)")

    # dead time, background (raw files)
    D = deadtime_and_bg(days, since, until)
    D.to_csv(OUT / "raw_rows.csv", index=False, encoding="utf-8-sig")
    if len(D):
        for ch in ("par", "perp"):
            if f"tau_{ch}" in D:
                g = D[D.night & (D[f"r2_{ch}"] >= 0.999)]
                if len(g):
                    add(f"dead time {ch} (check)", f"nrb_engine.DEAD_TIME_NS_{ch.upper()}", getattr(ne, f"DEAD_TIME_NS_{ch.upper()}"),
                        round(float(g[f"tau_{ch}"].median()), 2), f"{len(g)} files", "standing value 4.9 ns unless clearly off")
            day_bg = D[D.day_09_16][f"bg_{ch}"]
            if len(day_bg):
                add(f"day background {ch} (report)", "-", "-", f"median {day_bg.median():.1f} / max {day_bg.max():.1f} MHz", f"{len(day_bg)} files")

    if a.sa:
        months = sorted({pd.Timestamp(d).strftime("%Y-%m-01") for d in days})
        for tag, v in lidar_ratio(months).items():
            add(f"S_a {tag}", "fernald_engine.SA_MEASURED_BY_MONTH", "default 66", v.get("S_a_13_17"),
                f"{v.get('n_13_17')} afternoon cases", f"all-day median {v.get('S_a_all')} (n {v.get('n_all')}); use 13-17 h")

    # write
    T = pd.DataFrame(rows, columns=["constant", "where", "current", "proposed", "n", "spread / note"])
    T.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    json.dump({"period": [str(since), str(until)], "nights": [str(n) for n in nights], "proposed": prop, "warnings": warn},
              open(OUT / "proposed.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    md = [f"# Post-filter re-measurement · {since:%Y-%m-%d %H:%M} .. {until:%Y-%m-%d %H:%M}", "",
          f"Matched cloud-free night profiles: {len(P)} on {len(nights)} nights "
          f"({', '.join(f'{k:%d/%m}: {v}' for k, v in per_night.items())}).", ""]
    md += [f"> **Warning:** {w}" for w in warn] + ([""] if warn else [])
    md += ["| constant | where | current | proposed | n | spread / note |", "|---|---|---|---|---|---|"]
    md += [f"| {r[0]} | `{r[1]}` | {r[2]} | **{r[3]}** | {r[4]} | {r[5]} |" for r in rows]
    md += ["", "Nothing was changed in the code. Apply the values in the files named, then re-run the post-filter days."]
    (OUT / "summary.md").write_text("\n".join(md), encoding="utf-8")
    log("\n" + T.to_string(index=False))
    for w in warn:
        log("[WARN]", w)
    log(f"\nwritten: {OUT.relative_to(REPO)}/summary.md, proposed.json, CSVs")


if __name__ == "__main__":
    main()
