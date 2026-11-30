"""Roadmap S6, step 3: our S1/S2/S5 on the Mini-MPL co-pol NRB, next to the MPL's own `pbls`
and the team's PBLH (Macatangay et al., 2025 — see team_pblh.py).

The same pbl_engine code as the TR40 run (two_layer_tops, layer_gap_rise, apply_layer_rules). Only the
search window is MPL-specific: 300-4000 m, capped at the SNR-trusted top (copol SNR >= 3) when the
SNR is known, and below the lowest MPL cloud base minus the usual margin (bases <= 300 m are ignored,
as in the engine). The MPL NRB is already range-corrected and overlap-corrected; it is in absolute
units, which the edge search does not care about.

  python tools/alt_lab/mpl_s5.py april      1-17 Apr 2026 from the team's .mat (no SNR there)
  python tools/alt_lab/mpl_s5.py year       every profile of cache_mpl/ + team PBLH + pbls, by season
Everything is written to results/ in the repo.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).parent
sys.path.insert(0, str(H))
sys.path.insert(0, str(H.parents[1]))
import pbl_engine as pe  # noqa: E402
import layer_classifier as lc  # noqa: E402
import team_pblh as tp  # noqa: E402

R = H / "results"


def window_top(r_m, snr=None, cloud_base_km=np.nan) -> float:
    hi = pe.TWO_LAYER_RMAX_M
    if snr is not None and np.isfinite(snr).any():
        st = pe.snr_trusted_top_m(r_m, snr, snr_min=3.0)
        if np.isfinite(st) and st > pe.TWO_LAYER_RMIN_M:
            hi = min(hi, float(st))
    if np.isfinite(cloud_base_km) and cloud_base_km * 1000 > pe.TWO_LAYER_RMIN_M:
        hi = min(hi, cloud_base_km * 1000 - lc.CLOUD_MARGIN_M)
    return hi


def run_s5(t_lt, r_km, nrb, cloud_base_km, snr=None) -> pd.DataFrame:
    r_m = np.asarray(r_km, float) * 1000.0
    rows = []
    for i in range(len(t_lt)):
        y = np.asarray(nrb[i], float)
        hi = window_top(r_m, None if snr is None else np.asarray(snr[i], float), cloud_base_km[i])
        lo_top, up_top = (pe.two_layer_tops(r_m, y, pe.TWO_LAYER_RMIN_M, hi) if hi > pe.TWO_LAYER_RMIN_M
                          else (np.nan, np.nan))
        rows.append(dict(Time=pd.Timestamp(t_lt[i]), window_top_m=hi, ALT_lower_m=lo_top, ALT_upper_m=up_top,
                         two_layer=bool(np.isfinite(lo_top) and np.isfinite(up_top) and up_top - lo_top > pe.TWO_LAYER_MIN_SEP_M),
                         layer_gap_rise=pe.layer_gap_rise(r_m, y, lo_top, up_top)))
    return pe.apply_layer_rules(pd.DataFrame(rows))


def load_april_mat():
    import netCDF4
    with netCDF4.Dataset(tp.MPL_ROOT / "202604" / "LiDAR202604_wBG.mat") as m:      # read-only
        g = lambda k: np.asarray(m[k][:], float)
        t = tp.datenum_to_ts(g("SerialDateLiDAR"))
        d = dict(t=t, r_km=np.asarray(m["range_nrb"][:], float).ravel(), nrb=g("NRB"), pbls=g("ALT").ravel(),
                 T=g("T").ravel(), team_mh=g("MH_TDMMAA").ravel(),
                 cloud_base=np.nanmin(np.where(np.isfinite(g("cloud1")), g("cloud1"), np.inf), axis=0))
    d["cloud_base"][~np.isfinite(d["cloud_base"])] = np.nan
    d["team_pbl"] = tp.movmean_matlab(d["team_mh"], tp.WINDOW_PROFILES)
    return d


def compare(S: pd.DataFrame, tag: str) -> None:
    """Medians by period and hour; pairwise median |Δ| (km)."""
    S = S.copy()
    S["hour"] = S.Time.dt.hour
    for c in ("ALT_upper_m", "PBL_m", "RL_top_m", "ALT_lower_m"):
        S[c.replace("_m", "_km")] = S[c] / 1000
    cols = [("MPL pbls", "pbls_km"), ("team PBL (raw)", "team_mh_km"), ("team PBL (3 h)", "team_pbl_km"),
            ("S5 PBL_m", "PBL_km"), ("S5 RL_top", "RL_top_km"), ("S5 upper", "ALT_upper_km")]
    print(f"\n== {tag}: {len(S)} profiles · two layers {S.two_layer_kept.mean() * 100:.0f} % (kept) · "
          f"PBL_m empty (night, one layer) {S.PBL_m.isna().mean() * 100:.0f} %")
    print("  median by local hour (km): hour | " + " | ".join(n for n, _ in cols))
    h = S.groupby("hour")[[c for _, c in cols]].median()
    for hr, r in h.iterrows():
        print(f"   {hr:02d} | " + " | ".join(f"{v:5.2f}" for v in r.to_numpy()))
    print("  median |Δ| (km) by period:")
    pairs = [("S5 PBL_m", "PBL_km", "team PBL (raw)", "team_mh_km"), ("S5 PBL_m", "PBL_km", "MPL pbls", "pbls_km"),
             ("S5 RL_top", "RL_top_km", "MPL pbls", "pbls_km"), ("S5 upper", "ALT_upper_km", "MPL pbls", "pbls_km"),
             ("team PBL (raw)", "team_mh_km", "MPL pbls", "pbls_km")]
    for per in ("night", "morning", "afternoon"):
        g = S[S.day_period == per]
        out = []
        for an, a, bn, b in pairs:
            m = g[a].notna() & g[b].notna()
            if m.sum():
                out.append(f"{an} vs {bn} {np.median(np.abs(g[a][m] - g[b][m])):.2f} ({m.sum()})")
        print(f"   {per:9s} " + " · ".join(out))


def plot_days(S: pd.DataFrame, d: dict, days, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.patheffects as pe_
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
    ORANGE, AQUA, BLUE, GREY = "#eb6834", "#1baf7a", "#2a78d6", "#3d3c39"
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "axes.labelcolor": INK2,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    halo = [pe_.withStroke(linewidth=3.0, foreground="white")]
    t = pd.DatetimeIndex(d["t"])
    r = d["r_km"]
    keep = (r >= 0.15) & (r <= 4.0)
    fig, axes = plt.subplots(len(days), 1, figsize=(12, 3.3 * len(days) + 0.6))
    for ax, day in zip(np.atleast_1d(axes), days):
        sel = (t >= pd.Timestamp(day)) & (t < pd.Timestamp(day) + pd.Timedelta("1D"))
        if not sel.any():
            continue
        Z = np.log10(np.where(d["nrb"][sel][:, keep] > 0, d["nrb"][sel][:, keep], np.nan)).T
        Z = Z - np.nanpercentile(Z, 98, axis=0, keepdims=True)
        lo, hi = np.nanpercentile(Z, [4, 99.5])
        ax.pcolormesh(t[sel], r[keep], Z, cmap="Greys", vmin=lo, vmax=hi, shading="nearest", rasterized=True)
        g = S[(S.Time >= pd.Timestamp(day)) & (S.Time < pd.Timestamp(day) + pd.Timedelta("1D"))]
        ax.plot(t[sel], d["pbls"][sel], color=GREY, lw=0.9, alpha=0.9, label="MPL pbls")
        ax.plot(t[sel], d["team_pbl"][sel], color=BLUE, lw=1.8, path_effects=halo)
        ax.scatter(g.Time, g.RL_top_m / 1000, s=7, marker="D", color=AQUA, lw=0, zorder=4)
        ax.scatter(g.Time, g.PBL_m / 1000, s=9, color=ORANGE, lw=0, zorder=5)
        d0 = pd.Timestamp(day)
        rise, noon, sset = pe.sun_times(d0)
        for a_, b_ in ((d0, rise + pd.Timedelta(hours=pe.NIGHT_UNTIL_SUNRISE_H)), (sset, d0 + pd.Timedelta("1D"))):
            ax.axvspan(a_, b_, ymin=0.965, ymax=1.0, color=GREY, lw=0)
        ax.set_xlim(d0, d0 + pd.Timedelta("1D")); ax.set_ylim(0.15, 4.0)
        ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 25, 3)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.set_ylabel("height (km AGL)")
        ax.set_title(f"{d0:%a %d %b %Y}", loc="left", fontsize=10, fontweight="bold", pad=8)
        for sp in ax.spines.values():
            sp.set_visible(False)
    np.atleast_1d(axes)[-1].set_xlabel("local time (dark strip on top = S5 night)")
    fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=5, color=ORANGE, label="S5 PBL_m (ours)"),
                        Line2D([], [], ls="", marker="D", ms=4, color=AQUA, label="S5 residual-layer top"),
                        Line2D([], [], color=BLUE, lw=2, label="team PBLH (3-h mean)"),
                        Line2D([], [], color=GREY, lw=1, label="MPL pbls (team calls it ALT)")],
               loc="upper left", ncol=4, frameon=False, bbox_to_anchor=(0.01, 1.0), fontsize=9.5)
    fig.suptitle("Mini-MPL co-pol NRB, April 2026 (burning season): three ways to place the boundary layer",
                 x=0.01, y=1.035, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print("figure:", out)


def run_year():
    """S5 on every profile of cache_mpl/ (continuous upper window, cap 750 m, as in mpl_layers.py),
    joined with the team PBLH (results/team_pblh/team_pblh_all.csv) and the MPL pbls; seasonal
    hourly medians + agreement by period. Writes results/mpl_s5_year.csv and mpl_s5_year_diurnal.png."""
    import time
    import mpl_layers as ML
    t0 = time.time()
    Z = ML.load()
    t = pd.DatetimeIndex(Z["t_lt"])
    r_m = Z["r_km"].astype(float) * 1000.0
    base = np.where(np.isfinite(Z["clouds"][:, :, 0]), Z["clouds"][:, :, 0], np.inf).min(axis=1)
    base[~np.isfinite(base)] = np.nan
    pbls = np.concatenate([np.load(f)["pbls"][:, 0] for f in sorted((H / "cache_mpl").glob("[0-9]" * 6 + ".npz"))])
    pbls = pbls[np.argsort(np.concatenate([np.load(f)["t_lt"] for f in sorted((H / "cache_mpl").glob("[0-9]" * 6 + ".npz"))]), kind="stable")]
    rows = []
    for i in range(len(t)):
        y = Z["copol_nrb"][i].astype(float)
        hi = window_top(r_m, Z["copol_snr"][i].astype(float), base[i])
        lo, up = ML.tops(r_m, y, pe.TWO_LAYER_RMIN_M, hi) if hi > pe.TWO_LAYER_RMIN_M else (np.nan, np.nan)
        rows.append(dict(Time=t[i], ALT_lower_m=lo, ALT_upper_m=up, layer_gap_rise=pe.layer_gap_rise(r_m, y, lo, up),
                         pbls_km=pbls[i], cloud_base_km=base[i]))
        if i % 20000 == 0:
            print(f"  {i}/{len(t)} ({time.time() - t0:.0f} s)", flush=True)
    S = pe.apply_layer_rules(pd.DataFrame(rows))
    T = pd.read_csv(R / "team_pblh" / "team_pblh_all.csv", parse_dates=["DateTime"])
    T = T.drop_duplicates("DateTime").set_index("DateTime")
    S["team_mh_km"] = T.MH_km.reindex(S.Time).to_numpy()
    S["team_pbl_km"] = T.PBL_km.reindex(S.Time).to_numpy()
    S["season"] = S.Time.dt.month.map(ML.SEASON)
    S.to_csv(R / "mpl_s5_year.csv", index=False, encoding="utf-8-sig")
    print(f"S5 on {len(S)} profiles in {time.time() - t0:.0f} s; team PBL joined for {S.team_mh_km.notna().sum()}")
    for s_ in ("cool-dry", "hot-burning", "wet"):
        compare(S[(S.season == s_) & ~(S.cloud_base_km < 3)], f"{s_} (no MPL cloud below 3 km)")
    plot_year(S)


def plot_year(S: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e4e2dc"
    ORANGE, AQUA, BLUE, GREY = "#eb6834", "#1baf7a", "#2a78d6", "#3d3c39"
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "axes.labelcolor": INK2,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    C = S[~(S.cloud_base_km < 3)].copy()
    C["h"] = C.Time.dt.hour + 0.5
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    for ax, s_ in zip(axes, ("cool-dry", "hot-burning", "wet")):
        g = C[C.season == s_].groupby("h")
        ax.plot(g.pbls_km.median().index, g.pbls_km.median(), color=GREY, lw=1.6)
        ax.plot(g.team_mh_km.median().index, g.team_mh_km.median(), color=BLUE, lw=2.2)
        ax.plot(g.PBL_m.median().index, g.PBL_m.median() / 1000, color=ORANGE, lw=2.2, marker="o", ms=3)
        ax.plot(g.RL_top_m.median().index, g.RL_top_m.median() / 1000, color=AQUA, lw=1.6, ls=(0, (4, 2)))
        ax.set_title(f"{s_}  (n {int((C.season == s_).sum())})", loc="left", fontsize=10, fontweight="bold")
        ax.set_xlim(0, 24); ax.set_xticks(range(0, 25, 3)); ax.set_ylim(0, 2.6)
        ax.set_xlabel("local hour"); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].set_ylabel("height (km AGL), hourly median")
    fig.legend(handles=[Line2D([], [], color=GREY, lw=1.6, label="MPL pbls (team calls it ALT)"),
                        Line2D([], [], color=BLUE, lw=2.2, label="team PBLH (per profile, before the 3-h mean)"),
                        Line2D([], [], color=ORANGE, lw=2.2, marker="o", ms=3, label="S5 PBL_m (ours)"),
                        Line2D([], [], color=AQUA, lw=1.6, ls=(0, (4, 2)), label="S5 residual-layer top")],
               loc="upper left", ncol=4, frameon=False, bbox_to_anchor=(0.01, 1.03), fontsize=9)
    fig.suptitle("Mini-MPL year (Mar 2025 – May 2026), no MPL cloud below 3 km: three boundary-layer products by hour",
                 x=0.01, y=1.11, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(R / "mpl_s5_year_diurnal.png", dpi=140, bbox_inches="tight")
    print("figure:", R / "mpl_s5_year_diurnal.png")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:] or ["april"]
    if args == ["april"]:
        d = load_april_mat()
        S = run_s5(d["t"], d["r_km"], d["nrb"], d["cloud_base"])
        S["pbls_km"], S["team_mh_km"], S["team_pbl_km"] = d["pbls"], d["team_mh"], d["team_pbl"]
        S.to_csv(R / "mpl_s5_april2026.csv", index=False, encoding="utf-8-sig")
        compare(S, "1-17 Apr 2026 (no SNR cap: the .mat has no SNR)")
        plot_days(S, d, sys.argv[2:] or ["2026-04-03", "2026-04-08", "2026-04-14"], R / "mpl_s5_april2026.png")
    else:
        run_year()
