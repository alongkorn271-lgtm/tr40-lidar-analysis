"""Background and signal of the TR40 before and after the 532 nm 0.2 nm filter (installed 2026-12-01 18:30 local).

Straight from the raw Licel files of the day folders (read-only), per file and channel (parallel / perpendicular):
  bg_ph     photon background, MHz: median of photon_MHz over the pre-trigger record (the first 3840 m of the
            trace, before the laser fires; nrb_engine.PRETRIGGER_TRACE_DISTANCE_M); bg_ph_far = the same at 22-29 km
  bg_an     analog background, mV: the same over the pre-trigger record
  sig_ph    photon signal at 2-3 km, background removed, MHz (night use: the photon channel is in dead-time
            trouble near the ground by day)
  sig_an    analog signal at 0.5-1 km, background removed, mV
  snr_ph    sig_ph / sqrt(bg_ph) per file, relative (same shots and bin width before and after)
Files are "after" from 2026-12-01 18:30 local (file time = end of the acquisition, local).
Usage: python filter_background.py [YYYY-MM-DD ...]   (default: 16-24 + 30 Nov, 1-2 Dec)
Writes results/filter_background.csv and results/filter_background.png.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).parent
REPO = H.parents[1]
sys.path.insert(0, str(REPO))
import licel_binary_reader as lbr  # noqa: E402

ROOT = Path(json.load(open(REPO / "auto_config.local.json", encoding="utf-8"))["root"])
FILTER_AT = pd.Timestamp("2026-12-01 18:30")
DAYS = [f"2026-11-{d:02d}" for d in (16, 17, 18, 19, 20, 21, 22, 23, 24, 30)] + ["2026-12-01", "2026-12-02"]
INBOX = ROOT / "Raw data"


def month_folder(day: str) -> Path:
    t = pd.Timestamp(day)
    return ROOT / f"{t:%B-%Y}" / day / "raw"


def file_time(rf) -> pd.Timestamp:
    return pd.to_datetime(rf.stop_time, dayfirst=True, errors="coerce")


def measure(path: Path):
    rf = lbr.parse_raw_file(path)
    arr = lbr.raw_file_to_array(rf)
    dr = rf.datasets[0].binwidth_m
    pre = int(round(3840.0 / dr))                     # pre-trigger bins: the laser fires at bin `pre`
    idx = np.arange(arr.shape[0])
    r = dr * (idx - pre + 1)
    ptg = (idx >= 50) & (idx < pre - 50)
    far = (r >= 22000) & (r <= 29000)
    mid = (r >= 2000) & (r <= 3000)
    near = (r >= 500) & (r <= 1000)
    out = {"file": path.name, "t": file_time(rf), "shots": rf.shots, "bin_m": dr}
    for ch, c0 in (("par", 0), ("perp", 4)):
        an, ph = arr[:, c0], arr[:, c0 + 2]
        bga, bgp = float(np.mean(an[ptg])), float(np.mean(ph[ptg]))
        out[f"bg_an_{ch}"] = bga
        out[f"bg_ph_{ch}"] = bgp
        out[f"bg_ph_far_{ch}"] = float(np.mean(ph[far]))
        out[f"sig_ph_{ch}"] = float(np.median(ph[mid]) - bgp)
        out[f"sig_an_{ch}"] = float(np.median(an[near]) - bga)
        out[f"snr_ph_{ch}"] = out[f"sig_ph_{ch}"] / np.sqrt(bgp) if bgp > 0 else np.nan
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    days = [a for a in sys.argv[1:] if not a.startswith("--")] or DAYS
    rows = []
    for day in days:
        raw = month_folder(day)
        files = sorted(p for p in raw.glob("a*") if p.is_file()) if raw.exists() else []
        if day >= "2026-12-02":                       # today's newest files may still be only in the inbox
            have = {p.name for p in files}
            files += sorted(p for p in INBOX.glob(f"a26C{day[-2:]}*") if p.name not in have)
        for p in files:
            try:
                m = measure(p)
            except Exception as e:                    # a half-written file, a test file
                print("skip", p.name, e)
                continue
            m["day"] = day
            rows.append(m)
    D = pd.DataFrame(rows).dropna(subset=["t"]).sort_values("t").reset_index(drop=True)
    D["after"] = D.t >= FILTER_AT
    D["hour"] = D.t.dt.hour + D.t.dt.minute / 60
    D["period"] = np.select([(D.hour >= 9) & (D.hour < 16), (D.hour >= 20) | (D.hour < 5)],
                            ["day 09-16", "night 20-05"], "twilight")
    D.to_csv(H / "results" / "filter_background.csv", index=False, encoding="utf-8-sig")
    cols = ["bg_ph_par", "bg_ph_perp", "bg_ph_far_par", "bg_ph_far_perp", "bg_an_par", "bg_an_perp", "sig_ph_par", "sig_ph_perp",
            "sig_an_par", "sig_an_perp", "snr_ph_par", "snr_ph_perp"]
    T = D.groupby(["period", "after"])[cols].median().round(3)
    T["n"] = D.groupby(["period", "after"]).size()
    print(T.T.to_string())
    print("\nfiles after the filter:", int(D.after.sum()), "· before:", int((~D.after).sum()),
          "· shots", sorted(D.shots.unique()), "· bin", sorted(D.bin_m.unique()))
    plot(D)


def plot(D: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
    for ax, ch, name in ((axes[0], "par", "parallel (∥)"), (axes[1], "perp", "perpendicular (⊥)")):
        for after, color, label in ((False, "#9a9a9a", "before the filter (16-30 Nov, 1 Dec before 18:30)"),
                                    (True, "#1f4e9c", "after the 0.2 nm filter (1 Dec 18:30 on)")):
            g = D[D.after == after]
            ax.scatter(g.hour, g[f"bg_ph_{ch}"], s=12 if after else 7, color=color, alpha=0.85 if after else 0.45,
                       label=label, edgecolors="none")
        ax.set_yscale("log")
        ax.set_xlim(0, 24); ax.set_xticks(range(0, 25, 3))
        ax.set_xlabel("local time (h)")
        ax.set_title(f"photon background, {name}", loc="left", fontsize=11)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    axes[0].set_ylabel("background (MHz, pre-trigger mean)")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("TR40 background before and after the 532 nm 0.2 nm filter", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(H / "results" / "filter_background.png", dpi=120, facecolor="white")
    print("figure:", H / "results" / "filter_background.png")


if __name__ == "__main__":
    main()
