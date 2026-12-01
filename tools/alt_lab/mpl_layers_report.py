"""Tables + figures for step 4 (run mpl_layers.py first). Reads results/mpl_layers_night.csv,
results/mpl_type_delta.csv and results/mpl_type_bins_sample.npz; writes results/mpl_layers_*.png
and results/mpl_layers_season.csv."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

H = Path(__file__).parent
R = H / "results"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e4e2dc"
GROUPS = [("Clean aerosol", ["CleanAerosol"], "#2a78d6"), ("Polluted aerosol", ["PollutedAerosol"], "#eb6834"),
          ("Cloud", ["WaterCloud", "MixedCloud"], "#1baf7a"), ("Dust / ash / rain", ["Ice/dust/ash", "Rain/Dust"], "#eda100"),
          ("Molecular", ["Molecular"], "#c9c7c1"), ("Undetected", ["Undetected"], "#898781")]
CODE_GROUP = {0: 2, 1: 2, 2: 3, 3: 3, 4: 4, 5: 0, 6: 1, 7: 5}
SEASONS = ["cool-dry", "hot-burning", "wet"]
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "axes.labelcolor": INK2, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.titlecolor": INK, "axes.edgecolor": GRID})


def clean(ax):
    for sp in ax.spines.values():
        sp.set_visible(False)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    S = pd.read_csv(R / "mpl_layers_night.csv", parse_dates=["Time"])
    TD = pd.read_csv(R / "mpl_type_delta.csv")
    two = S.two_layer_kept.astype(bool)

    # 1. per season, per layer
    rows = []
    for s_ in SEASONS + ["all"]:
        g = S if s_ == "all" else S[S.season == s_]
        t2 = g[g.two_layer_kept.astype(bool)]
        both = t2.layer1_delta_p.notna() & t2.layer2_delta_p.notna()
        dd = (t2.layer1_delta_p - t2.layer2_delta_p)[both]
        k = int((dd > 0).sum())
        rows.append({"season": s_, "night profiles": len(g), "two layers %": g.two_layer_kept.mean() * 100,
                     "lower top km": t2.ALT_lower_m.median() / 1000, "upper top km": g.ALT_upper_m.median() / 1000,
                     "L1 δv": g.layer1_delta_v.median(), "L2 δv": t2.layer2_delta_v.median(), "free δv": g.free_delta_v.median(),
                     "L1 R_att": g.layer1_R_att.median(), "L2 R_att": t2.layer2_R_att.median(),
                     "L1 δp": g.layer1_delta_p.median(), "L2 δp": t2.layer2_delta_p.median(),
                     "L1−L2 δp": dd.median(), "L1>L2 %": k / max(len(dd), 1) * 100,
                     "p (sign test)": binomtest(k, len(dd)).pvalue if len(dd) else np.nan, "pairs": len(dd)})
    T = pd.DataFrame(rows)
    T.to_csv(R / "mpl_layers_season.csv", index=False, encoding="utf-8-sig")
    print(f"delta_mol used: see mpl_layers.log · night profiles {len(S)}")
    print(T.round(4).to_string(index=False))

    # 2. type composition per layer and season (mean share of the layer's bins)
    comp = []
    for s_ in SEASONS:
        g = S[S.season == s_]
        for tag, sel in (("layer 1", g.index), ("layer 2", g[g.two_layer_kept.astype(bool)].index), ("above", g.index)):
            pre = {"layer 1": "L1", "layer 2": "L2", "above": "free"}[tag]
            row = {"season": s_, "layer": tag}
            for name, members, _ in GROUPS:
                row[name] = S.loc[sel, [f"{pre}_{m}" for m in members]].sum(axis=1, min_count=1).mean() * 100
            comp.append(row)
    C = pd.DataFrame(comp)
    print("\nMPL particle type, mean share of the layer's bins (%):")
    print(C.round(1).to_string(index=False))
    print("\nMPL type → night delta_v (bins 0.3-4 km, cross SNR >= 3), all seasons:")
    print(TD[TD.season == "all"][["type", "bins", "dv_p10", "dv_p50", "dv_p90", "Ratt_p10", "Ratt_p50", "Ratt_p90"]].round(3).to_string(index=False))

    # figure A: type composition per layer and season
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4), sharey=True)
    for ax, s_ in zip(axes, SEASONS):
        g = C[C.season == s_]
        left = np.zeros(len(g))
        for name, _, col in GROUPS:
            v = g[name].fillna(0).to_numpy()
            ax.barh(g.layer, v, left=left, color=col, height=0.62, edgecolor="white", linewidth=1.5)
            for j, (x0, w) in enumerate(zip(left, v)):
                if w >= 9:
                    ax.text(x0 + w / 2, j, f"{w:.0f}", ha="center", va="center", fontsize=8.5,
                            color="white" if name not in ("Molecular",) else INK)
            left += v
        ax.set_title(f"{s_}  (n {int((S.season == s_).sum())} night profiles)", loc="left", fontsize=10, fontweight="bold")
        ax.set_xlim(0, 100); ax.invert_yaxis(); ax.set_xlabel("% of the layer's range bins")
        ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True); clean(ax)
    fig.legend(handles=[Patch(color=c, label=n) for n, _, c in GROUPS], loc="upper left", ncol=6, frameon=False,
               bbox_to_anchor=(0.01, 1.02), fontsize=9)
    fig.suptitle("Mini-MPL particle type in each layer, nights 20:00–04:59 (layers from S5; layer 2 = two-layer nights only)",
                 x=0.01, y=1.09, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(R / "mpl_layers_types.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # figure B: what the MPL classifier means in delta_v / R_att (majority type per cell)
    z = np.load(R / "mpl_type_bins_sample.npz")
    grp = np.vectorize(CODE_GROUP.get)(z["pt"])
    xr = np.log10(np.clip(z["ra"], 0.5, 300)); yd = np.clip(z["dv"], 0, 0.3)
    xb, yb = np.linspace(np.log10(0.5), np.log10(300), 61), np.linspace(0, 0.3, 61)
    counts = np.zeros((6, 60, 60))
    for k in range(6):
        counts[k] = np.histogram2d(xr[grp == k], yd[grp == k], bins=[xb, yb])[0]
    tot = counts.sum(0)
    maj = np.where(tot >= 5, counts.argmax(0), -1).astype(float)
    maj[maj < 0] = np.nan
    from matplotlib.colors import ListedColormap
    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    ax.pcolormesh(10 ** xb, yb, maj.T, cmap=ListedColormap([c for _, _, c in GROUPS]), vmin=-0.5, vmax=5.5, shading="flat")
    ax.set_xscale("log"); ax.set_xlabel("attenuated scattering ratio R_att (NRB / molecular, = 1 at 4.5–5.5 km)")
    ax.set_ylabel("volume depolarization δv (MPL, night)")
    ax.set_title("Which MPL particle type wins in each δv × R_att cell (night bins, 0.3–4 km, ≥ 5 bins per cell)",
                 loc="left", fontsize=10.5, fontweight="bold")
    ax.grid(color="white", lw=0.6, alpha=0.6); clean(ax)
    ax.legend(handles=[Patch(color=c, label=n) for n, _, c in GROUPS], loc="upper right", frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(R / "mpl_layers_typemap.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("\nfigures:", R / "mpl_layers_types.png", R / "mpl_layers_typemap.png")


if __name__ == "__main__":
    main()
