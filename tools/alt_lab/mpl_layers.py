"""Roadmap S6, step 4: depolarization and particle type of each layer, Mini-MPL year, night only.

Night = 20:00-04:59 local (the MPL depol is ~0 by day in the hot months). Per profile (cache_mpl/):
  * tops: lower = pbl_engine lower top (fixed 250 m Haar); upper = continuous height-adaptive window,
    cap 750 m (step 3; the integer-bin window piles up below 1.5 km). Search window 300-4000 m, capped
    at the copol SNR-trusted top and below the lowest MPL cloud base - margin.
  * S5 rules (pbl_engine.apply_layer_rules): two_layer_kept, labels.
  * per layer (pbl_engine.layer_depol_stats): delta_v (MPL depolarization_ratio = volume delta, same
    definition as ours), R_att (NRB / beta_mol, = 1 at 4.5-5.5 km) and delta_p, bins with cross SNR >= 3.
    delta_mol = median delta_v of the bins SigmaMPL calls Molecular (measured here, ~0.006).
  * depol = 1e-7 is SigmaMPL's fill for unclassified bins and is treated as missing.
  * per layer: share of each MPL particle_type (0 WaterCloud, 1 MixedCloud, 2 Ice/dust/ash, 3 Rain/Dust,
    4 Molecular, 5 CleanAerosol, 6 PollutedAerosol, 7 Undetected).
And bin by bin (0.3-4 km, night, cross SNR >= 3): delta_v and R_att of each MPL type -> what the
SigmaMPL classifier means in delta terms (to build TR40 rules after the delta calibration, S7).
Writes results/mpl_layers_night.csv, results/mpl_type_delta.csv, results/mpl_layers_*.png.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).parent
sys.path.insert(0, str(H))
sys.path.insert(0, str(H.parents[1]))
import pbl_engine as pe  # noqa: E402
import layer_classifier as lc  # noqa: E402
from ripple_check import haar_frac  # noqa: E402

R = H / "results"
TYPES = ["WaterCloud", "MixedCloud", "Ice/dust/ash", "Rain/Dust", "Molecular", "CleanAerosol",
         "PollutedAerosol", "Undetected"]
UPPER_CAP_M = 750.0
SEASON = {11: "cool-dry", 12: "cool-dry", 1: "cool-dry", 2: "cool-dry", 3: "hot-burning", 4: "hot-burning",
          5: "wet", 6: "wet", 7: "wet", 8: "wet"}


def load():
    files = sorted((H / "cache_mpl").glob("[0-9]" * 6 + ".npz"))
    keys = ("t_lt", "copol_nrb", "copol_snr", "crosspol_snr", "depol", "particle_type", "clouds")
    Z = {k: np.concatenate([np.load(f)[k] for f in files]) for k in keys}
    o = np.argsort(Z["t_lt"], kind="stable")
    Z = {k: v[o] for k, v in Z.items()}
    Z["r_km"] = np.load(files[0])["r_km"]
    # SigmaMPL writes depol = 1e-7 where it cannot classify ("Undetected"): a fill value, not a measurement
    Z["depol"] = np.where(Z["depol"] > 1e-6, Z["depol"], np.nan).astype(np.float32)
    return Z


def tops(r_m, y, rmin, rmax):
    lower, _ = pe.two_layer_tops(r_m, y, rmin, rmax)
    upper = np.nan
    s = pe._lowpassed(r_m, y, pe.UPPER_FC, pe.FFT_ORDER, pe.FFT_PAD_FRAC)
    if s is not None:
        W = haar_frac(s[0], s[1], s[2], pe.UPPER_K, pe.UPPER_AMIN_M, UPPER_CAP_M)
        c = pe.falling_edges(W, s[0], rmin, rmax, multilayer_limit=pe.UPPER_ML)
        if c:
            upper = float(max(h for h, _ in c))
    return lower, upper


def type_shares(r_m, ptype, a, b):
    if not (np.isfinite(a) and np.isfinite(b) and b - a >= 60):
        return [np.nan] * len(TYPES)
    m = (r_m >= a) & (r_m <= b)
    if m.sum() < 3:
        return [np.nan] * len(TYPES)
    c = np.bincount(np.clip(ptype[m].astype(int), 0, 7), minlength=8)
    return list(c / c.sum())


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    Z = load()
    t = pd.DatetimeIndex(Z["t_lt"])
    r_m = Z["r_km"].astype(float) * 1000.0
    night = (t.hour >= 20) | (t.hour < 5)
    idx = np.where(night)[0]
    base = np.where(np.isfinite(Z["clouds"][:, :, 0]), Z["clouds"][:, :, 0], np.inf).min(axis=1)
    base[~np.isfinite(base)] = np.nan
    print(f"{len(t)} profiles, {len(idx)} at night · loaded in {time.time() - t0:.0f} s", flush=True)

    # MPL effective delta_mol: median delta_v of the bins SigmaMPL calls "Molecular" (night, cross SNR >= 3);
    # also reported: clear air at 4.5-5.5 km with R_att 0.9-1.1 (depol fill values removed)
    from fernald_engine import molecular_backscatter_532
    bm = molecular_backscatter_532(r_m)
    ref = (r_m >= 4500) & (r_m <= 5500)
    nrb_n = Z["copol_nrb"][idx].astype(float)
    att = nrb_n / bm
    Ratt = att / np.nanmedian(att[:, ref], axis=1, keepdims=True)
    clear = ref[None, :] & (Ratt > 0.9) & (Ratt < 1.1) & (Z["crosspol_snr"][idx] >= 3) & np.isfinite(Z["depol"][idx])
    mol = (Z["particle_type"][idx] == 4) & (Z["crosspol_snr"][idx] >= 3) & np.isfinite(Z["depol"][idx])
    dmol = float(np.nanmedian(Z["depol"][idx][mol])) if mol.sum() > 1000 else 0.0040
    print(f"MPL delta_v of 'Molecular' bins: {dmol:.4f} ({int(mol.sum())} bins) → used as delta_mol · clear air 4.5-5.5 km "
          f"R_att 0.9-1.1: {np.nanmedian(Z['depol'][idx][clear]) if clear.sum() else np.nan:.4f} ({int(clear.sum())} bins)", flush=True)

    rows = []
    for n, i in enumerate(idx):
        y = Z["copol_nrb"][i].astype(float)
        hi = pe.TWO_LAYER_RMAX_M
        st = pe.snr_trusted_top_m(r_m, Z["copol_snr"][i].astype(float), snr_min=3.0)
        if np.isfinite(st) and st > pe.TWO_LAYER_RMIN_M:
            hi = min(hi, float(st))
        if np.isfinite(base[i]) and base[i] * 1000 > pe.TWO_LAYER_RMIN_M:
            hi = min(hi, base[i] * 1000 - lc.CLOUD_MARGIN_M)
        lo, up = tops(r_m, y, pe.TWO_LAYER_RMIN_M, hi) if hi > pe.TWO_LAYER_RMIN_M else (np.nan, np.nan)
        rows.append(dict(i=i, Time=t[i], ALT_lower_m=lo, ALT_upper_m=up, window_top_m=hi,
                         cloud_base_km=base[i], layer_gap_rise=pe.layer_gap_rise(r_m, y, lo, up)))
        if n % 10000 == 0:
            print(f"  tops {n}/{len(idx)} ({time.time() - t0:.0f} s)", flush=True)
    S = pe.apply_layer_rules(pd.DataFrame(rows))

    out = []
    for n, row in enumerate(S.itertuples()):
        i = row.i
        y = Z["copol_nrb"][i].astype(float)
        dv = Z["depol"][i].astype(float)
        two = bool(row.two_layer_kept)
        lo = row.ALT_lower_m if two else row.ALT_upper_m          # one layer: layer 1 runs to the top
        st = pe.layer_depol_stats(r_m, dv, y, lo, row.ALT_upper_m, dmol, Z["crosspol_snr"][i].astype(float))
        top1 = row.ALT_lower_m if two else row.ALT_upper_m
        sh1 = type_shares(r_m, Z["particle_type"][i], pe.LAYER_DELTA_RMIN_M, top1 - 100)
        sh2 = type_shares(r_m, Z["particle_type"][i], row.ALT_lower_m + 100, row.ALT_upper_m - 100) if two else [np.nan] * 8
        sh3 = type_shares(r_m, Z["particle_type"][i], row.ALT_upper_m + 200, row.ALT_upper_m + 700)
        d = {k: st.get(k, np.nan) for k in ("layer1_delta_v", "layer2_delta_v", "free_delta_v", "layer1_R_att",
                                              "layer2_R_att", "layer1_delta_p", "layer2_delta_p")}
        for tag, sh in (("L1", sh1), ("L2", sh2), ("free", sh3)):
            for k, v in zip(TYPES, sh):
                d[f"{tag}_{k}"] = v
        out.append(d)
        if n % 10000 == 0:
            print(f"  layers {n}/{len(S)} ({time.time() - t0:.0f} s)", flush=True)
    S = pd.concat([S.reset_index(drop=True), pd.DataFrame(out)], axis=1)
    S["season"] = S.Time.dt.month.map(SEASON)
    S["month"] = S.Time.dt.strftime("%Y-%m")
    S.attrs["delta_mol"] = dmol
    S.to_csv(R / "mpl_layers_night.csv", index=False, encoding="utf-8-sig")

    # bin level: delta_v and R_att per MPL type (0.3-4 km, night, cross SNR >= 3)
    band = (r_m >= 300) & (r_m <= 4000)
    pt = Z["particle_type"][idx][:, band].ravel()
    dvb = Z["depol"][idx][:, band].ravel().astype(float)
    rab = Ratt[:, band].ravel()
    okb = (Z["crosspol_snr"][idx][:, band].ravel() >= 3) & np.isfinite(dvb) & np.isfinite(rab)
    mon = np.repeat(t[idx].month.to_numpy(), band.sum())
    rows = []
    for code, name in enumerate(TYPES):
        for seas in ("all", "cool-dry", "hot-burning", "wet"):
            m = okb & (pt == code) & (True if seas == "all" else np.isin(mon, [k for k, v in SEASON.items() if v == seas]))
            if m.sum() < 50:
                continue
            q = np.percentile(dvb[m], [10, 25, 50, 75, 90])
            qr = np.percentile(rab[m], [10, 50, 90])
            rows.append(dict(type=name, season=seas, bins=int(m.sum()), dv_p10=q[0], dv_p25=q[1], dv_p50=q[2], dv_p75=q[3],
                             dv_p90=q[4], Ratt_p10=qr[0], Ratt_p50=qr[1], Ratt_p90=qr[2]))
    TD = pd.DataFrame(rows)
    TD.to_csv(R / "mpl_type_delta.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(R / "mpl_type_bins_sample.npz", pt=pt[okb][::20], dv=dvb[okb][::20], ra=rab[okb][::20],
                        mon=mon[okb][::20])
    print(f"done in {time.time() - t0:.0f} s · delta_mol {dmol:.4f}")


if __name__ == "__main__":
    main()
