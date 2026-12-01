# alt_lab — offline test bench for the MPL-free ALT/PBL detection

Re-runs the ALT edge detection on every cached profile with different settings and scores each
setting against the Mini-MPL PBL. It uses the repo's own `pbl_engine` / `layer_classifier`
functions. Nothing here changes the pipeline: `pbl_engine.py` is still the reference, and a setting
found here has to be ported there (as an option first) before the GUI or the Auto run use it.

## Data
| Step | Script | Writes |
|---|---|---|
| 1 | `build_cache.py [days…] [--force]` | `cache/<day>.npz` with the ALT input NRB (∥), the SNR and the times, plus `cache/<day>_alt.csv` and `<day>_mpl.csv` (PBL + cloud base), read from the team folder's `ALT-`, `NRB-` and `MPL-<day>.xlsx` |
| 2 | `build_pol_cache.py [--force]` | `cache_pol/<day>_pol.npz`: NRB ∥/⊥, SNR ∥/⊥ and δ up to 6 km (for `pol_lab*.py`) |

The team folder comes from `auto_config.local.json` (`root`), and the reads are read-only.
`cache/`, `cache_pol/` and `results/` are gitignored. Rebuild them on another machine.

**Usable MPL reference** (all scores):
- no MPL cloud below 3 km,
- MPL PBL spread ≤ 500 m over [t−10, t+5] min,
- 300 ≤ MPL PBL ≤ 3700 m. The MPL piles up at its 4 km search limit, mostly at night.

Settings are chosen on 1–14 Nov and checked on 16–23 Nov.

## Scripts
| Script | What it tests |
|---|---|
| `alt_lab.py` | Harness: `load()`, `search_window()` (SNR ≥ 3 cap + cloud cap), `haar()`, `run(cfg)` with the rules strongest / continuity / highest / …, and `score()`. It also runs a grid over fc, Haar half-window, multilayer limit and rule. |
| `adapt_lab.py` | Height-adaptive Haar: half-window = clip(k·h, a_min, a_max), optional 250 m refinement. Defines `PROPOSED`. |
| `par_lab3.py` | Fixed ∥ windows, heavier smoothing (fc down to 0.0015, Haar up to 1000 m). |
| `pol_lab.py`, `pol_lab2.py` | ⊥ alone, δ, joint ∥ + ⊥ Haar, and ∥ edges confirmed by ⊥. |
| `shallow_check.py` | Whether a window still finds layers below ~1 km. |
| `two_top.py` | Lower top (first strong edge, 250 m) and upper top (adaptive), plus the δ_v of each layer by time of day. |
| `build_fern_cache.py`, `delta_p.py` | Fernald β_aer cache, then δ_p of each layer from the Fernald R and from the NRB-only R_att, under two calibration scenarios. |
| `two_layer_show.py` | Figures: how often two layers show up (per day and hour), an RTI with both tops, and single profiles. |
| `s5_labels.py` | Roadmap S5: sun-based periods, the two-layer continuity rule, layer names and `PBL_m` / `RL_top_m`. It runs the rules from `pbl_engine`, scores them against the MPL by period, checks δ_p, and draws an RTI. |
| `team_pblh.py` | Python port of the team's MATLAB PBLH Level-2 method ("Macatangay et al., 2025") on Mini-MPL copol NRB: a temperature-driven 0.5–2.5 km ceiling, Haar 240 m, a 3-h mean. Checked against their April 2026 `.mat` + CSV (identical up to rounding ties). `--month YYYYMM` runs a month from the synced source folder, read-only. |
| `ripple_check.py` | Integer-bin vs continuous adaptive window, and the cap. It finds the pile-up of upper tops just below 2 × cap (see the warning below). |
| `mpl_s5.py` | S5 on the Mini-MPL co-pol NRB next to the MPL `pbls` and the team PBLH. `april` uses the team's 1–17 Apr 2026 `.mat`; months will come from `cache_mpl/`. |
| `build_mpl_cache.py` | S6 step 1: inventory of the synced MPL year, plus a cache per month in `cache_mpl/` (read-only on the source). |
| `mpl_tune.py` | S6 step 3: upper-top window variants on the MPL year against the usable MPL pbls (results/mpl_tune.csv). |
| `mpl_layers.py`, `mpl_layers_report.py` | S6 step 4: per-layer δ_v / R_att / δ_p and MPL particle-type shares, MPL nights. Also what each SigmaMPL class means in δ_v × R_att. |
| `mpl_lidar_ratio.py` | S6 step 5: column lidar ratio from MPL + AERONET AOD (Jan–May 2026), Fernald from 5 km. |
| `mpl_type_rti.py` | Particle-type RTI prototype (became `particle_type_gui.py`, GUI Step 8). |
| `engine_check.py` | Runs `pbl_engine.py --two_layer` on chosen days and checks that its tops, layer δ and S5 columns match the bench. |
| `alt_lab_days.py`, `alt_lab_inspect.py` | Per-day day/night bias, and the candidate edges on chosen nights. |
| `plot_alt_proposal.py`, `rti_check.py` | Figures: now vs proposed against MPL, and an RTI with the ALTs on top for checking by eye. |
| `collect_pbl.py`, `plot_pbl.py` | Month plot of MPL PBL against our reported (MPL-guided) and unguided ALT. |
| `type_top.py` | Aerosol top from the typing instead of the Haar edge: R_att threshold (ground-attached / highest run), the class map (aerosol share), and a hybrid (upper top replaced by the threshold top when > 500 m higher). Reads the re-run Nov workbooks (R_att, Aerosol_class, ALT two-layer columns). Result below. |
| `pol_lab3.py` | Re-test of ⊥ / δ / ∥ confirmed by ⊥ / joint ∥+⊥ (adaptive window) on the data before (`cache_pol/pretail/`) and after the ⊥ near-field tail A(R) (`cache_pol/`, rebuilt from the re-run). Result below. |
| `afternoon_aod.py` | Why the TR40 Fernald AOD reads high against AERONET in the afternoon: TR40 vs the co-located Mini-MPL at the same S_a and range, per layer and hour, and both against AERONET. Result below. |
| `sa_well_mixed.py` | Column lidar ratio from well-mixed cases only (13–17 h): the near-ground signal ratio, PBL and hour-of-day subsets per month, from the mpl_lidar_ratio results. Result below. |
| `typing_fernald_r.py` | Typing with the Fernald backscatter ratio as the amount axis instead of R_att: TR40 vs Mini-MPL class agreement for R_att ×0.73 / Fernald R / Fernald R + LOO scale. Result below. |
| `typing_vs_aeronet.py` | Typing against AERONET (independent): column S_a and δ_p from the almucantar inversions, sphericity, fine-mode fraction (SDA) vs our δ_p and the daily mixed + dust share. Result below. |
| `dp_threshold.py` | Where to put the spherical / mixed δ_p edge (0.06–0.15): TR40 vs MPL agreement, mixed + dust share, MPL daily share against AERONET. Result below. |

## Results so far (Nov 2026, median |ALT − MPL PBL|, 1–14 → 16–23 Nov)
| Setting | Score | Notes |
|---|---|---|
| Now: strongest edge, fc 0.015, Haar 250 m, 0–4 km | 187 → 441 m | |
| Highest edge ≥ 70 % of strongest, fc 0.010, Haar 250 m | 164 → 288 m | Reports layers below 800 m in 11 % of answers |
| ⊥ / δ / joint ∥+⊥ | ≥ 190 → ≥ 496 m | ⊥ by day is trusted only to ~1.6 km. The existing `ALT_depol_m` is stuck at 401 m |
| Fixed Haar 1000 m | 73 → 129 m | Blind below ~1.15 km (the full window must fit), so no shallow layers at all |
| **Adaptive** k 0.5, a_min 100, cap 750 m, fc 0.005, highest | **108 → 156 m** | Answers 97 %, reports shallow layers in 6 %, jump 98 m. Sensitive to the cap (1000 m gives 192 m) |

**Shallow check** (MPL < 1.1 km, 27 profiles):

| Setting | Median \|Δ\| | Bias |
|---|---|---|
| Adaptive | 82 m | −33 m |
| Fixed 250 m | 153 m | −110 m |
| Fixed 1000 m | 273 m | +273 m |

The adaptive window's weak spot is a growing morning layer under a deeper residual layer (2 Nov 10:30–11:30). There it takes the residual-layer top (2.5 km) where the MPL and the 250 m window say 0.55–0.6 km.

**Two tops** (`two_top.py`): about 50 % of profiles have two layers (tops > 300 m apart) at every hour.
- The MPL PBL is closer to the upper top in 68 % of morning cases and 88–92 % otherwise.
- δ_v of the lower layer is 1.3–1.4× that of the upper layer, a > 2σ difference in 89–100 % of profiles.
- δ_v mixes aerosol amount with particle type, so δ_p is needed before naming layers (roadmap S3).
- Plan: `docs/pbl_layer_roadmap.md`.

**Open question:** which top to report. On two-layer evenings (16 and 22 Nov, aerosol, not cloud), the 250 m window picks the lower top (~1 km), while the MPL and the wide/adaptive windows pick the upper top (1.7–2.2 km).

**S5 layer names** (`s5_labels.py`; rules live in `pbl_engine`):
- The continuity rule cuts state flips between neighbouring profiles from 28 % to 9 %. The two-layer share goes from 50 % to 43 %.
- At night and in the morning the MPL PBL is the residual-layer top:
  - `RL_top_m` is within 115 m / 80 m of it (median).
  - The lower-layer `PBL_m` is 745 / 805 m away.
- In the afternoon `PBL_m` = the upper top, 123 m from the MPL, as before.
- δ_p backs the split, although it is not used in the rules:
  - With a residual layer on top, layer 1 − layer 2 = +0.0041.
  - In the afternoon mixed layer it is +0.0021 (p < 1e-7).
- Detached ('elevated') layers: only ~4 % of profiles. δ_p does not set them apart (n = 13).
- Which night definition is right needs an independent reference. Radiosonde 48327, if it launches at 00 and 12 UTC (07:00 and 19:00 local; to be checked), samples exactly that night period (roadmap S8).

**Adaptive-window artefact, fixed 2026-11-30.** `pbl_engine` and `adapt_lab` (`WINDOW = "continuous"`) now use a fractional half-window, cap 750 m.
- TR40 Nov: the 1.5 km pile-up went from 92 to 39 answers.
- Upper top vs MPL: 112 / 179 m.
- Two layers: 44 % per profile, 37 % with continuity.
- engine_check: 100 %.
- The old integer-window outputs are kept as `results/*_integer_window.csv`.

The original finding:
- The cause: the half-window is rounded to whole bins, so the window grows one bin every 2·dr and W(h) gets a saw-tooth. False minima appear on flat stretches up to where the window hits its cap, at 0.5·h = 750 m, i.e. h = 1.5 km.
- The "highest strong edge" rule then piles up there:
  - TR40 Nov: 76 of 550 upper tops at 1,495 m.
  - MPL Apr 2026: 1,482 of 4,386 at 1,470 m.
- What is affected: every upper-top number above (S1 108 → 156 m, the two-top / S5 upper, RL_top, afternoon PBL_m). The lower top uses a fixed 250 m window and is fine.
- A continuous (fractional-bin) window:
  - cap 750 m: 112 / 179 m;
  - cap 1,000 m: 121 / 138 m.
  - It still piles up ~6 % at the cap corner.
- Retune with the full MPL year before porting a fix to `pbl_engine`.

## Aerosol top from the typing (`type_top.py`, 2026-12-01)
Re-run November workbooks (⊥ tail A(R), K(z), R_att on the Mini-MPL scale), usable MPL reference 130 / 121
profiles. Median |Δ| tune → check, check bias:

| Method | Score | Bias | Notes |
|---|---|---|---|
| Gradient upper top (engine now) | 112 → 179 m | −111 m | answers 100 % |
| Hybrid upper / R ≥ 2.0 highest | 112 → 179 m | −108 m | almost never switches |
| R ≥ 2.0, ground-attached | 59 → 180 m | −143 m | answers only 60 %, night 505 m |
| R ≥ 1.5, ground-attached | 369 → 214 m | +37 m | the best threshold differs between the two halves |
| Class map (aerosol share ≥ 0.5) | ~1,000 → 460 m | +318…+417 m | the R 1.3 edge sits above the MPL top (aerosol tail) |
| R ≥ 1.3 / 1.2 / 1.1 | ≥ 1,059 → ≥ 487 m | +455…+1,030 m | |

- The typing does not locate the top better than the Haar edge. Thresholds depend on the absolute R_att scale,
  which moves from night to night (reference window, scale 0.58–0.80 per night), so the best threshold is not
  stable. Use the typing to label the layers (S5, per-layer δ_p), not to find them.
- MPL tops above 2.5 km: 15 % of all MPL values, but 5 % is the MPL search limit (≥ 3.7 km) and only 7
  usable profiles sit at 2.5–3.7 km. In 5 of them the TR40 R_att falls smoothly 2.5 → 1.6 → 1.2 and is
  1.07–1.20 at the MPL height (a faint tail, no edge); the other 2 are a cloud (window capped at 2.8 km) and
  a low-signal profile. No threshold catches them without putting every other top ~1 km too high.

## ⊥ / δ after the ⊥ near-field tail fix (`pol_lab3.py`, 2026-12-01)
Same profiles and reference, adaptive window (k 0.5, a_min 100, cap 750 m, fc 0.005, highest edge ml 0.7).
Median |Δ| tune → check, before → after the tail A(R):

| Method | Before | After |
|---|---|---|
| ∥ adaptive upper (engine) | 112 → 179 m | 112 → 179 m (∥ unchanged) |
| ⊥ adaptive | 204 → 432 m | 157 → 307 m |
| ⊥ fixed 400 m | 242 → 496 m | 209 → 419 m |
| δ adaptive from 500 m | 250 → 599 m | 186 → 565 m |
| ∥ confirmed by ⊥ (±200 m) | 119 → 207 m | 119 → 182 m |
| ∥ + ⊥ joint | 149 → 284 m | 134 → 243 m |
| `ALT_depol_m` (workbook) | 1,038 → 1,308 m | 258 → 619 m (also the `--depol_alt_rmin` 450 m change) |

- The tail fix makes ⊥ about 30 % better and lifts the ∥/⊥ edge agreement from 421 to 448 of 550 profiles,
  but nothing beats ∥ alone. "∥ confirmed by ⊥" ties with it (182 vs 179 m).
- Unchanged limits: the ⊥ SNR ≥ 3 top by day is still ~1.6 km (night 5.5 km), and δ steps only
  0.0093 → 0.0078 across the MPL top.
- Keep ∥ for detection. ⊥ stays a confirm flag and a typing input.

## Afternoon AOD excess against AERONET (`afternoon_aod.py`, 2026-12-01)
November 2026, Fernald at 75 sr, 150 m–5 km, TR40 "ok" profiles. The MPL is averaged over ±10 min with
the same gap rule. Median ratios:

| Local time | TR40/AERONET | MPL/AERONET | TR40/MPL | MPL+AERONET solved S_a |
|---|---|---|---|---|
| 7–10 h | 0.79 | 0.64 | 1.34 | 87 sr |
| 10–14 h | 0.93 | 0.78 | 1.13 | 80 sr |
| 14–18 h | 1.64 | 1.17 | 1.37 | 61 sr |

- Most of the swing is shared with the MPL, so it is not a TR40 fault. The Ångström exponent stays at
  1.65–1.71 all day (same aerosol type), but the solved S_a follows the near-ground share of the signal
  (120–250 m / 0.5–1 km, Spearman 0.51; PBL < 1 km → 89 sr, 1–2 km → 67 sr). In the morning, dense haze
  sits below the first lidar bin (TR40 150 m, MPL 120 m): AERONET sees it, the lidars do not. In the
  afternoon it is mixed up into view. The monthly 75 sr is therefore pulled up by the morning cases. The
  well-mixed value (~61–67 sr) is closer to the true column S_a.
- On top of that, the TR40 reads ~1.35× the MPL at the same S_a at every hour (the same factor as the
  typing's R_SCALE_TR40 0.73). That is a TR40 aerosol-scale question still open: reference window,
  background, glue.
- Not daytime noise: the TR40/MPL excess is smallest at midday (1.13), when the solar background is
  highest. The 0.2 nm filter (from 2026-12-01 18:30) should cut noise but is not expected to remove this.

## Lidar ratio from well-mixed cases (`sa_well_mixed.py`, 2026-12-01)
Median S_a (sr) by local time. The pattern holds in every month and at every AOD level, while the
Ångström exponent stays at 1.6–1.7:

| Month | 7–10 h | 10–13 h | 13–17 h | 17–19 h |
|---|---|---|---|---|
| Jan 2026 | 107 | 84 | **65** | 85 |
| Feb 2026 | 97 | 77 | **71** | 94 |
| Mar 2026 | 93 | 49 | **61** | 76 |
| Nov 2026 | 87 | 85 | **62** | — |

- The solved S_a follows the stable surface layer (night → morning → convective afternoon → evening), not
  the aerosol. Haze below the first lidar bin (120 m) is seen by AERONET only.
- The near-ground ratio of 120–250 m to 250–500 m and the MPL PBL height barely separate the cases (S_a 75–78
  against 79 for all). Only the convective afternoon does.
- `fernald_engine.SA_MEASURED_BY_MONTH` therefore takes the 13–17 h medians: Jan 65, Feb 71, Mar 61,
  Nov 62, default 66 (was 77 / 80 / 82 / 75).
- TR40 Nov at 62 sr against AERONET (±15 min, daytime): 0.94 (0.78 at 7–10 h, 0.81 at 10–13 h, 1.36 at
  13–17 h), |Δ| 0.049. The afternoon 1.36 is the TR40/MPL scale that is still open.

## Typing amount axis and AERONET as the type reference (`typing_fernald_r.py`, `typing_vs_aeronet.py`, 2026-12-01)
Same class, TR40 vs MPL, Nov 2026 nights, 100-m layers, 1,428 pairs:

| Amount axis | All | 200–500 m | 0.5–1 km | 1–2.5 km |
|---|---|---|---|---|
| **R_att ×0.73 (current)** | **83 %** | 58 % | 84 % | 88 % |
| Fernald R | 61 % | 61 % | 57 % | 62 % |
| Fernald R + TR40 scale (LOO) | 66 % | 65 % | 61 % | 68 % |

- The Fernald R is ~1/1.39 of R_att. Many layers move to R < 1.3 or δ_p ≥ 0.08, so "mixed" rises from 10–14 % to
  22–42 %. The class edges were set with R_att, so the typing keeps R_att.

AERONET Nov 2026 (almucantar L1.5, 85 retrievals on 18 days; SDA 423 on 11 days):
- Column S_a(532) is 66 sr (IQR 59–74). This independently confirms the well-mixed 62–66 sr.
- δ_p(532) is 0.008 (spheroid model; it reads low for fine particles). Sphericity is 93 %, coarse share of
  AOD(440) 7 %, fine-mode fraction 0.78, SSA(440) 0.89: fine, spherical, absorbing aerosol (smoke / urban haze).
- Our layer δ_p at night: TR40 0.067, MPL 0.062. "Mixed + dust" is 16 % (TR40) / 12 % (MPL) with R_att, but
  22 % / 42 % with Fernald R. AERONET's small coarse share supports the R_att version.
- Per day (9–17 h, 0.5–2.5 km): the TR40 daytime mixed + dust share jumps between 2 and 100 % and does not track
  AERONET (Spearman with FMF / sphericity / coarse share +0.05 / +0.08 / +0.06). The MPL does track it (−0.52
  with FMF, 8 days). TR40 daytime typing is noise-limited (⊥ SNR to ~1.6 km). Re-test it with the 0.2 nm filter.

## Spherical / mixed δ_p edge (`dp_threshold.py`, 2026-12-01)
Nov 2026 nights, R_att typing, TR40 vs MPL same class on aerosol layers. Layer δ_p p25 / p50 / p75 / p90:
TR40 0.058 / 0.067 / 0.076 / 0.085, MPL 0.053 / 0.062 / 0.071 / 0.082.

| Edge | Same class (aerosol layers) | 200–500 m / 0.5–1 km / 1–2.5 km | Mixed + dust TR40 / MPL | MPL daily vs AERONET FMF |
|---|---|---|---|---|
| 0.06 | 68 % | 80 / 79 / 62 % | 71 / 56 % | +0.74 (wrong sign) |
| **0.08 (now)** | 81 % | 58 / 84 / 86 % | 16 / 12 % | −0.52 |
| **0.10** | 92 % | 81 / 97 / 93 % | 1 / 1 % | −0.57 |
| 0.12–0.15 | 95 % | 92–95 / 97 / 94 % | 0 % | −0.36…−0.46 |

- The 0.08 edge sits just above the haze median, so a ±15 % K (night-to-night CV) moves many layers across
  it. 0.10 is ~2σ above, is still a literature edge (smoke ≤ 0.08–0.10, polluted dust 0.10–0.25), and
  keeps the daily signal against AERONET. Above 0.12 the "mixed" class empties. The decision is open.
- Matched daily pictures (particle_type_gui, all hours, 30 m bins, aerosol bins): 24 Nov 28 → 38 %,
  20 Nov 32 → 45 % same class going 0.08 → 0.10. These scores are lower than the night ones because of daytime
  noise and, on 24 Nov 02–09 h, the MPL reading "clean" under its pbls at 3–4 km. Its 4.5–5.5 km R_att reference
  is probably not clean there.
