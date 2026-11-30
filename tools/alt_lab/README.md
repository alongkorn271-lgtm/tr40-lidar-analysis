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
