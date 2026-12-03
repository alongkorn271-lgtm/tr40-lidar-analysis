# CLAUDE.md — TR40 LiDAR Analysis Suite

Context for anyone (and any Claude) working on this repo. Read before changing code.
`README.md` has the science write-up + screenshots; this file is the dev map +
the hard-won gotchas. Detailed decision history lives in Claude **memory**
(`~/.claude/projects/.../memory/`), which loads automatically — check it too.

## What this is
Research-grade processing for the **TR40 elastic Mie LiDAR (532 nm)** at NARIT,
Chiang Mai. Turns raw photon-counting / analog `.dat` (and Licel binary, and
Mini-MPL `.nc`) into **NRB** (normalized relative backscatter), **ALT** (aerosol
layer top), **RTI** imagery, and **Fernald/Klett** retrievals (β_aer, α_aer, AOD).
Desktop (Tkinter) + Streamlit web, same engines.

Repo: https://github.com/alongkorn271-lgtm/tr40-lidar-analysis

## Run
```bash
pip install -r requirements.txt
python main_v2.py                   # desktop GUI (current; main.py is older)
streamlit run streamlit_app.py      # web (pages/ = Step 1–5 auto-nav)
```
Raw measurement data (`MPL data/`, `Licel_TCPIP_Python/`) is **gitignored** — it
is local input, not on GitHub. Copy it separately when moving machines.

## Pipeline (see README for the science)
Step 1 MPL rmin-rmax → Step 2 NRB Profile → Step 3 ALT Detection →
Step 4 RTI Visualizer → Step 5 Fernald. (The GUI sidebar groups these; Raw QC is
its own step — displayed step numbers ≠ internal ids, see memory.)

NRB chain (Step 2): raw analog+photon → dead-time correction → toggle fit + cosine
glue → −background → −afterpulse A(R) → ÷overlap O(R) → ×R² → ÷energy → ÷max → NRB.

## Code map
```
main_v2.py / main.py       desktop GUI (Tkinter)      streamlit_app.py + pages/  web
nrb_engine.py              NRB derivation (+ auto-detect .dat vs Licel vs .nc dispatch)
licel_binary_reader.py     decode raw Licel TR binary directly (dual-PMT)
mpl_reader.py              Mini-MPL .nc ingest (netCDF4)
overlap.py / overlap_function.py   overlap O(R);  afterpulse.py  afterpulse A(R)
depol_engine.py            depolarization (co/cross, δ)
pbl_engine.py              PBL/ALT edge detection (FFT low-pass + HWCT Haar); --two_layer adds ALT_lower_m /
                           ALT_upper_m (height-adaptive Haar) + per-layer delta_v / R_att / delta_p, and the S5 layer
                           names + PBL_m / RL_top_m by sun-based period (new columns; existing ones unchanged)
                           ALT_conf (good/uncertain/none, since 2026-12-02) + ALT_share_below / ALT_aerosol_above /
                           ALT_edge_margin: the engine judges its own upper top without the MPL (tools/alt_lab/alt_decide.py)
layer_classifier.py        cloud / layer classification
fernald_engine.py          Fernald/Klett inversion → β_aer, α_aer, AOD
aeronet_loader.py          AERONET AOD for constraint/validation
raw_quality_check.py / raw_quality_sheet.py   Raw QC step + workbook
experiment_log_sheet.py    DCT-04-Log report (Summary + per-file Log) Raw QC writes; keeps hand edits
env_log.py                 laser data log + all-sky status (laser-env-weather) matched per file → DCT-04-Log; sky logger (sky_log.bat)
day_folder.py              <root>/<YYYY-MM-DD>/{raw,mpl,out} layout Step 1 builds (copy; Move = MPL only, raw always copied; manifest)
auto_fetch.py              pull new TR40 raw (OneDrive share) + MPL .nc (public Drive) into the day folders
auto_pipeline.py           unattended run: fetch, then GUI steps per changed day/setting block (auto_run.bat)
auto_run_gui.py            AutoRunPage = main GUI sidebar page "Auto run" (AUTOMATION) + stand-alone window
                           (auto_run_gui.bat): pick days, run / preview, % + per-day status (--progress lines)
particle_type_gui.py       ParticleTypePage = sidebar Step 8 "Particle type": TR40 two-axis classes (NRB workbook
                           Aerosol_class, or typed on the fly for old workbooks) and Mini-MPL (two-axis / SigmaMPL
                           classes); render_png() makes Auto run's daily pictures; loads nothing at init.
                           Source "TR40 vs Mini-MPL (matched)" / render_compare_png(): MPL averaged in each TR40
                           window, same 30 m bins, same rules, agreement panel (% on aerosol bins only)
aerosol_typing.py          two-axis typing: δ_cal = K(z)·δ (3.36 far field, vs Mini-MPL), R_att, δp, classes 0–6 (spherical /
                           mixed edge δp 0.10 since 2026-12-01, was 0.08; R_att kept over Fernald R, typing_fernald_r.py); the Depol
                           step writes Depol_delta_v_cal / R_att / Depol_delta_p / Aerosol_class (appended sheets)
validation_engine.py       cross-checks;  calc_theory.py  Rayleigh/molecular theory
bao_theme.py / gui_theme.py / modern_theme.py   UI themes
docs/                      analog range & HV, depol calibration, Licel stderr notes; auto_run_guide.md (Thai how-to)
tools/alt_lab/             offline ALT/PBL test bench vs Mini-MPL PBL (cache from the team folder, gitignored;
                           README has the Nov 2026 results: height-adaptive Haar window is the current best)
```

## Critical gotchas (do NOT relearn the hard way — from memory)
- **Licel bin shift is firmware-applied** — do NOT re-shift analog before glue
  (shift 0 always gave best r² across 33 files).
- **MPL `.nc` → read with `netCDF4`, never xarray** (xarray was ~580× slower).
  MPL `lidar_ratio` is a fixed 30 sr.
- **Fernald S_a is the measured lidar ratio, well-mixed cases** (since 2026-12-01): Mini-MPL + AERONET, Fernald
  from 5 km (tools/alt_lab/mpl_lidar_ratio.py), 13–17 h local only (tools/alt_lab/sa_well_mixed.py): Jan 65,
  Feb 71, Mar 61, Nov 2026 62 sr, other months 66 (`fernald_engine.lidar_ratio_for_month`; GUI default, Auto
  run `fernald_lidar_ratio: "monthly"`). All-day medians (75–82 sr) are pulled up by the mornings: haze
  trapped below the first lidar bin is seen by AERONET, not by the lidar (the solved S_a goes 87–107 →
  ~80 → 55–77 → 67–94 sr from morning to evening, in every month and AOD level; Ångström steady 1.6–1.7).
  The old δ-band S_a(R) (55/60/65/48 sr) read the uncalibrated δ_v and is off by default. The wet season
  (May–Oct) is not measured yet. A new month: download its AERONET L1.5 (the user OK'd downloads as needed,
  2026-12-01), `build_mpl_cache.py <YYYYMM> --src <root>/<Month-YYYY>`, `mpl_lidar_ratio.py --aeronet <file>
  --months <YYYYMM> --tag <YYYYMM>`, then `sa_well_mixed.py`. The TR40 reads ~1.35× the Mini-MPL at the
  same S_a (open; same factor as R_SCALE_TR40 0.73; tools/alt_lab/afternoon_aod.py).
- **Fernald screens profiles** (since 2026-12-01; `fernald_engine.GAP_FILL_MAX_M`, `ALPHA_CLOUD_PER_M`): a cloud
  below R_ref (layer_classifier jump test, or extinction ≥ 2 km⁻¹ after the inversion) or a signal gap
  > 150 m leaves the profile out (AOD NaN, sheet `Fernald_status`); shorter gaps are filled. Before, a
  single noise bin near 4.5 km gave AOD 0 and clouds gave AOD up to 3.2 (Nov 2026: 486 of 634 kept,
  0 % fake zeros, max 0.43; against AERONET r 0.12 → 0.33, TR40/AERONET 1.09).
- **MPL depol = our δ: compare directly, do NOT convert** (corrected 2026-09-16, memory
  `mpl_depol_definition`). The MPL alternates linear/circular beams, so SigmaMPL's
  cross/(cross+co) (manual §4.14.1) IS the volume linear ratio δ_V, the same quantity as our cross/co.
  SigmaMPL writes depol = 1e-7 where co or cross is below its Depolarization Noise Ratio (manual
  p. 25): a fill value, not a measurement. Drop ≤ 1e-6 (30–49 % of daytime BL bins).
  `particle_type` is a δ_v threshold set in the MPL PC's PC.txt, not given in the manual.
- **UI labels are ∥/⊥**, but sheet names / columns / filenames / variables stay
  `co`/`cross`. Keep that split.
- **Profiles start at 150 m** (overlap O≈0.99 at 149 m). **Near-range artefact diagnosed** (2026-11-30,
  tools/alt_lab/nearfield_check.py, 87 Nov night profiles vs the Mini-MPL): the near-field pulse (∥ analog at
  the 500 mV rail to ~116 m) makes the ∥ channel undershoot at 150–250 m (0.68× at 180 m) and leaves an
  additive tail in ⊥ (1.6× at 150–300 m, gone by ~800 m), so the raw δ reads up to 2.3× high near the
  ground. The typing corrects it (aerosol_typing: K(z), the ∥ shape table, R scale). Raw-level fix for
  the ⊥ tail: `file excel and pdf/afterpulse/NearFieldTail-perp-2026-11/` (A(R) in MHz, 1143 at 150 m →
  0 at 761 m; tools/alt_lab/perp_tail_AR.py; leave-one-night-out ⊥ shape 0.99–1.03). Loaded as the ⊥
  afterpulse file it fixes NRB_cross / δ in every sheet, and the typing then switches to the tail-free
  K(z) table (Parameters perp_tail_removed). The ∥ undershoot is not additive and is not fixed at raw level.
- **Glue slope is an instrument constant** (~86 ∥ / ~95 ⊥); use robust median +
  night-gain pass. δ reads low = calibration, not a bug: against the co-located Mini-MPL
  K = δ_MPL/δ_TR40 = 3.36 above 900 m (1.41 at 180 m, see the near-range note; Nov 2026 nights,
  night-to-night CV 15 %; tools/alt_lab/delta_cal.py + nearfield_check.py). Re-measure after the 0.2 nm filter.
- **0.2 nm filter from 2026-12-01 18:30** (Alluxa 532.2-0.2 OD6: CWL 532.2 nm at 0°, FWHM 0.2 nm; the laser line sits near its blue edge) (`experiment_log_sheet.HARDWARE_CHANGES` starts a new setting block there, so
  1 Dec runs as -block1 / -block2). Background by day 98 → 22 MHz (∥), night ~0. The depol C fell 2.7 → 1.65 at once
  (narrow filter: less rotational Raman), so δ_v reads ~1.6× higher and K = 3.36 / K(z) / R_SCALE_TR40 are pre-filter
  values: post-filter typing is provisional until re-measured (tools/alt_lab/filter_background.py, filter_check.py).
  The filter sits where the 1 nm one was (ahead of the beamsplitter, both channels). δ_mol follows the filter by date
  (`depol_engine.receiver_filter_at`: 0.0042 before, 0.0036 after; Depol page default "Auto by date"); add a future
  filter to `RECEIVER_FILTERS` and `HARDWARE_CHANGES` together.
  Re-measure everything at once with `tools/alt_lab/post_filter_recal.py` (`--sa` for the month's S_a): it writes
  `results/recal_post_filter/summary.md` with current vs proposed values and changes no code.
- **Dead-time τ = 4.9 ns, both PMTs** (re-measured 2026-12-02 on 8–10 nights, tools/alt_lab/deadtime_check.py: ∥ 4.88,
  ⊥ 4.92; was 4.7 / 5.0 from four Sep nights); the filter does not change it. stderr propagates through dead-time as
  σ/(1−Nτ)² (Licel §9.3).
- **The laser fires at 20 Hz** although the header's laser-frequency field says 0010
  (2401 shots take 120 s). MPL `.nc` names are UTC → local = +7 h, so one UTC folder
  splits over two day folders.
- **SNR gate** (Step 2/3) masks low-SNR bins + normalises within the SNR-trusted
  lower troposphere; default OFF (daytime NRB path defaults ON — check the file).
- New 2-PMT `.dat` carries ∥ (cols A–D) + ⊥ (E–H) in one file → reader `channel`
  param + depol `dual_channel_file` mode.
  `resolve_co_cross_pairs` finds no pairs in one folder of 2-PMT files. Since 2026-11-30 the Depol page
  builds O(R) and A(R) on the first raw file's range axis instead. Before that, every 2-PMT run
  (Auto run included) silently skipped the overlap division and the afterpulse subtraction.
- Independent pipeline tracks get their **own GUI step**, not sub-cards (user pref).
- **Automation**: the share links live only in `auto_config.local.json` (gitignored) — never
  put them in code or commit them. Results go straight into the team's synced OneDrive folder
  (`root`, by month: `<Month-YYYY>/<YYYY-MM-DD>/{mpl,out,pic,raw}`); the run's own records
  (ledger, state, logs, block copies) stay in the gitignored `_auto/` (`state_dir`). The TR40's raw
  files are **never moved or deleted** (user, 2026-11-17): files dropped flat into a month folder
  (`intake`) and files in the raw inbox (`<root>/Raw data`, config `raw_inbox`, `intake_inbox`) are
  COPIED into `<day>/raw`, and Step 1's "Move" applies to Mini-MPL only; a day re-runs
  whenever its raw/mpl file set changes, and only after it has ended (local midnight). Mini-MPL .nc is
  fetched for EVERY day into the normal `<month>/<day>/mpl` folder (code default since 2026-12-01: the data
  team wants every day's .nc, no results; `mpl_all_days: false` = TR40 days only); MPL-only days are
  fetched, not run. `skip_days` = never fetched or run; `test_days` (25–27 Nov
  afterpulse test) = no TR40 fetch, no run, Mini-MPL fetched.
  Step 3 subtracts the A(R) CSVs named in config `afterpulse` (`par`/`perp`; a relative path is taken
  from the repo). Since 2026-11-30 these are the 25–27 Nov 2026 roof-closed test files, kept in the repo
  at `file excel and pdf/afterpulse/AfterpulseTest-2026-11-25_27/` (scripts in `tools/afterpulse/`).
  They are ≈ 0, so every NRB term is present, but they are not a real afterpulse calibration (the test
  flash was ~10⁵–10⁶× smaller than the near field).
- **Source data is read-only for ad-hoc work** (user, 2026-11-30): analysis files, ports and
  calibration files go in this repo. Never write them into the team drive or the synced Teams/OneDrive
  MPL folder (`OneDrive - NARIT\NARIT-CASR - Level_1`). Auto run's designed outputs to `root` are
  the exception.
  The pipeline drives the GUI pages headless (one process per step group); a page change that
  breaks `auto_pipeline.worker` breaks the run.

## Conventions
- Money/units aside, this is scientific code — preserve physical correctness and
  keep the Excel workbook column meanings stable (downstream reads them).
- Commit only when asked; branch off `main`; don't push without being asked.
- Large raw data stays out of git (already gitignored).
