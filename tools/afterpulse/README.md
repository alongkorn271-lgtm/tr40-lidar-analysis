# afterpulse — the 25–27 Nov 2026 roof-closed test

These scripts built the A(R) files in `file excel and pdf/afterpulse/AfterpulseTest-2026-11-25_27/`. Auto run subtracts those files in Step 3 (config `"afterpulse"`, paths relative to the repo).

| Script | What it does |
|---|---|
| `ap_features2.py` | Per-file features of the test files and the 23–25 Nov normal runs, with the 1024-bin Licel pretrigger. Writes `ap_features2.csv` (kept here) and `signals.npz`. |
| `ap_make_AR.py` | Shot-weighted mean A(R) per channel over the roof-closed night files. Same recipe as `afterpulse.compute_afterpulse_from_dat`: dead time τ 4.8 ns, then minus the trimmed pretrigger mean. Writes the CSVs + workbook to `--out` (default `AR_out/`). |
| `ap_limit.py` | 2σ upper limit on afterpulse per flash photo-electron, scaled to the normal near-field flash. |

The raw files are read from the config's `raw_inbox`, read-only. Nothing is written outside this folder unless you pass `--out`.

Result: A(R) ≈ 0. The detectors see almost no laser flash (∥ 0.017 / ⊥ 0.033 pe/shot), so this is an electronic/dark baseline, not a real afterpulse calibration.
