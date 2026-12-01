# Near-field tail A(R), TR40 perpendicular channel (Nov 2026)

`AfterpulseA_R-perp-nearfieldtail-2026-11.csv`: columns `range_m`, `afterpulse_MHz`, on the 3.75 m TR40 grid. Load it as the perpendicular afterpulse file: GUI Depolarization page → Afterpulse ⊥, or Auto run config `afterpulse.perp`.

**What it is.** The near-field pulse (the parallel analog at the 500 mV rail up to ~116 m) leaves an additive tail in the perpendicular signal. Against the co-located Mini-MPL the perpendicular NRB reads 1.6× its shape at 150–300 m, fading by ~800 m. The raw δ read up to 2.3× high near the ground because of this tail together with the parallel undershoot. See `tools/alt_lab/nearfield_check.py`.

**How it was made** (`tools/alt_lab/perp_tail_AR.py`): 88 night profiles over 15 nights (1–23 Nov 2026), each matched to the MPL within ±15 min, with no MPL cloud below 4 km. At each MPL bin the perpendicular excess is excess = TR40 − a·MPL⊥, where MPL⊥ = δ_v·copol and a is the 600–1200 m ratio. It is converted to MHz with f = NRB/((glued − bg)·R²) = 1/E, and the median is taken over profiles. Smoothing: 3-bin running median, log-interpolated over 210-720 m; below that the measured e-folding 127 m continues (constant under 150 m); above, e-folding 97 m. Above 761 m it is zero.

Values: A(200 m) ≈ 771 MHz, A(300 m) ≈ 345 MHz, A(500 m) ≈ 59 MHz (glued, photon-equivalent).

**Check (leave-one-night-out)**: each night is corrected with the A(R) of the other nights.

| height (m) | ⊥ shape before | after (LONO) | K before | K after (LONO) |
|---|---|---|---|---|
| 150–210 | 1.69 | 1.03 | 1.49 | 2.39 |
| 210–270 | 1.64 | 1.00 | 1.97 | 3.23 |
| 270–330 | 1.56 | 0.99 | 2.35 | 3.60 |
| 330–390 | 1.44 | 0.99 | 2.62 | 3.81 |
| 390–450 | 1.35 | 0.99 | 2.84 | 3.84 |
| 450–540 | 1.25 | 0.99 | 3.04 | 3.91 |
| 540–660 | 1.13 | 1.00 | 3.17 | 3.68 |
| 660–780 | 1.05 | 0.99 | 3.29 | 3.50 |
| 780–900 | 1.01 | 0.99 | 3.38 | 3.44 |
| 900–1200 | 0.96 | 0.96 | 3.43 | 3.45 |
| 1200–1500 | 0.92 | 0.91 | 3.46 | 3.47 |

**Limits.**
- The tail scales with the near-field pulse. Night to night it varies about 25–55 %, so single nights keep a residual.
- It is valid for the current receiver and HV only. Re-derive it after any change, e.g. the 0.2 nm filter.
- The parallel undershoot is not additive, so the parallel channel gets no A(R).
- When this file is used, aerosol_typing switches to the tail-free K(z) table.
