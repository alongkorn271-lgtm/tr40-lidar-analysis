from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# -----------------------------------------------------------------------------
# Core helpers
# -----------------------------------------------------------------------------

try:                                   # the measured overlap function O(r)
    from overlap_function import DEFAULT_MIN_RANGE_M as _FULL_OVERLAP_M
except Exception:                       # keep the engine importable on its own
    _FULL_OVERLAP_M = 150.0

#: Below full overlap the telescope sees only part of the beam, so the profile
#: there is not a measurement of the atmosphere. Every product starts here.
#: 150 m is where the geometric overlap reaches 0.99 for the NARIT TR40
#: (f 2032 mm, 8 mm field stop, 1.5 mrad beam, axes 156 mm apart), confirmed
#: against the Mini-MPL - see overlap_function.py.
DEFAULT_MIN_RANGE_M = float(_FULL_OVERLAP_M)


def cosine_taper_weight(r: np.ndarray, r1: float, r2: float) -> np.ndarray:
    r = np.asarray(r, float)
    w = np.zeros_like(r, dtype=float)
    w[r >= r2] = 1.0
    mid = (r > r1) & (r < r2)
    if r2 <= r1:
        w[r >= r1] = 1.0
        return w
    w[mid] = 0.5 * (1.0 - np.cos(np.pi * (r[mid] - r1) / (r2 - r1)))
    return w


# Photon-counting dead time of the TR40 (non-paralyzable, S = N/(1 - N*tau),
# Licel manual §9.7.3). Measured 2026-09-15 from simultaneous analog + photon on
# four nights (C01 3.75 m and C02 30 m, both PMTs): with the analog as the linear
# reference, tau = 1/N - 1/S is 4.5-5.0 ns and flat across 20-150 MHz; the
# dead-time-corrected photon then matches the scaled analog within +-7 % at
# 40-130 MHz, against -8 to -36 % with the former 3.06 ns (the manual's own test:
# corrected photon and glued curve coincide above the max toggle rate). Daytime
# Mini-MPL agreement improved with it (2026-09-14 day CV 41 -> 20 %).
DEFAULT_DEAD_TIME_NS = 4.9
# Re-measured 2026-12-02 (tools/alt_lab/deadtime_check.py): 1/N = 1/(G*A) + tau on the raw night rates, 20-150 MHz,
# fits with r2 >= 0.999 only (a cloud's analog overload tail bends the line). Parallel 4.88 ns (77 files, 8 nights,
# night medians 4.77-5.03), perpendicular 4.92 ns (128 files, 10 nights, 4.84-4.94), the 0.2 nm filter night
# included. One 4.9 ns fits both PMTs; the per-channel split below came from four September nights.
# Per channel, from one criterion that does not need the gain: the glue gain must
# not depend on rate. Scanning tau and scoring the spread of G across the bands
# 10-20 / 20-40 / 40-80 / 80-130 MHz (2026-09-16, nights of 08/09/14/15 Sep) gives
# parallel 4.6-4.7 ns and perpendicular 5.0-5.1 ns, the same on every night and at
# both bin widths; the spread falls from 3.7-5.5 % at a shared 4.8 ns to 1.0-2.3 %.
# Two PMTs of the same type differ in pulse height and width, and the observed
# dead time is that combination against the discriminator (PM-HV manual 5.6-5.7).
# Superseded 2026-12-02 by the re-measurement above (was parallel 4.7, perpendicular 5.0).
DEAD_TIME_NS_PAR = 4.9
DEAD_TIME_NS_PERP = 4.9

# Night toggle window = where analog AND photon are both linear, so the glue gain
# G = (photon_dt - bg)/(analog - bg) is flat. Measured 2026-09-15 by rate band
# (4 nights, both PMTs, 3.75 and 30 m, tau 4.8 ns, 30 m blocks): G is flat to
# about +-1 % from 10 to 40 MHz. Below ~10 MHz the analog is so small that its
# baseline error shifts G (30 m parallel 1-5 MHz: 112-124 against 90; a cloudy
# perpendicular: 79-82 against 99). Above ~40 MHz the per-channel dead-time
# residual shows (parallel +3 %, perpendicular -3 %). Licel's own glue VI defaults
# to 1-10 MHz with a conservative 3.0 ns; its manual notes that a correct
# dead time lengthens the region where corrected photon and glued curve
# coincide. Against 2-10 MHz, 10-40 gave more clean fits (2026-09-09 parallel
# 2 -> 4, 2026-09-15 perpendicular 3 -> 7), gains that match the flat band (90.1
# and 99.0 instead of 94.1 and 93.0), and profile-to-profile gain scatter of
# 0.3-0.5 % instead of 1.7-2.1 %.
NIGHT_MIN_TOGGLE_MHZ = 10.0
NIGHT_MAX_TOGGLE_MHZ = 40.0


def dead_time_correct_mhz(rate_mhz: np.ndarray, dead_time_ns: float) -> np.ndarray:
    rate_mhz = np.asarray(rate_mhz, float)
    denom = 1.0 - rate_mhz * float(dead_time_ns) * 1e-3
    denom = np.where(np.abs(denom) < 1e-12, np.nan, denom)
    return rate_mhz / denom


def linear_regression_stats(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float, float, int]:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    n = int(x.size)
    if n < 2:
        raise ValueError("Not enough points for linear regression.")
    A = np.vstack([x, np.ones_like(x)]).T
    slope, offset = np.linalg.lstsq(A, y, rcond=None)[0]
    yhat = slope * x + offset
    ss_res = float(np.nansum((y - yhat) ** 2))
    ss_tot = float(np.nansum((y - np.nanmean(y)) ** 2))
    if ss_tot <= 0:
        r2 = 1.0 if ss_res <= 1e-12 else 0.0
    else:
        r2 = max(0.0, 1.0 - ss_res / ss_tot)
    rmse = float(np.sqrt(ss_res / max(n, 1)))
    return float(slope), float(offset), float(r2), float(rmse), n


def bin_width_ns_from_dr(dr_m: float) -> float:
    c = 299792458.0
    ns = (2.0 * float(dr_m) / c) * 1e9
    if abs(ns - 25.0) < 0.25:
        return 25.0
    return float(ns)


# -----------------------------------------------------------------------------
# Rayleigh-fit background (aerosol-free molecular fit)
# -----------------------------------------------------------------------------
# In a clean molecular region the measured signal is S(r) = a*M(r) + b, where
# M(r) = beta_mol(r)*T^2(r)/r^2 is the molecular signal shape and b the constant
# background pedestal. A linear fit S vs M gives the calibration (slope a) AND
# the background (intercept b), separating the range-dependent signal from the
# flat pedestal — more robust than a plain window mean when the far window still
# holds a little signal or the pedestal is uncertain (daytime). A significance
# gate (|b|/sigma_b > sigma_gate) avoids over-subtracting a clean profile.
# Reference: RMlicelMatlab rayleigh_fit.m (Barbosa); molecular model from
# fernald_engine (US Standard Atmosphere, Rayleigh 532 nm).

def molecular_signal_shape(
    r_m: np.ndarray,
    T_K: Optional[np.ndarray] = None,
    P_Pa: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Molecular (Rayleigh) lidar signal SHAPE M(r) = beta_mol(r)*T^2(r)/r^2.
    Absolute scale is arbitrary (absorbed by the fit slope); only the r-shape
    matters. Uses the US Standard Atmosphere unless T_K/P_Pa are supplied."""
    from fernald_engine import molecular_backscatter_532, molecular_extinction

    r = np.asarray(r_m, float)
    beta = molecular_backscatter_532(r, T_K, P_Pa)
    alpha = molecular_extinction(beta)
    tau = np.zeros_like(r)
    if r.size >= 2:
        dr = np.diff(r)
        incr = 0.5 * (alpha[1:] + alpha[:-1]) * dr
        tau[1:] = np.cumsum(incr)
    T2 = np.exp(-2.0 * tau)
    with np.errstate(divide="ignore", invalid="ignore"):
        M = np.where(r > 0, beta * T2 / (r ** 2), np.nan)
    return M


def rayleigh_fit_background(
    r_m: np.ndarray,
    signal: np.ndarray,
    *,
    fit_rmin_m: float,
    fit_rmax_m: float,
    sigma_gate: float = 3.0,
    T_K: Optional[np.ndarray] = None,
    P_Pa: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Estimate the constant background as the intercept b of a linear fit
    ``signal = a*M(r) + b`` over an aerosol-free window [fit_rmin, fit_rmax].

    A significance gate returns background = 0 when b is statistically
    compatible with zero (|b|/sigma_b <= sigma_gate), so a clean profile is not
    over-subtracted (matches RMlicelMatlab). Returns a dict with keys:
    background, slope, b_raw, b_sigma, r2, n, significant."""
    r = np.asarray(r_m, float)
    y = np.asarray(signal, float)
    M = molecular_signal_shape(r, T_K, P_Pa)
    win = ((r >= float(fit_rmin_m)) & (r <= float(fit_rmax_m))
           & np.isfinite(y) & np.isfinite(M))
    n = int(np.sum(win))
    if n < 3:
        raise ValueError(
            f"rayleigh_fit: only {n} valid bins in [{fit_rmin_m:.0f}, "
            f"{fit_rmax_m:.0f}] m (need >= 3). Widen the fit window."
        )
    x = M[win]
    yy = y[win]
    X = np.vstack([x, np.ones_like(x)]).T
    coef = np.linalg.lstsq(X, yy, rcond=None)[0]
    a, b = float(coef[0]), float(coef[1])
    resid = yy - (a * x + b)
    dof = max(1, n - 2)
    s2 = float(np.sum(resid ** 2) / dof)
    try:
        XtX_inv = np.linalg.inv(X.T @ X)
        b_sigma = float(np.sqrt(max(s2 * XtX_inv[1, 1], 0.0)))
    except np.linalg.LinAlgError:
        b_sigma = float("nan")
    ss_tot = float(np.sum((yy - np.mean(yy)) ** 2))
    r2 = float(1.0 - np.sum(resid ** 2) / ss_tot) if ss_tot > 0 else float("nan")
    significant = bool(np.isfinite(b_sigma) and b_sigma > 0 and abs(b) / b_sigma > float(sigma_gate))
    background = b if significant else 0.0
    return {"background": float(background), "slope": a, "b_raw": b,
            "b_sigma": b_sigma, "r2": r2, "n": n, "significant": significant}


# -----------------------------------------------------------------------------
# .dat reading helpers
# -----------------------------------------------------------------------------

def find_dat_data_start(lines: List[str]) -> int:
    for i, ln in enumerate(lines):
        if ("Analog" in ln) and ("Photon" in ln or "Photon Counting" in ln):
            return i + 1
    return 9


def read_shots(path) -> float:
    """Laser shots accumulated in a Licel file, from its header only (NaN if unknown).

    Line 3 of a Licel header starts with the shot count of laser 1 for both the
    raw binary file and an Advanced Viewer ASCII export. Reading just the header
    keeps this cheap enough to call once per profile. Very short files at the
    start of a run (tens of shots, from an aborted acquisition) are otherwise
    indistinguishable from a real profile once processed."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(4096)
        lines = head.splitlines()
        if len(lines) < 3:
            return float("nan")
        return float(int(lines[2].split()[0]))
    except (OSError, ValueError, IndexError):
        return float("nan")


def read_analog_input_range_mv(path, channel: str = "parallel") -> float:
    """Analog input range [mV] of a channel, from the Licel header (NaN if unknown).

    Dataset lines carry the dataset type in token 1 (0 = analog) and the analog
    input range in volts in token 14 ("0.500"). The first analog dataset is the
    parallel channel, the second the perpendicular one (2-PMT files). The header
    is the same text in raw binary files and ASCII exports."""
    try:
        with open(path, "rb") as fh:
            lines = fh.read(4096).splitlines()
        ranges = []
        for ln in lines[3:]:
            tok = ln.decode("latin1").split()
            if len(tok) < 16 or tok[0] not in ("0", "1"):
                break
            if tok[1] == "0":
                ranges.append(float(tok[14]) * 1000.0)
        ch = str(channel).strip().lower()
        idx = 1 if ch in ("perpendicular", "perp", "cross", "s", "l") else 0
        return ranges[idx] if len(ranges) > idx else float("nan")
    except (OSError, ValueError, IndexError):
        return float("nan")


# PMT module limits (Licel PM-HV R9880U manual §5.1-5.2).
# §5.1: "The maximum allowed average anode current for a R7400 or R9880 PMT is 100 uA.
#        This corresponds to 5mV in the analog mode ... This should never be exceeded."
#        Beyond it a protection circuit clamps the tube and the signal is "severely
#        distorted". Measured 2026-09-08/14/15 midday: DC from sunlight 6.5-9.7 mV
#        above the dark offset, and the analog->photon gain fell to 0.1-0.3 of the night's.
# §5.2: "The peak signal should not exceed half of the input range."
PMT_MAX_DC_MV = 5.0
ANALOG_PEAK_MAX_FRACTION = 0.5


def _looks_like_licel_binary(path: Path) -> bool:
    """Heuristic format detector: a Licel raw binary file has a non-text binary
    body (NUL bytes / many non-printable bytes), whereas an Advanced-Viewer ASCII
    ``.dat`` export is entirely text. Both share the same ASCII header lines, so
    we sniff the file body rather than the header."""
    try:
        with open(path, "rb") as fh:
            chunk = fh.read(65536)
    except OSError:
        return False
    if not chunk:
        return False
    if b"\x00" in chunk:            # raw uint32 counts contain NUL high-bytes; text never does
        return True
    text = sum(1 for b in chunk if b in (9, 10, 13) or 32 <= b <= 126)
    return (text / len(chunk)) < 0.90


# Licel raw filename: <prefix><yy><Mhex><dd><HH>.<MM><SS><ms>, e.g. a2682711.150166
# = 2026-08(hex 8)-27 11:15:01. Month is a single hex digit (Oct-Dec = A/B/C).
_LICEL_RAW_NAME_RE = re.compile(r"^[A-Za-z]{1,2}(\d{2})([0-9A-Ca-c])(\d{2})(\d{2})\.(\d{2})(\d{2})(\d{2,})$")


def parse_licel_raw_timestamp(name: str) -> "Optional[pd.Timestamp]":
    """Acquisition timestamp encoded in a Licel raw filename, or None if the name
    is not in that format (e.g. an ASCII ``.dat`` export)."""
    m = _LICEL_RAW_NAME_RE.match(name)
    if not m:
        return None
    yy, mhex, dd, hh, mm, ss, _ms = m.groups()
    try:
        return pd.Timestamp(year=2000 + int(yy), month=int(mhex, 16), day=int(dd),
                            hour=int(hh), minute=int(mm), second=int(ss))
    except ValueError:
        return None


def glob_lidar_files(folder: Path, pattern: str, *, recursive: bool = False) -> List[Path]:
    """List the lidar data files in ``folder``.

    Licel raw acquisition files (recognised by their name,
    ``a<yy><M><dd><HH>.<MMSSms>``) take priority — so a stray ``temp.dat`` in a
    folder of raw files does not shadow them. Only when there are no Licel-named
    raw files do we fall back to the ``pattern`` (the ASCII ``.dat`` workflow),
    and finally to any file that sniffs as a Licel binary."""
    folder = Path(folder)
    all_files = [f for f in (folder.rglob("*") if recursive else folder.iterdir())
                 if f.is_file()]
    licel_raw = sorted(f for f in all_files
                       if parse_licel_raw_timestamp(f.name) is not None)
    if licel_raw:
        return licel_raw
    matched = sorted(folder.rglob(pattern) if recursive else folder.glob(pattern))
    if matched:
        return matched
    binary = [f for f in sorted(all_files) if _looks_like_licel_binary(f)]
    if binary:
        return binary
    # Nothing at the top level: descend into nested subfolders (a zip often
    # extracts to <date>/<date>/...) and collect Licel-named raw files below.
    return sorted(f for f in folder.rglob("*")
                  if f.is_file() and parse_licel_raw_timestamp(f.name) is not None)


# Licel pretrigger = 1/16 of the hardware trace. For the TR40-16bit-3U (16k FIFO)
# that is 1024 native bins at the 3.75 m base resolution = a FIXED ~3840 m window.
# At a coarser resolution (FreqDivider) the distance is unchanged, so the bin COUNT
# scales: pretrigger_bins = round(3840 / bin_width) → 1024 @3.75 m, 128 @30 m.
PRETRIGGER_TRACE_DISTANCE_M = 3840.0


def read_bin_width_m(path: Path) -> float:
    """Range resolution (bin width) in metres from a raw or ASCII TR file's
    dataset descriptor. Defaults to 3.75 m if it cannot be determined."""
    path = Path(path)
    if _looks_like_licel_binary(path):
        import licel_binary_reader as _lbr
        try:
            ds = _lbr.parse_raw_file(path).datasets
            if ds:
                return float(ds[0].binwidth_m)
        except Exception:
            return 3.75
        return 3.75
    # ASCII export: token 6 of the first "BT/BC/..." descriptor line is the bin width.
    for line in path.read_text(errors="replace").splitlines():
        toks = line.split()
        if (len(toks) >= 16 and toks[0] == "1"
                and toks[-1][:2] in ("BT", "BC", "S2", "OF")):
            try:
                return float(toks[6])
            except ValueError:
                continue
    return 3.75


def detect_acquisition_layout(path: Path) -> Dict[str, float]:
    """Auto-detect the raw layout of a TR file (works for any range resolution).

    Reads the bin width from the file, computes the Licel pretrigger length
    (round(3840 / bin_width) — 1024 bins @3.75 m, 128 @30 m), and decides whether
    the acquisition actually used a pretrigger by locating the near-field analog
    peak: with a pretrigger the strong laser return sits just AFTER the flat
    pre-trigger region (at ~pretrigger_bins); without one it sits at bin ~0.

    Returns {bin_width_m, total_bins, pretrigger_bins, has_pretrigger (0/1)}.
    """
    path = Path(path)
    arr = _read_tr40_dat_ascii_array(path, trim_trailing_zeros=False)
    total = int(arr.shape[0])
    bw = read_bin_width_m(path)
    pre_exp = int(round(PRETRIGGER_TRACE_DISTANCE_M / bw)) if bw > 0 else 0

    # Detect the pretrigger from the BIN-COUNT structure (daytime-robust: the
    # signal peak is buried in solar background, so peak-finding is unreliable).
    # A Licel pretrigger acquisition leaves a round signal-bin count (8000, 4000,
    # 1000 …) while the total is then NOT round (9024, 5024, 1128). Fall back to
    # the Licel norm (pretrigger on) only when the counts are genuinely ambiguous.
    def _round(n: int) -> bool:
        return n > 0 and (n % 500 == 0)

    has_pre = False
    if pre_exp > 0 and total > pre_exp * 2:
        signal = total - pre_exp
        if _round(signal) and not _round(total):
            has_pre = True          # signal count round, total not → pretrigger
        elif _round(total):
            has_pre = False         # total already round → no pretrigger
        else:
            has_pre = True          # ambiguous → Licel default (pretrigger on)

    return {
        "bin_width_m": float(bw),
        "total_bins": float(total),
        "pretrigger_bins": float(pre_exp if has_pre else 0),
        "has_pretrigger": 1.0 if has_pre else 0.0,
    }


def set_poisson_stderr_mode(mode: str) -> None:
    """Set how the raw-binary decoder treats a corrupt hardware photon StErr.

    'auto' (default) repairs it with the Poisson shot-noise estimate only when it
    is detectably corrupt, 'off' always reports the raw hardware value, 'always'
    always uses the Poisson estimate. Thin re-export of the same function in
    ``licel_binary_reader`` so callers need only one import.
    See docs/licel_stderr_limitation.md."""
    import licel_binary_reader as _lbr  # local import: no circular dependency

    _lbr.set_poisson_stderr_mode(mode)


def get_poisson_stderr_mode() -> str:
    """Current raw-binary photon-StErr policy ('auto' / 'off' / 'always')."""
    import licel_binary_reader as _lbr

    return _lbr.get_poisson_stderr_mode()


def _read_licel_binary_array(path: Path, *,
                             poisson_stderr: Optional[str] = None) -> np.ndarray:
    """Decode a Licel raw binary file to the same column layout an ASCII export
    would yield: cols 0-3 parallel, 4-7 the perpendicular channel, col 8 the
    per-bin overflow flag (binary files carry overflow; ASCII exports drop it)."""
    import warnings
    import licel_binary_reader as _lbr  # local import: no circular dependency

    rf = _lbr.parse_raw_file(path)
    if rf.shots == 0:
        warnings.warn(
            f"{Path(path).name}: raw file reports shots=0 (empty/aborted "
            f"acquisition); decoded values are not physically meaningful.",
            RuntimeWarning, stacklevel=3,
        )
    return _lbr.raw_file_to_array(rf, poisson_stderr=poisson_stderr)


def _parse_ascii_dat_array(path: Path, *, start_mode: str = "auto") -> np.ndarray:
    lines = path.read_text(errors="replace").splitlines()
    start = find_dat_data_start(lines) if start_mode == "auto" else 9

    rows = []
    ncol = None
    for ln in lines[start:]:
        ln = ln.strip()
        if not ln:
            continue
        parts = [p for p in re.split(r"[\t ]+", ln) if p != ""]
        if len(parts) < 4:
            continue
        try:
            vals = [float(p) for p in parts]
        except Exception:
            continue
        if ncol is None:
            # Parallel is columns 0-3 (analog, analog_stderr, photon, photon_stderr).
            # A 2-PMT file adds the perpendicular channel at columns 4-7 (+ an
            # overflow column); a single-PMT file has only 4 (+ optional overflow).
            ncol = 8 if len(vals) >= 8 else 4
        if len(vals) < ncol:
            continue
        rows.append(vals[:ncol])

    if not rows:
        raise ValueError(f"No numeric data rows found in {path.name}.")
    return np.asarray(rows, dtype=float)


def _read_tr40_dat_ascii_array(
    path: Path,
    *,
    start_mode: str = "auto",
    trim_trailing_zeros: bool = True,
) -> np.ndarray:
    """Read a TR40 profile into a numeric array, auto-detecting the file format.

    Accepts both a **Licel raw binary file** (the native file the Advanced Viewer
    opens — decoded directly, no export step) and a legacy **ASCII ``.dat``
    export**. Columns: 0-3 parallel (analog, analog_stderr, photon,
    photon_stderr), 4-7 the perpendicular channel (2-PMT files); binary files add
    col 8 = per-bin overflow flag.
    """
    path = Path(path)
    if _looks_like_licel_binary(path):
        arr = _read_licel_binary_array(path)
    else:
        arr = _parse_ascii_dat_array(path, start_mode=start_mode)

    if trim_trailing_zeros:
        nonzero_row = np.any(np.abs(arr[:, :4]) > 0, axis=1)
        if not np.any(nonzero_row):
            raise ValueError(f"All data rows are zero in {path.name}")
        arr = arr[: int(np.where(nonzero_row)[0][-1]) + 1, :]
    return arr


def _channel_col_offset(arr: np.ndarray, channel: str, name: str) -> int:
    """Column offset of the requested polarization channel in a .dat data array.
    Parallel = columns 0-3, perpendicular = columns 4-7 (2-PMT files only).
    A single-PMT file has only 4 signal columns → only 'parallel' is valid."""
    ch = str(channel).strip().lower()
    n_cols = int(arr.shape[1])
    if ch in ("perpendicular", "perp", "cross", "s", "l"):
        if n_cols < 8:
            raise ValueError(
                f"{name} has no perpendicular channel (a 2-PMT file has 8 signal "
                f"columns; found {n_cols}). Use channel='parallel'.")
        return 4
    if ch in ("parallel", "par", "co", "p", ""):
        return 0
    raise ValueError(f"Unknown channel {channel!r}; use 'parallel' or 'perpendicular'.")


def read_tr40_dat_ascii(
    path: Path,
    dr_m: float = 3.75,
    start_mode: str = "auto",
    trim_trailing_zeros: bool = True,
    pretrigger_bins: int = 0,
    first_signal_bin: Optional[int] = None,
    first_signal_range_m: float = 3.75,
    channel: str = "parallel",
) -> pd.DataFrame:
    arr = _read_tr40_dat_ascii_array(path, start_mode=start_mode, trim_trailing_zeros=trim_trailing_zeros)
    c0 = _channel_col_offset(arr, channel, path.name)
    total_bins = int(arr.shape[0])
    pretrigger_bins = int(pretrigger_bins)
    if pretrigger_bins < 0:
        raise ValueError("pretrigger_bins must be >= 0")
    if pretrigger_bins > total_bins:
        raise ValueError(
            f"pretrigger_bins={pretrigger_bins} is too large for {path.name} (available bins={total_bins})."
        )

    if first_signal_bin is None:
        first_signal_bin = pretrigger_bins + 1
    first_signal_bin = int(first_signal_bin)
    if first_signal_bin < 1:
        raise ValueError("first_signal_bin must be >= 1")
    if first_signal_bin > total_bins:
        raise ValueError(
            f"first_signal_bin={first_signal_bin} is too large for {path.name} (available bins={total_bins})."
        )
    if first_signal_bin <= pretrigger_bins:
        raise ValueError("first_signal_bin must be greater than pretrigger_bins.")

    arr_sig = arr[first_signal_bin - 1 :, :]
    n = arr_sig.shape[0]
    source_bin_index = np.arange(first_signal_bin, first_signal_bin + n)
    bin_index = np.arange(1, n + 1)
    range_m = float(first_signal_range_m) + np.arange(n, dtype=float) * float(dr_m)

    df = pd.DataFrame(
        {
            "bin_index": bin_index,
            "source_bin_index": source_bin_index,
            "range_m": range_m,
            "analog_mV": arr_sig[:, c0 + 0],
            "analog_stderr_mV": arr_sig[:, c0 + 1],
            "photon_MHz": arr_sig[:, c0 + 2],
            "photon_stderr_MHz": arr_sig[:, c0 + 3],
        }
    )
    # Per-bin overflow flag (col 8), raw binary files only; ASCII exports drop it.
    # The value is a BITMASK over the file's analog datasets (Licel Ethernet
    # controller manual, "Overflow data set"): bit0 = first analog dataset (TR0,
    # parallel), bit1 = second (TR1, perpendicular), 3 = both. Keep only this
    # channel's bit -- testing "> 0" made a perpendicular clip mark the parallel
    # bin saturated and vice versa (2026-09-08/09 files carry values 1, 2 and 3).
    if arr_sig.shape[1] > 8:
        bit = 2 if c0 == 4 else 1
        df["overflow"] = (arr_sig[:, 8].astype(np.int64) & bit).astype(float) / bit
    else:
        df["overflow"] = 0.0
    return df


def extract_pretrigger_background(
    path: Path,
    *,
    pretrigger_bins: int,
    start_mode: str = "auto",
    trim_trailing_zeros: bool = True,
    channel: str = "parallel",
) -> Tuple[np.ndarray, np.ndarray]:
    arr = _read_tr40_dat_ascii_array(path, start_mode=start_mode, trim_trailing_zeros=trim_trailing_zeros)
    c0 = _channel_col_offset(arr, channel, path.name)
    pretrigger_bins = int(pretrigger_bins)
    if pretrigger_bins <= 0:
        raise ValueError("pretrigger_bins must be > 0 for pretrigger background mode.")
    if pretrigger_bins > arr.shape[0]:
        raise ValueError(
            f"pretrigger_bins={pretrigger_bins} is too large for {path.name} (available bins={arr.shape[0]})."
        )
    return arr[:pretrigger_bins, c0 + 0].astype(float), arr[:pretrigger_bins, c0 + 2].astype(float)


# -----------------------------------------------------------------------------
# Reference-aligned glue helpers
# -----------------------------------------------------------------------------

def _interpolate_threshold_crossing_descending(
    r_m: np.ndarray,
    y: np.ndarray,
    threshold: float,
    start_idx: int,
) -> Tuple[float, Optional[int]]:
    r = np.asarray(r_m, float)
    y = np.asarray(y, float)
    n = int(min(r.size, y.size))
    if n < 2:
        return np.nan, None
    i0 = max(0, int(start_idx))
    for i in range(i0, n - 1):
        y0 = y[i]
        y1 = y[i + 1]
        if not (np.isfinite(y0) and np.isfinite(y1) and np.isfinite(r[i]) and np.isfinite(r[i + 1])):
            continue
        crosses = ((y0 >= threshold) and (y1 <= threshold)) or ((y0 > threshold) and (y1 < threshold))
        if not crosses:
            continue
        if abs(y1 - y0) <= 1e-12:
            return float(r[i + 1]), i
        t = (float(threshold) - float(y0)) / (float(y1) - float(y0))
        t = min(max(t, 0.0), 1.0)
        rc = float(r[i] + t * (r[i + 1] - r[i]))
        return rc, i
    return np.nan, None


def auto_find_blend_zone_from_threshold_crossings(
    r_m: np.ndarray,
    photon_dt_mhz: np.ndarray,
    *,
    sig_start_m: float,
    sig_end_m: float,
    min_toggle_rate: float,
    max_toggle_rate: float,
) -> Dict[str, float]:
    r = np.asarray(r_m, float)
    y = np.asarray(photon_dt_mhz, float)
    mask = (
        np.isfinite(r)
        & np.isfinite(y)
        & (r >= float(sig_start_m))
        & (r <= float(sig_end_m))
    )
    idx = np.where(mask)[0]
    if idx.size < 3:
        raise ValueError("Not enough valid points to find blend zone from threshold crossings.")

    ysig = y[idx]
    i_peak_local = int(np.nanargmax(ysig))
    i_peak = int(idx[i_peak_local])
    peak_rate = float(y[i_peak])
    peak_range = float(r[i_peak])

    r1, i1 = _interpolate_threshold_crossing_descending(r, y, float(max_toggle_rate), i_peak)
    if i1 is None:
        raise ValueError("No descending crossing found for max_toggle_rate.")
    r2, i2 = _interpolate_threshold_crossing_descending(r, y, float(min_toggle_rate), i1)
    if i2 is None:
        raise ValueError("No descending crossing found for min_toggle_rate.")
    if not np.isfinite(r1) or not np.isfinite(r2) or r2 <= r1:
        raise ValueError("Invalid threshold-based blend zone.")

    return {
        "blend_r1_m": float(r1),
        "blend_r2_m": float(r2),
        "peak_rate_mhz": float(peak_rate),
        "peak_range_m": float(peak_range),
        "cross_max_toggle_m": float(r1),
        "cross_min_toggle_m": float(r2),
        "cross_max_toggle_idx": float(i1),
        "cross_min_toggle_idx": float(i2),
    }


def trim_pretrigger_tail(arr: np.ndarray, trim_bins: int) -> np.ndarray:
    arr = np.asarray(arr, float)
    trim_bins = max(0, int(trim_bins))
    if trim_bins <= 0 or arr.size <= trim_bins:
        return arr.copy()
    return arr[:-trim_bins].copy()


def select_toggle_rates(
    bg_pretrigger_photon_dt_mhz: float,
    *,
    auto_toggle_selector: bool,
    night_min_toggle_rate: float,
    night_max_toggle_rate: float,
    day_min_toggle_rate: float,
    day_max_toggle_rate: float,
    bg_switch_threshold_mhz: float,
) -> Dict[str, float | str]:
    if not bool(auto_toggle_selector):
        return {
            "min_toggle_rate_selected": float(night_min_toggle_rate),
            "max_toggle_rate_selected": float(night_max_toggle_rate),
            "toggle_mode_text": "manual_night_values",
        }
    if np.isfinite(bg_pretrigger_photon_dt_mhz) and bg_pretrigger_photon_dt_mhz > float(bg_switch_threshold_mhz):
        return {
            "min_toggle_rate_selected": float(day_min_toggle_rate),
            "max_toggle_rate_selected": float(day_max_toggle_rate),
            "toggle_mode_text": "auto_daylight_high_background",
        }
    return {
        "min_toggle_rate_selected": float(night_min_toggle_rate),
        "max_toggle_rate_selected": float(night_max_toggle_rate),
        "toggle_mode_text": "auto_night_default",
    }


# -----------------------------------------------------------------------------
# Glue / NRB
# -----------------------------------------------------------------------------

# ---- Robust analog->photon gain for the glue -----------------------------------
# The analog and photon channels see the same light, so after each one's own
# background is removed their ratio is a constant of the instrument (measured on
# 2026-09-08 night: ~86 MHz/mV parallel, ~95 MHz/mV perpendicular, the same in
# every profile and at every rate in the toggle window). A least-squares line
# with a free offset over "every bin whose photon rate is 2-10 MHz" was being
# dragged far from that constant by two kinds of bin the rate window lets in:
#   * bins inside a cloud, where the photon counter piles up even after the
#     dead-time correction (per-bin gain 16-62 instead of ~95), and
#   * far bins where the analog is only a few times its noise, which biases an
#     ordinary regression slope toward zero (regression dilution).
# Cross-channel slopes of 30, 73 and 39 MHz/mV on three of seven nights made the
# near-field perpendicular signal, and so delta_v, 1.3-3x too low.
# The analog must be well above its own baseline uncertainty, not merely above its
# noise: a ~0.01 mV baseline error is 8 % of a 0.127 mV signal. On 2026-09-15 18:30
# (clear, twilight) the fit bins sat at 5.2 km with the analog at 82 sigma and gave
# 96.6 MHz/mV, against 87-89 measured on strong bins; raising the cut to 200 sigma
# brought that profile to 90.1 and cut the night-to-night spread of the parallel gain
# from 5.9 to 1.3, leaving the median unchanged (87.8 -> 87.4). The 30 m case is
# unaffected (its bins carry 8x the signal).
GLUE_ANALOG_SNR_MIN = 200.0      # analog above background >= this x its per-bin noise
# The clean bins must also cover a real stretch of atmosphere: 2026-09-15 19:30 fitted
# 20 bins spanning 75 m and returned 75.0 MHz/mV. A bin COUNT cannot express this (20
# bins is 75 m at 3.75 m but 600 m at 30 m), so the span is in metres.
GLUE_MIN_SPAN_M = 300.0
GLUE_MAD_REJECT = 3.0            # drop per-bin gains beyond 3 robust sigmas
GLUE_ROBUST_MIN_BINS = 20        # fewer clean bins -> least squares, flagged, and the
                                 # daily builder replaces it with the night's gain
GLUE_GAIN_TOLERANCE = 0.15       # a profile gain this far from the night's is replaced
GLUE_REF_MIN_R2 = 0.95           # only fits this good define the night's gain; worse ones are replaced

# A dense cloud overloads the analog chain, and the analog does not recover at
# once: 2026-09-14 19:30 (parallel, cloud 2.28-2.60 km) the analog stays up to 2x
# above the photon signal for ~0.8 km behind the cloud and then undershoots below
# the pretrigger baseline (-0.01 mV at 4-15 km, hundreds of sigma). The 2-10 MHz
# glue bins sit exactly there, so the per-bin gain came out 20-57 instead of ~87.
# Glue bins are therefore taken only below the first dense cloud.
GLUE_CLOUD_MIN_RANGE_M = 600.0   # below: the overlap rise can mimic a jump
GLUE_CLOUD_SMOOTH_M = 90.0       # running median of the range-corrected analog
GLUE_CLOUD_BELOW_M = 150.0       # level just below the test bin
GLUE_CLOUD_JUMP_M = 300.0        # a peak within this distance above ...
GLUE_CLOUD_JUMP_RATIO = 4.0      # ... at least this many times the level below
GLUE_CLOUD_MIN_SNR = 5.0         # smoothed analog below the jump, in smoothed-noise units
GLUE_CLOUD_OVERLOAD_MV = 100.0   # only a cloud whose analog peak (bg removed) reaches this
                                 # upsets the analog behind it: 2026-09-14/15 parallel peaks
                                 # 145-420 mV (gain 20-57); 2026-09-08 19:00 peak 80 mV and
                                 # perpendicular peaks 9-66 mV kept clean fits (87 / 92-98).
                                 # 100 mV = 20 % of the 500 mV input range used.


# Analog saturation in the glued profile. The transient recorder sets a bin's
# clip flag (the file's overflow dataset) when the ADC read 0 or full scale on at
# least one shot, and then "the sum at these points may not correspond to the
# physical mean value" (Licel TR manual, analog data structure; Ethernet
# controller manual §9.2.3). No correction exists -- the manual's remedy is a
# larger input range or a weaker signal, and 500 mV is already the largest
# range. Behind a cloud that overloaded the analog (see glue_cloud_base_m) the
# analog is also wrong without a flag: 2026-09-14 19:30 parallel, 2.64-2.88 km,
# the glued (analog) profile read 21/31/25 MHz where the photon counter gave
# 16/18/12 MHz. Wherever the glued profile leans on the analog (blend weight
# < 1) in such a bin, the dead-time-corrected photon rate is used instead, when
# the counter is still in its linear range; otherwise the bin is flagged.
SAT_PEAK_SEARCH_M = 1000.0      # overload peak = analog maximum within this above the cloud base
SAT_PHOTON_VALID_MAX_MHZ = 30.0  # raw rate: dead-time factor 1/(1-N*tau) = 1.10 at 3.06 ns and
                                 # 1.17 at 4.8 ns, so the tau uncertainty costs < 7 % here
SAT_OK, SAT_REPLACED_BY_PHOTON, SAT_INVALID, SAT_SUSPECT, SAT_DEADTIME_INVALID = 0, 1, 2, 3, 4
# 1: analog clipped/recovering, photon used; 2: analog clipped AND photon beyond
#    its linear range -- no valid estimate; 3: analog recovering, photon beyond
#    its linear range -- analog kept but unverified; 4: the profile leans on the
#    photon counter where the dead-time model no longer holds -- blanked (NaN).
# The non-paralyzable correction S = N/(1 - N*tau) "fails when S*tau becomes larger
# than one" (Licel manual §9.7.3; its example is valid up to 130 MHz). With the
# measured tau = 4.8 ns a 200 MHz near-field count gives a factor of 25, which
# then dominates the NRB normalisation. Daytime backgrounds reach N*tau = 0.69
# (144 MHz) and still agree with the Mini-MPL (2026-09-08/14 day, CV 13-20 %).
DT_VALID_MAX_FRACTION = 0.75    # N*tau above this: photon counting has no valid estimate


def glue_cloud_base_m(
    r_m: np.ndarray,
    analog_raw: np.ndarray,
    *,
    bg_analog_mv: float,
    analog_noise_mv: float,
) -> float:
    """Range of the first analog-overloading cloud, or NaN.

    Tests the range-corrected, background-subtracted analog (running median over
    GLUE_CLOUD_SMOOTH_M): the first bin beyond GLUE_CLOUD_MIN_RANGE_M whose peak
    within the next GLUE_CLOUD_JUMP_M is GLUE_CLOUD_JUMP_RATIO times the level of
    the GLUE_CLOUD_BELOW_M below it, and whose analog there reaches
    GLUE_CLOUD_OVERLOAD_MV. The test fires up to GLUE_CLOUD_JUMP_M before the
    cloud base, which errs on the safe side for the glue.
    """
    r = np.asarray(r_m, float)
    a = np.asarray(analog_raw, float)
    if r.size < 10 or not np.isfinite(bg_analog_mv):
        return np.nan
    dr = float(np.nanmedian(np.diff(r)))
    if not np.isfinite(dr) or dr <= 0:
        return np.nan
    n_s = max(1, int(round(GLUE_CLOUD_SMOOTH_M / dr)))
    n_b = max(1, int(round(GLUE_CLOUD_BELOW_M / dr)))
    n_j = max(1, int(round(GLUE_CLOUD_JUMP_M / dr)))
    sig = pd.Series(a - float(bg_analog_mv)).rolling(n_s, center=True, min_periods=1).median()
    rc = sig * r ** 2
    below = rc.rolling(n_b, min_periods=1).median().shift(1)
    above = rc[::-1].rolling(n_j, min_periods=1).max()[::-1]
    sig_above = sig[::-1].rolling(n_j, min_periods=1).max()[::-1]
    sig_below = sig.rolling(n_b, min_periods=1).median().shift(1)
    noise = float(analog_noise_mv) if np.isfinite(analog_noise_mv) and analog_noise_mv > 0 else 0.0
    noise_s = noise / np.sqrt(n_s)
    hit = ((r >= GLUE_CLOUD_MIN_RANGE_M)
           & (below.to_numpy() > 0)
           & (sig_below.to_numpy() > GLUE_CLOUD_MIN_SNR * noise_s)
           & (sig_above.to_numpy() >= GLUE_CLOUD_OVERLOAD_MV)
           & (above.to_numpy() >= GLUE_CLOUD_JUMP_RATIO * below.to_numpy()))
    idx = np.flatnonzero(hit)
    return float(r[idx[0]]) if idx.size else np.nan


def robust_glue_gain(
    analog_raw: np.ndarray,
    photon_dt_mhz: np.ndarray,
    candidate_mask: np.ndarray,
    *,
    bg_analog_mv: float,
    bg_photon_mhz: float,
    analog_noise_mv: float,
    r_m: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Median per-bin photon/analog gain over clean bins.

    Keeps candidate bins whose background-subtracted analog is at least
    GLUE_ANALOG_SNR_MIN times the analog noise, rejects gains more than
    GLUE_MAD_REJECT robust sigmas from the median, and returns the median of the
    rest. The offset follows from the backgrounds: o = bgP - s * bgA, so the
    scaled analog passes through the photon background exactly.

    Returns slope, offset, r2, rmse, n (bins used; 0 when not enough).
    """
    a = np.asarray(analog_raw, float)
    y = np.asarray(photon_dt_mhz, float)
    out = {"slope": np.nan, "offset": np.nan, "r2": np.nan, "rmse": np.nan, "n": 0}
    if not (np.isfinite(bg_analog_mv) and np.isfinite(bg_photon_mhz)):
        return out
    noise = analog_noise_mv if (np.isfinite(analog_noise_mv) and analog_noise_mv > 0) else 0.0
    xa = a - bg_analog_mv
    ya = y - bg_photon_mhz
    keep = (np.asarray(candidate_mask, bool) & np.isfinite(xa) & np.isfinite(ya)
            & (xa > max(GLUE_ANALOG_SNR_MIN * noise, 0.0)))
    if int(keep.sum()) < GLUE_ROBUST_MIN_BINS:
        return out
    g = ya[keep] / xa[keep]
    med = float(np.median(g))
    mad = float(np.median(np.abs(g - med))) * 1.4826
    good = np.abs(g - med) <= GLUE_MAD_REJECT * mad if mad > 0 else np.ones(g.size, bool)
    if int(good.sum()) < GLUE_ROBUST_MIN_BINS:
        return out
    idx = np.where(keep)[0][good]
    if r_m is not None:
        rr = np.asarray(r_m, float)[idx]
        if rr.size and float(rr.max() - rr.min()) < GLUE_MIN_SPAN_M:
            return out
    slope = float(np.median(g[good]))
    offset = float(bg_photon_mhz - slope * bg_analog_mv)
    yhat = slope * a[idx] + offset
    ss_res = float(np.sum((y[idx] - yhat) ** 2))
    ss_tot = float(np.sum((y[idx] - np.mean(y[idx])) ** 2))
    r2 = max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan
    out.update(slope=slope, offset=offset, r2=r2,
               rmse=float(np.sqrt(ss_res / idx.size)), n=int(idx.size))
    return out


def compute_nrb_reference_glue(
    r_m: np.ndarray,
    analog_raw: np.ndarray,
    photon_rate_mhz: np.ndarray,
    *,
    dead_time_ns: float,
    sig_start_m: float,
    sig_end_m: float,
    min_toggle_rate: float,
    max_toggle_rate: float,
    energy_mj: float,
    bg_pretrigger_photon_mhz: float,
    auto_blend: bool = True,
    blend_r1_m: float = 1200.0,
    blend_r2_m: float = 1800.0,
    blend_search_start_m: Optional[float] = None,
    blend_search_end_m: Optional[float] = None,
    blend_window_m: float = 300.0,
    blend_step_bins: int = 5,
    blend_r2_threshold: float = 0.985,
    blend_min_points: int = 25,
    blend_norm_rmse_max: float = 0.12,
    blend_cluster_min_m: Optional[float] = None,
    gluing_mode: str = "auto",
    day_glue_min_r2: float = 0.85,
    min_range_m: float = 0.0,
    overlap_O_R: Optional[np.ndarray] = None,
    overlap_O_min: float = 0.1,
    afterpulse_A_R: Optional[np.ndarray] = None,
    saturation_mask: Optional[np.ndarray] = None,
    exclude_saturated: bool = False,
    glue_fit: str = "robust",
    bg_pretrigger_analog_mv: float = np.nan,
    analog_noise_mv: float = np.nan,
    glue_gain_override: Optional[float] = None,
    saturation_handling: bool = True,
    mask_saturated_invalid: bool = False,
) -> Tuple[np.ndarray, Dict[str, float], Dict[str, np.ndarray]]:
    r = np.asarray(r_m, float)
    analog_raw = np.asarray(analog_raw, float)
    photon_rate_mhz = np.asarray(photon_rate_mhz, float)

    # Per-bin saturation flag from the raw file's overflow dataset (OF0): bins
    # where the analog channel clipped the ADC. Excluding them from the
    # analog<->photon slope fit keeps a saturated near-field bin from biasing the
    # glue scale. Only the FIT is affected; the blended profile is untouched.
    if exclude_saturated and saturation_mask is not None:
        sat = np.asarray(saturation_mask, bool)
        if sat.shape != r.shape:
            raise ValueError(
                f"saturation_mask shape {sat.shape} does not match range shape {r.shape}."
            )
    else:
        sat = np.zeros_like(r, dtype=bool)
    n_saturated_excluded = int(np.sum(sat))

    gluing_mode_l = str(gluing_mode).strip().lower()
    if gluing_mode_l not in ("auto", "photon_only", "auto_bgsub", "auto_bgsub_guarded"):
        raise ValueError(
            f"Unknown gluing_mode: {gluing_mode!r}. Use 'auto', 'photon_only', "
            "'auto_bgsub' or 'auto_bgsub_guarded'."
        )
    # BG-subtracted glue (daytime): a high solar background lifts the whole photon
    # profile above the toggle window so the raw-rate window finds no fit bins.
    # Selecting the fit region / blend zone on the SIGNAL above background
    # (photon_dt − BG) restores the glue where the analog is still linear (dawn),
    # matching Licel §9.7.5 ("background above min toggle → use scaled analog").
    _bgsub = gluing_mode_l in ("auto_bgsub", "auto_bgsub_guarded")

    # Shift intentionally disabled in this workflow.
    photon_shifted = photon_rate_mhz.copy()
    photon_dt_mhz = dead_time_correct_mhz(photon_shifted, dead_time_ns)
    # Toggle thresholds are compared against the DEAD-TIME-CORRECTED rate (matches
    # the lab's LabVIEW processing — verified). For the BG-subtracted daytime modes
    # the thresholds are applied to the signal above background instead.
    photon_toggle = (photon_dt_mhz - float(bg_pretrigger_photon_mhz)) if _bgsub else photon_dt_mhz

    sig_mask = (r >= float(sig_start_m)) & (r <= float(sig_end_m))

    analog_scaled = np.full_like(analog_raw, np.nan, dtype=float)
    slope = np.nan
    offset = np.nan
    fit_quality_r2 = np.nan
    fit_rmse = np.nan
    n_fit = 0
    fit_mode = "toggle_window"
    glue_cloud_m = np.nan              # first dense cloud seen by the analog (robust glue)
    blend_r1_used = float(blend_r1_m)
    blend_r2_used = float(blend_r2_m)
    auto_ok = 0.0
    auto_out: Dict[str, float] = {
        "peak_rate_mhz": np.nan,
        "peak_range_m": np.nan,
        "cross_max_toggle_m": np.nan,
        "cross_min_toggle_m": np.nan,
        "cross_max_toggle_idx": np.nan,
        "cross_min_toggle_idx": np.nan,
    }

    if gluing_mode_l == "photon_only":
        # Skip toggle fit and blend zone search; use dead-time-corrected photon only.
        fit_mode = "photon_only_skipped"
    else:
        fit_mask = (
            sig_mask
            & np.isfinite(analog_raw)
            & np.isfinite(photon_dt_mhz)
            & np.isfinite(photon_toggle)
            & (photon_toggle >= float(min_toggle_rate))   # dead-time-corrected (LabVIEW-matched)
            & (photon_toggle <= float(max_toggle_rate))
            & (~sat)                                       # drop saturated analog bins
        )
        n_fit = int(np.sum(fit_mask))

        # Robust gain first (see robust_glue_gain); widen the rate window if the
        # standard one holds too few clean bins; ordinary least squares last.
        robust_done = False
        if (glue_gain_override is not None and np.isfinite(glue_gain_override)
                and glue_gain_override > 0 and np.isfinite(bg_pretrigger_analog_mv)):
            # Gain supplied by the caller (the night's instrument gain).
            slope = float(glue_gain_override)
            offset = float(bg_pretrigger_photon_mhz) - slope * float(bg_pretrigger_analog_mv)
            analog_scaled = slope * analog_raw + offset
            if n_fit >= 2:
                yh = slope * analog_raw[fit_mask] + offset
                yy = photon_dt_mhz[fit_mask]
                ss_res = float(np.sum((yy - yh) ** 2))
                ss_tot = float(np.sum((yy - np.mean(yy)) ** 2))
                fit_quality_r2 = max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan
                fit_rmse = float(np.sqrt(ss_res / n_fit))
            fit_mode = "night_gain_override"
            robust_done = True
        elif str(glue_fit).strip().lower() == "robust" and not _bgsub:
            # Night glue only. The daytime background-subtracted glue works in a
            # rate regime where the photon counter is far from linear even after
            # the dead-time correction; there the legacy line WITH a free offset
            # is the validated fit (2026-09-08 15:30-18:00: r2 0.97-0.98), while a
            # proportional per-bin gain drops to r2 0.74-0.87 and trips the
            # daytime quality guard into photon-only.
            bg_p_for_gain = float(bg_pretrigger_photon_mhz)
            glue_cloud_m = glue_cloud_base_m(
                r, analog_raw, bg_analog_mv=float(bg_pretrigger_analog_mv),
                analog_noise_mv=float(analog_noise_mv))
            below_cloud = (r < glue_cloud_m) if np.isfinite(glue_cloud_m) else np.ones(r.shape, bool)
            # A clipped bin's mean is not the physical mean (Licel TR manual): never fit it.
            if saturation_mask is not None:
                below_cloud &= ~np.asarray(saturation_mask, bool)
            for mode_name, hi_rate in (("robust_median_gain", float(max_toggle_rate)),):
                cand = (sig_mask & np.isfinite(photon_toggle) & (~sat) & below_cloud
                        & (photon_toggle >= float(min_toggle_rate))
                        & (photon_toggle <= hi_rate))
                rg = robust_glue_gain(
                    analog_raw, photon_dt_mhz, cand,
                    bg_analog_mv=float(bg_pretrigger_analog_mv),
                    bg_photon_mhz=bg_p_for_gain,
                    analog_noise_mv=float(analog_noise_mv), r_m=r)
                if rg["n"] >= GLUE_ROBUST_MIN_BINS and np.isfinite(rg["slope"]) and rg["slope"] > 0:
                    slope, offset = rg["slope"], rg["offset"]
                    fit_quality_r2, fit_rmse, n_fit = rg["r2"], rg["rmse"], rg["n"]
                    analog_scaled = slope * analog_raw + offset
                    fit_mode = mode_name
                    robust_done = True
                    break

        if robust_done:
            pass
        elif n_fit >= 2:
            slope, offset, fit_quality_r2, fit_rmse, _ = linear_regression_stats(
                analog_raw[fit_mask], photon_dt_mhz[fit_mask]
            )
            analog_scaled = slope * analog_raw + offset
            if str(glue_fit).strip().lower() == "robust" and not _bgsub:
                fit_mode = "ols_fallback"
            elif _bgsub:
                fit_mode = "ols_daytime"
        else:
            fallback_mask = sig_mask & np.isfinite(analog_raw) & np.isfinite(photon_dt_mhz) & (~sat)
            if int(np.sum(fallback_mask)) >= 2:
                slope, offset, fit_quality_r2, fit_rmse, n_fit = linear_regression_stats(
                    analog_raw[fallback_mask], photon_dt_mhz[fallback_mask]
                )
                analog_scaled = slope * analog_raw + offset
                fit_mode = "fallback_all_finite"
            else:
                fit_mode = "photon_only_no_fit"

        if bool(auto_blend):
            try:
                auto_out = auto_find_blend_zone_from_threshold_crossings(
                    r,
                    photon_toggle,   # dead-time-corrected rate crossing the toggles
                    sig_start_m=sig_start_m,
                    sig_end_m=sig_end_m,
                    min_toggle_rate=min_toggle_rate,
                    max_toggle_rate=max_toggle_rate,
                )
                blend_r1_used = float(auto_out["blend_r1_m"])
                blend_r2_used = float(auto_out["blend_r2_m"])
                auto_ok = 1.0
            except Exception:
                auto_ok = 0.0

    # Quality guard (daytime BG-subtracted glue only): if the analog↔photon fit is
    # poor — the analog channel degraded by daytime clipping / PMT protection — do
    # NOT trust the glue; fall back to photon-only for this profile. Verified on
    # 04-21 dawn: BG≤40 gives r²≥0.88 (glue kept), BG≥80 gives r²≤0.74 (rejected).
    # A gain supplied by the caller is the instrument's own constant, not a fit to
    # this profile, so the r2 of that forced line says nothing about whether the
    # analog is usable -- the caller decided that (daytime: from the PMT current).
    guard_failed = (
        gluing_mode_l == "auto_bgsub_guarded"
        and fit_mode != "night_gain_override"
        and not (np.isfinite(fit_quality_r2) and fit_quality_r2 >= float(day_glue_min_r2)
                 and np.isfinite(slope) and slope > 0.0)
    )

    if np.any(np.isfinite(analog_scaled)) and not guard_failed:
        w = cosine_taper_weight(r, blend_r1_used, blend_r2_used)
        hi_mask = sig_mask & np.isfinite(photon_toggle) & (photon_toggle > float(max_toggle_rate))
        lo_mask = sig_mask & np.isfinite(photon_toggle) & (photon_toggle < float(min_toggle_rate))
        w[hi_mask] = 0.0  # above upper toggle: scaled analog
        w[lo_mask] = 1.0  # below lower toggle: photon counting
        glued_profile = (1.0 - w) * analog_scaled + w * photon_dt_mhz
    else:
        w = np.ones_like(r, dtype=float)
        glued_profile = photon_dt_mhz.copy()

    # ── Analog saturation (see SAT_* above) ─────────────────────────────────
    saturation_state = np.zeros(r.shape, dtype=np.int8)
    overload_peak_m = np.nan
    n_sat_replaced = n_sat_invalid = n_sat_suspect = 0
    if saturation_handling and np.any(w < 1.0):
        clipped = (np.asarray(saturation_mask, bool) if saturation_mask is not None
                   else np.zeros(r.shape, bool))
        recovering = np.zeros(r.shape, bool)
        if np.isfinite(bg_pretrigger_analog_mv):
            cb = glue_cloud_base_m(r, analog_raw, bg_analog_mv=float(bg_pretrigger_analog_mv),
                                   analog_noise_mv=float(analog_noise_mv))
            if np.isfinite(cb):
                win = (r >= cb) & (r <= cb + SAT_PEAK_SEARCH_M) & np.isfinite(analog_raw)
                if win.any():
                    overload_peak_m = float(r[win][np.argmax(analog_raw[win])])
                    recovering = r > overload_peak_m
        uses_analog = sig_mask & (w < 1.0)
        photon_ok = np.isfinite(photon_rate_mhz) & (photon_rate_mhz <= SAT_PHOTON_VALID_MAX_MHZ)
        bad_analog = uses_analog & (clipped | recovering)
        repl = bad_analog & photon_ok
        invalid = uses_analog & clipped & ~photon_ok
        suspect = bad_analog & ~clipped & ~photon_ok
        glued_profile = np.where(repl, photon_dt_mhz, glued_profile)
        saturation_state[repl] = SAT_REPLACED_BY_PHOTON
        saturation_state[invalid] = SAT_INVALID
        saturation_state[suspect] = SAT_SUSPECT
        if mask_saturated_invalid:
            glued_profile = np.where(invalid, np.nan, glued_profile)
        n_sat_replaced, n_sat_invalid, n_sat_suspect = int(repl.sum()), int(invalid.sum()), int(suspect.sum())

    # Photon counting beyond the dead-time model, where the profile uses it (w > 0).
    beyond_dt = (sig_mask & (w > 0.0) & np.isfinite(photon_rate_mhz)
                 & (photon_rate_mhz * float(dead_time_ns) * 1e-3 >= DT_VALID_MAX_FRACTION))
    if saturation_handling and beyond_dt.any():
        glued_profile = np.where(beyond_dt, np.nan, glued_profile)
        saturation_state[beyond_dt] = SAT_DEADTIME_INVALID
    n_dt_invalid = int(beyond_dt.sum()) if saturation_handling else 0

    bg_glued = float(bg_pretrigger_photon_mhz)
    glued_bgsub = glued_profile - bg_glued

    # ── Afterpulse correction (right after BG subtraction) ──────────────────
    # NRB = [(Raw·DT) − Afterpulse − BG] / [Overlap · Energy]  (SigmaMPL form)
    # Afterpulse is a detector-side artifact: photo-electrons trapped in PMT
    # dynodes are released later in time, producing a range-dependent
    # "ghost signal" that must be subtracted before geometric corrections.
    afterpulse_applied = False
    glued_ap = glued_bgsub
    if afterpulse_A_R is not None:
        A_arr = np.asarray(afterpulse_A_R, dtype=float)
        if A_arr.shape != glued_bgsub.shape:
            raise ValueError(
                f"afterpulse_A_R shape {A_arr.shape} does not match signal shape "
                f"{glued_bgsub.shape}; supply A(R) on the same range grid."
            )
        glued_ap = glued_bgsub - A_arr
        afterpulse_applied = True

    # ── Overlap correction (after afterpulse, before R² range correction) ──
    # P_corrected(R) = (P(R) - BG - A(R)) / O(R) ;  NaN where O(R) < O_min so
    # that near-range noise isn't amplified to meaningless values.
    overlap_applied = False
    overlap_first_trust_m = np.nan
    glued_oc = glued_ap
    if overlap_O_R is not None:
        O_arr = np.asarray(overlap_O_R, dtype=float)
        if O_arr.shape != glued_ap.shape:
            raise ValueError(
                f"overlap_O_R shape {O_arr.shape} does not match signal shape "
                f"{glued_ap.shape}; supply O(R) on the same range grid."
            )
        trust_mask = (O_arr >= float(overlap_O_min)) & np.isfinite(O_arr)
        glued_oc = np.where(
            trust_mask,
            glued_ap / np.maximum(O_arr, 1e-12),
            np.nan,
        )
        overlap_applied = True
        # Record the smallest R where O first crosses O_min (informational)
        if np.any(trust_mask):
            overlap_first_trust_m = float(r[trust_mask].min())

    nrb_1st = glued_oc * (r ** 2)
    energy_j = float(energy_mj) * 1e-3
    if not np.isfinite(energy_j) or energy_j <= 0:
        raise ValueError("energy_mj must be > 0")
    nrb_final = nrb_1st / energy_j

    # ── below full overlap the profile is not a measurement of the atmosphere ──
    # Drop it before normalising, otherwise the normalising maximum can itself
    # come from a bin the telescope never fully saw.
    below_overlap = np.zeros_like(r, dtype=bool)
    if np.isfinite(min_range_m) and float(min_range_m) > 0:
        below_overlap = r < float(min_range_m)
        nrb_final = np.where(below_overlap, np.nan, nrb_final)
        nrb_1st = np.where(below_overlap, np.nan, nrb_1st)

    max_nrb = float(np.nanmax(nrb_final)) if np.any(np.isfinite(nrb_final)) else np.nan
    if np.isfinite(max_nrb) and max_nrb > 0:
        nrb_norm = nrb_final / max_nrb
    else:
        nrb_norm = np.full_like(nrb_final, np.nan, dtype=float)

    qc: Dict[str, float] = {
        "bin_shift_bins_software": 0.0,
        "bin_shift_bins_python": 0.0,
        "slope": float(slope) if np.isfinite(slope) else np.nan,
        "offset": float(offset) if np.isfinite(offset) else np.nan,
        "fit_quality_r2": float(fit_quality_r2) if np.isfinite(fit_quality_r2) else np.nan,
        "fit_rmse": float(fit_rmse) if np.isfinite(fit_rmse) else np.nan,
        "n_toggle_points": float(n_fit),
        "glue_fit_mode": fit_mode,
        "glue_cloud_base_m": float(glue_cloud_m),
        "bg_glued": float(bg_glued),
        "energy_mj": float(energy_mj),
        "sig_start_m": float(sig_start_m),
        "sig_end_m": float(sig_end_m),
        "min_toggle_rate": float(min_toggle_rate),
        "max_toggle_rate": float(max_toggle_rate),
        "blend_r1_used_m": float(blend_r1_used),
        "blend_r2_used_m": float(blend_r2_used),
        "auto_blend_enabled": 1.0 if bool(auto_blend) else 0.0,
        "auto_blend_ok": float(auto_ok),
        "blend_r1_m_auto": float(blend_r1_used) if auto_ok else np.nan,
        "blend_r2_m_auto": float(blend_r2_used) if auto_ok else np.nan,
        "peak_rate_mhz": float(auto_out.get("peak_rate_mhz", np.nan)),
        "peak_range_m": float(auto_out.get("peak_range_m", np.nan)),
        "cross_max_toggle_m": float(auto_out.get("cross_max_toggle_m", np.nan)),
        "cross_min_toggle_m": float(auto_out.get("cross_min_toggle_m", np.nan)),
        "cross_max_toggle_idx": float(auto_out.get("cross_max_toggle_idx", np.nan)),
        "cross_min_toggle_idx": float(auto_out.get("cross_min_toggle_idx", np.nan)),
        "min_range_m": float(min_range_m),
        "bins_below_full_overlap": float(np.count_nonzero(below_overlap)),
        "overlap_applied": 1.0 if overlap_applied else 0.0,
        "overlap_o_min": float(overlap_O_min) if overlap_applied else np.nan,
        "overlap_first_trust_range_m": float(overlap_first_trust_m) if overlap_applied else np.nan,
        "afterpulse_applied": 1.0 if afterpulse_applied else 0.0,
        "exclude_saturated": 1.0 if (exclude_saturated and saturation_mask is not None) else 0.0,
        "saturated_bins_excluded": float(n_saturated_excluded),
        "overload_peak_m": float(overload_peak_m),
        "sat_bins_replaced": float(n_sat_replaced),
        "sat_bins_invalid": float(n_sat_invalid),
        "sat_bins_suspect": float(n_sat_suspect),
        "deadtime_invalid_bins": float(n_dt_invalid),
    }
    inter = {
        "saturation_state": saturation_state,
        "analog_raw_mV": analog_raw,
        "photon_raw_mhz": photon_rate_mhz,
        "photon_shifted_mhz": photon_shifted,
        "photon_dt_mhz": photon_dt_mhz,
        "analog_scaled_mhz": analog_scaled,
        "blend_weight": w,
        "glued_profile_mhz": glued_profile,
        "glued_bgsub_mhz": glued_bgsub,
        "glued_afterpulse_corr_mhz": glued_ap,
        "afterpulse_A_R": (np.asarray(afterpulse_A_R, dtype=float)
                           if afterpulse_A_R is not None else np.full_like(r, np.nan, dtype=float)),
        "glued_overlap_corr_mhz": glued_oc,
        "overlap_O_R": (np.asarray(overlap_O_R, dtype=float)
                        if overlap_O_R is not None else np.full_like(r, np.nan, dtype=float)),
        "nrb_1st": nrb_1st,
        "nrb_final": nrb_final,
        "nrb_norm": nrb_norm,
        "below_full_overlap": below_overlap,
    }
    if guard_failed:
        glue_mode_text = "day_glue_guard_failed_photon_only"
    elif gluing_mode_l == "photon_only":
        glue_mode_text = "photon_only_no_glue"
    elif auto_ok:
        glue_mode_text = "threshold_crossing_cosine_bgsub" if _bgsub else "threshold_crossing_cosine"
    else:
        glue_mode_text = "manual_cosine_fallback_bgsub" if _bgsub else "manual_cosine_fallback"
    qc_text: Dict[str, float | str] = {
        "shift_mode": "disabled_zero",
        "fit_mode_text": fit_mode,
        "glue_mode_text": glue_mode_text,
        "gluing_mode": gluing_mode_l,
    }
    return nrb_norm, {**qc, **qc_text}, inter


# -----------------------------------------------------------------------------
# Profile-level API
# -----------------------------------------------------------------------------

def build_single_profile(
    path: Path,
    *,
    dr_m: float = 3.75,
    dead_time_ns: float = DEFAULT_DEAD_TIME_NS,
    bg_mode: str = "pretrigger",
    bg_start_m: float = 0.0,
    bg_end_m: float = 3750.0,
    ray_fit_rmin_m: float = 4000.0,
    ray_fit_rmax_m: float = 6000.0,
    ray_fit_sigma_gate: float = 3.0,
    pretrigger_bins: int = 1024,
    first_signal_bin: Optional[int] = None,
    first_signal_range_m: float = 3.75,
    blend_r1_m: float = 1200.0,
    blend_r2_m: float = 1800.0,
    shift_mode: str = "manual",
    bin_shift_bins: int = 0,
    onset_start_m: float = 3500.0,
    onset_end_m: float = 4000.0,
    onset_smooth_bins: int = 5,
    sig_start_m: float = 0.0,
    sig_end_m: float = 15000.0,
    min_toggle_rate: float = NIGHT_MIN_TOGGLE_MHZ,
    max_toggle_rate: float = NIGHT_MAX_TOGGLE_MHZ,
    auto_toggle_selector: bool = True,
    day_min_toggle_rate: float = 75.0,
    day_max_toggle_rate: float = 130.0,
    toggle_bg_switch_threshold_mhz: float = 10.0,
    pretrigger_trim_bins: int = 24,
    energy_mj: float = 25.0,
    auto_blend: bool = True,
    blend_search_start_m: Optional[float] = None,
    blend_search_end_m: Optional[float] = None,
    blend_window_m: float = 300.0,
    blend_step_bins: int = 5,
    blend_r2_threshold: float = 0.985,
    blend_min_points: int = 25,
    blend_norm_rmse_max: float = 0.12,
    blend_cluster_min_m: Optional[float] = None,
    gluing_mode: str = "auto",
    min_range_m: float = DEFAULT_MIN_RANGE_M,
    overlap_O_R: Optional[np.ndarray] = None,
    overlap_O_min: float = 0.1,
    afterpulse_A_R: Optional[np.ndarray] = None,
    channel: str = "parallel",
    exclude_saturated: bool = False,
    glue_fit: str = "robust",
    glue_gain_override: Optional[float] = None,
    saturation_handling: bool = True,
    mask_saturated_invalid: bool = False,
    force_photon_only: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    raw_df = read_tr40_dat_ascii(
        path,
        dr_m=dr_m,
        trim_trailing_zeros=True,
        pretrigger_bins=pretrigger_bins,
        first_signal_bin=first_signal_bin,
        first_signal_range_m=first_signal_range_m,
        channel=channel,
    )
    r = raw_df["range_m"].to_numpy(float)
    analog = raw_df["analog_mV"].to_numpy(float)
    photon = raw_df["photon_MHz"].to_numpy(float)
    photon_stderr = raw_df["photon_stderr_MHz"].to_numpy(float)
    # Per-bin saturation flag (overflow>0) from the raw file; ASCII exports lack
    # it, so the column is all-zeros there and the mask is a no-op.
    if "overflow" in raw_df.columns:
        saturation_mask = raw_df["overflow"].to_numpy(float) > 0.0
    else:
        saturation_mask = np.zeros_like(r, dtype=bool)
    dr_eff = float(np.nanmedian(np.diff(r))) if len(r) >= 2 else float(dr_m)
    bin_width_ns = bin_width_ns_from_dr(dr_eff)

    bg_mode_l = str(bg_mode).strip().lower()
    if bg_mode_l not in ("pretrigger", "fixed", "far_range", "rayleigh_fit"):
        raise ValueError(
            f"Unknown bg_mode: {bg_mode!r}. Use 'pretrigger', 'fixed', "
            "'far_range', or 'rayleigh_fit'."
        )

    ray_fit_info: Dict[str, float] = {}
    # Analog background / noise for the robust glue gain; the Rayleigh-fit mode
    # has no analog background, so the glue falls back to least squares there.
    bg_pre_analog_mv = np.nan
    analog_noise_mv = np.nan
    if bg_mode_l == "pretrigger":
        if int(pretrigger_bins) <= 0:
            raise ValueError("bg_mode='pretrigger' requires pretrigger_bins > 0.")
        _bg_a_pre, bg_p_pre_mhz = extract_pretrigger_background(
            path, pretrigger_bins=pretrigger_bins, channel=channel)
        bg_a_pre_trim = trim_pretrigger_tail(np.asarray(_bg_a_pre, float), pretrigger_trim_bins)
        bg_pre_analog_mv = float(np.nanmean(bg_a_pre_trim)) if np.size(bg_a_pre_trim) else np.nan
        analog_noise_mv = float(np.nanstd(bg_a_pre_trim)) if np.size(bg_a_pre_trim) > 1 else np.nan
        bg_p_pre_trim_mhz = trim_pretrigger_tail(bg_p_pre_mhz, pretrigger_trim_bins)
        bg_pre_photon_dt = float(np.nanmean(dead_time_correct_mhz(bg_p_pre_trim_mhz, dead_time_ns)))
        bg_window_start_m_used = 0.0
        bg_window_end_m_used = float(pretrigger_bins) * float(dr_m)
    elif bg_mode_l == "rayleigh_fit":
        # Fit the (dead-time-corrected) photon signal against the molecular signal
        # shape in an aerosol-free window; the intercept is the background. A 3-sigma
        # gate keeps a clean profile from being over-subtracted (daytime robustness).
        photon_dt_all = dead_time_correct_mhz(photon, dead_time_ns)
        ray_fit_info = rayleigh_fit_background(
            r, photon_dt_all,
            fit_rmin_m=ray_fit_rmin_m, fit_rmax_m=ray_fit_rmax_m,
            sigma_gate=ray_fit_sigma_gate,
        )
        bg_pre_photon_dt = float(ray_fit_info["background"])
        bg_window_start_m_used = float(ray_fit_rmin_m)
        bg_window_end_m_used = float(ray_fit_rmax_m)
    else:
        if bg_mode_l == "fixed":
            if not (np.isfinite(bg_start_m) and np.isfinite(bg_end_m) and float(bg_end_m) > float(bg_start_m)):
                raise ValueError(
                    "bg_mode='fixed' requires finite bg_start_m and bg_end_m with bg_end_m > bg_start_m (meters)."
                )
            bg_lo = float(bg_start_m)
            bg_hi = float(bg_end_m)
        else:  # far_range
            rmax_signal = float(np.nanmax(r)) if np.any(np.isfinite(r)) else np.nan
            if not np.isfinite(rmax_signal) or rmax_signal <= 0:
                raise ValueError("bg_mode='far_range' could not determine rmax from signal range.")
            bg_lo = 0.88 * rmax_signal
            bg_hi = 0.98 * rmax_signal
        bg_mask = (r >= bg_lo) & (r <= bg_hi) & np.isfinite(photon)
        if int(np.sum(bg_mask)) < 1:
            raise ValueError(
                f"bg_mode={bg_mode_l!r}: no valid bins in BG window [{bg_lo:.1f}, {bg_hi:.1f}] m."
            )
        bg_pre_photon_dt = float(np.nanmean(dead_time_correct_mhz(photon[bg_mask], dead_time_ns)))
        bg_pre_analog_mv = float(np.nanmean(analog[bg_mask]))
        analog_noise_mv = float(np.nanstd(analog[bg_mask]))
        bg_window_start_m_used = bg_lo
        bg_window_end_m_used = bg_hi
    toggle_sel = select_toggle_rates(
        bg_pre_photon_dt,
        auto_toggle_selector=auto_toggle_selector,
        night_min_toggle_rate=min_toggle_rate,
        night_max_toggle_rate=max_toggle_rate,
        day_min_toggle_rate=day_min_toggle_rate,
        day_max_toggle_rate=day_max_toggle_rate,
        bg_switch_threshold_mhz=toggle_bg_switch_threshold_mhz,
    )
    min_toggle_used = float(toggle_sel["min_toggle_rate_selected"])
    max_toggle_used = float(toggle_sel["max_toggle_rate_selected"])

    # gluing_mode "auto_day_night": pick the glue per PROFILE from the pretrigger
    # background. In daylight the solar pedestal alone (170-260 MHz here) already
    # pushes the photon channel past the dead-time model's validity (~1/tau_d =
    # 326 MHz), so no valid analog<->photon overlap window exists — the fit then
    # falls back to all-bins and produces a wrong scale. Photon-only is the honest
    # choice by day; at night the near field IS photon-saturated, so glue is needed.
    gluing_mode_eff = str(gluing_mode).strip().lower()
    day_night_pick = ""
    if gluing_mode_eff in ("auto_day_night", "day_night"):
        is_day = (np.isfinite(bg_pre_photon_dt)
                  and bg_pre_photon_dt > float(toggle_bg_switch_threshold_mhz))
        # Daytime: attempt a BG-subtracted glue (keeps the still-linear analog at
        # dawn/dusk); the r² guard inside compute_nrb_reference_glue drops back to
        # photon-only when the analog has degraded (full daylight). Night: normal glue.
        gluing_mode_eff = "auto_bgsub_guarded" if is_day else "auto"
        day_night_pick = ("day_glue_bgsub" if is_day else "night_glue")
    if force_photon_only:
        # Caller found the analog unusable for this channel (PMT over-current).
        gluing_mode_eff = "photon_only"
    gluing_mode = gluing_mode_eff

    nrb_norm, qc, inter = compute_nrb_reference_glue(
        r,
        analog,
        photon,
        dead_time_ns=dead_time_ns,
        sig_start_m=sig_start_m,
        sig_end_m=sig_end_m,
        min_toggle_rate=min_toggle_used,
        max_toggle_rate=max_toggle_used,
        energy_mj=energy_mj,
        bg_pretrigger_photon_mhz=bg_pre_photon_dt,
        auto_blend=auto_blend,
        blend_r1_m=blend_r1_m,
        blend_r2_m=blend_r2_m,
        blend_search_start_m=blend_search_start_m,
        blend_search_end_m=blend_search_end_m,
        blend_window_m=blend_window_m,
        blend_step_bins=blend_step_bins,
        blend_r2_threshold=blend_r2_threshold,
        blend_min_points=blend_min_points,
        blend_norm_rmse_max=blend_norm_rmse_max,
        blend_cluster_min_m=blend_cluster_min_m,
        gluing_mode=gluing_mode,
        min_range_m=min_range_m,
        overlap_O_R=overlap_O_R,
        overlap_O_min=overlap_O_min,
        afterpulse_A_R=afterpulse_A_R,
        saturation_mask=saturation_mask,
        exclude_saturated=exclude_saturated,
        glue_fit=glue_fit,
        bg_pretrigger_analog_mv=bg_pre_analog_mv,
        analog_noise_mv=analog_noise_mv,
        glue_gain_override=glue_gain_override,
        saturation_handling=saturation_handling,
        mask_saturated_invalid=mask_saturated_invalid,
    )

    out = raw_df[["range_m", "source_bin_index", "analog_mV", "photon_MHz"]].copy()
    out["photon_shifted_MHz"] = inter["photon_shifted_mhz"]
    out["photon_deadtime_corr_MHz"] = inter["photon_dt_mhz"]
    out["analog_scaled_MHz"] = inter["analog_scaled_mhz"]
    out["blend_weight"] = inter["blend_weight"]
    out["glued_profile_MHz"] = inter["glued_profile_mhz"]
    out["glued_bgsub_MHz"] = inter["glued_bgsub_mhz"]
    out["glued_afterpulse_corr_MHz"] = inter["glued_afterpulse_corr_mhz"]
    out["afterpulse_A_R"] = inter["afterpulse_A_R"]
    out["glued_overlap_corr_MHz"] = inter["glued_overlap_corr_mhz"]
    out["overlap_O_R"] = inter["overlap_O_R"]
    out["nrb_final"] = inter["nrb_final"]
    out["nrb"] = inter["nrb_norm"]
    out["below_full_overlap"] = inter["below_full_overlap"]

    # ── Signal-to-noise ratio (photon channel) ──────────────────────────────
    # SNR = (dead-time-corrected photon − BG) / dead-time-corrected stderr.
    # Per the Licel manual §9.3 the file's stderr column is the standard error of
    # the mean σ_µ = s/√N of the RAW photon rate. The dead-time correction
    # N_true = N/(1 − N·τ) is non-linear, so its error propagates as
    #   σ_corr = σ_raw · |dN_true/dN| = σ_raw / (1 − N·τ)² .
    # Numerator and denominator must refer to the SAME (corrected) quantity;
    # correcting only the numerator overstated SNR in the near field.
    # Net effect: SNR_corr = (1 − N·τ)·SNR_raw — negligible far-field (N·τ→0),
    # a small honest reduction near field where correction amplifies noise.
    bg_for_snr = float(qc.get("bg_glued", np.nan))
    with np.errstate(divide="ignore", invalid="ignore"):
        dt_denom = 1.0 - photon * float(dead_time_ns) * 1e-3
        dt_denom = np.where(np.abs(dt_denom) < 1e-12, np.nan, dt_denom)
        photon_stderr_dt = photon_stderr / (dt_denom ** 2)
        sig_bgsub = inter["photon_dt_mhz"] - bg_for_snr
        snr = np.where(
            (photon_stderr_dt > 0) & np.isfinite(photon_stderr_dt),
            sig_bgsub / photon_stderr_dt, np.nan,
        )
    if np.any(inter["below_full_overlap"]):
        snr = np.where(inter["below_full_overlap"], np.nan, snr)
    out["photon_stderr_MHz"] = photon_stderr           # raw σ_µ from the file (unchanged)
    out["photon_stderr_dt_MHz"] = photon_stderr_dt      # dead-time-propagated σ_µ
    out["snr"] = snr
    out["saturation_state"] = inter["saturation_state"]

    # Analog level checks (PMT manual §5.1-5.2): the pretrigger analog level is the
    # dark offset plus the DC from sky light; the peak is judged against the range.
    analog_range_mv = read_analog_input_range_mv(path, channel)
    in_sig = (r >= float(sig_start_m)) & (r <= float(sig_end_m)) & np.isfinite(analog)
    analog_peak_mv = (float(np.max(analog[in_sig] - bg_pre_analog_mv))
                      if np.isfinite(bg_pre_analog_mv) and in_sig.any() else np.nan)
    peak_over_half = (float(analog_peak_mv > ANALOG_PEAK_MAX_FRACTION * analog_range_mv)
                      if np.isfinite(analog_peak_mv) and np.isfinite(analog_range_mv) else np.nan)

    meta: Dict[str, float] = {
        "bg_analog_mv": float(bg_pre_analog_mv),
        "analog_noise_mv": float(analog_noise_mv),
        "analog_peak_mv": analog_peak_mv,
        "analog_range_mv": float(analog_range_mv),
        "analog_peak_over_half_range": peak_over_half,
        "bin_spacing_m": dr_eff,
        "bin_width_ns": float(bin_width_ns),
        "bg_mode_used": bg_mode_l,
        "bg_start_m_used": float(bg_window_start_m_used),
        "bg_end_m_used": float(bg_window_end_m_used),
        "pretrigger_bins": int(pretrigger_bins),
        "first_signal_bin": int(first_signal_bin if first_signal_bin is not None else pretrigger_bins + 1),
        "first_signal_range_m": float(first_signal_range_m),
        "shift_mode": "disabled_zero",
        "toggle_mode": str(toggle_sel.get("toggle_mode_text", "")),
        "fit_mode": str(qc.get("fit_mode_text", "")),
        "glue_mode": str(qc.get("glue_mode_text", "")),
        "gluing_mode": str(qc.get("gluing_mode", "auto")),
        "day_night_glue_pick": day_night_pick,
        "bin_shift_bins_software": 0.0,
        "bin_shift_bins_python": 0.0,
        "sig_start_m": float(sig_start_m),
        "sig_end_m": float(sig_end_m),
        "min_toggle_rate_input": float(min_toggle_rate),
        "max_toggle_rate_input": float(max_toggle_rate),
        "min_toggle_rate": float(min_toggle_used),
        "max_toggle_rate": float(max_toggle_used),
        "day_min_toggle_rate": float(day_min_toggle_rate),
        "day_max_toggle_rate": float(day_max_toggle_rate),
        "toggle_bg_switch_threshold_mhz": float(toggle_bg_switch_threshold_mhz),
        "pretrigger_trim_bins": int(pretrigger_trim_bins),
        "bg_pretrigger_photon_dt_trimmed_mhz": float(bg_pre_photon_dt),
        "ray_fit_background_mhz": float(ray_fit_info.get("background", np.nan)),
        "ray_fit_b_raw_mhz": float(ray_fit_info.get("b_raw", np.nan)),
        "ray_fit_b_sigma_mhz": float(ray_fit_info.get("b_sigma", np.nan)),
        "ray_fit_r2": float(ray_fit_info.get("r2", np.nan)),
        "ray_fit_significant": 1.0 if ray_fit_info.get("significant") else 0.0,
        "blend_r1_m_manual": float(blend_r1_m),
        "blend_r2_m_manual": float(blend_r2_m),
        "blend_r1_used_m": float(qc["blend_r1_used_m"]),
        "blend_r2_used_m": float(qc["blend_r2_used_m"]),
        "slope": float(qc["slope"]),
        "offset": float(qc["offset"]),
        "fit_quality_r2": float(qc["fit_quality_r2"]),
        "fit_rmse": float(qc["fit_rmse"]),
        "n_toggle_points": int(round(qc["n_toggle_points"])),
        "glue_fit_mode": str(qc.get("glue_fit_mode", "")),
        "glue_cloud_base_m": float(qc.get("glue_cloud_base_m", np.nan)),
        "overload_peak_m": float(qc.get("overload_peak_m", np.nan)),
        "sat_bins_replaced": float(qc.get("sat_bins_replaced", 0.0)),
        "sat_bins_invalid": float(qc.get("sat_bins_invalid", 0.0)),
        "sat_bins_suspect": float(qc.get("sat_bins_suspect", 0.0)),
        "deadtime_invalid_bins": float(qc.get("deadtime_invalid_bins", 0.0)),
        "bg_glued": float(qc["bg_glued"]),
        "energy_mj": float(energy_mj),
        "auto_blend": bool(auto_blend),
        "auto_blend_ok": float(qc["auto_blend_ok"]),
        "blend_r1_m_auto": float(qc["blend_r1_m_auto"]),
        "blend_r2_m_auto": float(qc["blend_r2_m_auto"]),
        "peak_rate_mhz": float(qc["peak_rate_mhz"]),
        "peak_range_m": float(qc["peak_range_m"]),
        "cross_max_toggle_m": float(qc["cross_max_toggle_m"]),
        "cross_min_toggle_m": float(qc["cross_min_toggle_m"]),
        "cross_max_toggle_idx": float(qc["cross_max_toggle_idx"]),
        "cross_min_toggle_idx": float(qc["cross_min_toggle_idx"]),
        "min_range_m": float(qc.get("min_range_m", 0.0)),
        "bins_below_full_overlap": float(qc.get("bins_below_full_overlap", 0.0)),
        "overlap_applied": float(qc["overlap_applied"]),
        "overlap_o_min": float(qc["overlap_o_min"]),
        "overlap_first_trust_range_m": float(qc["overlap_first_trust_range_m"]),
        "afterpulse_applied": float(qc["afterpulse_applied"]),
        "exclude_saturated": float(qc["exclude_saturated"]),
        "saturated_bins_excluded": float(qc["saturated_bins_excluded"]),
    }
    # Trusted range = farthest bin with SNR >= 3 (informational QC metric).
    m_snr3 = np.isfinite(snr) & (snr >= 3.0) & (r > 0)
    meta["trusted_range_snr3_m"] = float(np.nanmax(r[m_snr3])) if np.any(m_snr3) else np.nan
    meta["snr_max"] = float(np.nanmax(snr)) if np.any(np.isfinite(snr)) else np.nan
    return out, meta


# -----------------------------------------------------------------------------
# Signal-quality (SNR) gating
# -----------------------------------------------------------------------------
# "Signal-quality-first": above the SNR-trusted range the NRB is pure noise x R^2
# (no real signal), so a normalise-by-global-max lands the reference on a far-range
# noise spike and squashes the real boundary layer. Gating masks the low-SNR bins
# (blank, not shown as signal) and normalises within the trusted region so the BL
# peak sits near 1.0. Default OFF everywhere → existing results unchanged.

SNR_SMOOTH_BINS = 15   # rolling window for the trusted-range walk (~50 m at 3.75 m bins)


def _rolling_median(a: np.ndarray, win: int) -> np.ndarray:
    """Centered rolling median, NaN-aware, same length as `a`."""
    win = max(1, int(win))
    if win <= 1:
        return np.asarray(a, float)
    s = pd.Series(np.asarray(a, float))
    return s.rolling(win, center=True, min_periods=max(3, win // 2)).median().to_numpy()


def snr_trusted_top(r, snr, snr_min: float = 3.0, smooth_bins: int = SNR_SMOOTH_BINS) -> float:
    """Contiguous trusted-range top from a SMOOTHED SNR profile.

    Walks UP from the peak of the smoothed SNR (the signal core) until the
    smoothed SNR first drops below snr_min. Smoothing (rolling median) is the
    key: daytime noise has ~25% of bins randomly exceeding 3 sigma, so a raw
    per-bin criterion keeps a spray of isolated noise bins far aloft; the median
    ignores those single-bin spikes, so the top lands at the real boundary-layer
    (or sustained cloud) top. Returns metres, or NaN if nothing is trusted."""
    r = np.asarray(r, float)
    snr = np.asarray(snr, float)
    valid = np.isfinite(snr) & np.isfinite(r)
    if not valid.any():
        return float("nan")
    sm = _rolling_median(np.where(valid, snr, np.nan), smooth_bins)
    ok = np.isfinite(sm) & (sm >= float(snr_min))
    if not ok.any():
        return float("nan")
    core = int(np.nanargmax(np.where(np.isfinite(sm), sm, -np.inf)))
    if not ok[core]:
        return float("nan")
    top = float(r[core])
    for i in range(core, len(r)):
        if not ok[i]:
            break
        top = float(r[i])
    return top


SNR_NORM_CAP_M = 6000.0   # lower-troposphere cap for the normalisation reference


def snr_gate_nrb(r, nrb_final, snr, snr_min: float = 3.0,
                 *, normalize_within_trusted: bool = True,
                 norm_cap_m: float = SNR_NORM_CAP_M,
                 mask_above_trusted: bool = True):
    """Return a 0-1 NRB profile whose NORMALISATION is anchored to the boundary
    layer (not a far-range R² noise spike), keyed to the CONTIGUOUS smoothed
    SNR-trusted top (see snr_trusted_top).

    • NORMALISE — by the max within the trusted top AND the lower troposphere
      (r <= min(top, norm_cap_m)); the cap guards against a far detector artifact
      when the trusted top runs high at night. Anchors the boundary layer near 1.0.
    • MASK (``mask_above_trusted``) — when True (default) everything ABOVE the
      trusted top is set NaN, a clean cutoff for a compact daytime view. When
      **False** the FULL profile is kept (only the normalisation reference is
      confined to the trusted/lower-troposphere window) so the whole curve stays
      visible for a full-range overlay (e.g. Prototype vs Mini-MPL in Step 5) —
      the boundary layer sits near 1.0 and any far-range noise simply runs off the
      top of a 0-1 axis instead of the line being cut short.

    Returns (nrb_norm, trusted_top_m)."""
    r = np.asarray(r, float)
    nrb = np.asarray(nrb_final, float)
    snr = np.asarray(snr, float)
    top = snr_trusted_top(r, snr, snr_min)

    # Normalisation reference window (max → 1.0):
    #  • masked view  : within the trusted top AND the lower-troposphere cap, so
    #    the visible (below-top) profile peaks at 1.0.
    #  • unmasked view: the lower-troposphere cap alone (r <= norm_cap_m), giving a
    #    predictable boundary-layer peak of 1.0 regardless of a low trusted top —
    #    the far-range R² noise then simply runs off the top of a 0-1 axis.
    if normalize_within_trusted:
        if mask_above_trusted and np.isfinite(top):
            ref = (r <= top) & (r <= float(norm_cap_m)) & np.isfinite(nrb)
        else:
            ref = (r <= float(norm_cap_m)) & np.isfinite(nrb)
        if not ref.any():
            ref = np.isfinite(nrb)
        mx = float(np.nanmax(nrb[ref])) if ref.any() else float("nan")
    else:
        mx = float(np.nanmax(nrb)) if np.any(np.isfinite(nrb)) else float("nan")

    if mask_above_trusted:
        if not np.isfinite(top):
            return np.full_like(nrb, np.nan), float("nan")
        out = np.where(r <= top, nrb, np.nan)
    else:
        out = nrb.copy()

    if np.isfinite(mx) and mx > 0:
        nrb_norm = out / mx
    else:
        nrb_norm = np.full_like(nrb, np.nan)
    return nrb_norm, top


# -----------------------------------------------------------------------------
# Timestamp helpers / daily builder
# -----------------------------------------------------------------------------

def parse_time_from_filename(name: str) -> Optional[Tuple[int, int]]:
    patterns = [
        r"(?<!\d)(\d{2})[.:_-](\d{2})(?!\d)",
        r"T(\d{2})(\d{2})(?!\d)",
    ]
    for pat in patterns:
        matches = list(re.finditer(pat, name))
        if not matches:
            continue
        m = matches[-1]
        hh, mm = int(m.group(1)), int(m.group(2))
        if 0 <= hh <= 23 and 0 <= mm <= 59:
            return hh, mm
    return None


def parse_timestamp_from_filename(name: str, date_str: Optional[str] = None) -> Optional[pd.Timestamp]:
    hits12 = re.findall(r"(\d{12})", name)
    for token in reversed(hits12):
        ts = pd.to_datetime(token, format="%Y%m%d%H%M", errors="coerce")
        if pd.notna(ts):
            return pd.Timestamp(ts)

    if date_str:
        t = parse_time_from_filename(name)
        if t is not None:
            return make_timestamp(date_str, t[0], t[1])
    return None


def make_timestamp(date_str: str, hh: int, mm: int) -> pd.Timestamp:
    base = pd.to_datetime(date_str).normalize()
    return base + pd.Timedelta(hours=hh, minutes=mm)


def _parse_start_time_to_minutes(start_time: Optional[str]) -> Optional[int]:
    if start_time is None:
        return None
    s = str(start_time).strip()
    if not s:
        return None
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", s)
    if not m:
        raise ValueError("Start time must be in HH:MM format.")
    hh = int(m.group(1))
    mm = int(m.group(2))
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        raise ValueError("Start time must be in HH:MM format.")
    return hh * 60 + mm


def collect_actual_timestamps(
    folder: Path,
    *,
    pattern: str,
    date_str: Optional[str] = None,
    start_time: Optional[str] = None,
    recursive: bool = False,
    logger: Optional[Callable[[str], None]] = None,
) -> Tuple[List[Tuple[pd.Timestamp, Path]], List[Dict[str, object]]]:
    files = glob_lidar_files(folder, pattern, recursive=recursive)
    if not files:
        raise FileNotFoundError(f"No files found in {folder} with pattern: {pattern}")

    date_filter = pd.to_datetime(date_str).normalize() if str(date_str).strip() else None
    start_min_total = _parse_start_time_to_minutes(start_time)

    file_map: Dict[pd.Timestamp, Path] = {}
    qc_rows: List[Dict[str, object]] = []

    for f in files:
        ts = parse_timestamp_from_filename(f.name, date_str=date_str)
        if ts is None:
            ts = parse_licel_raw_timestamp(f.name)   # extensionless Licel raw files
        if ts is None:
            qc_rows.append({"file": f.name, "time": pd.NaT, "status": "skip_no_timestamp"})
            if logger:
                logger(f"Skip (no timestamp): {f.name}")
            continue

        if date_filter is not None and ts.normalize() != date_filter:
            qc_rows.append({"file": f.name, "time": ts, "status": "skip_other_date"})
            continue

        if start_min_total is not None:
            ts_min_total = int(ts.hour) * 60 + int(ts.minute)
            if ts_min_total < start_min_total:
                qc_rows.append({"file": f.name, "time": ts, "status": "skip_before_start_time"})
                continue

        if ts in file_map:
            qc_rows.append({"file": f.name, "time": ts, "status": "duplicate_time_ignored"})
            continue
        file_map[ts] = f

    ordered = sorted(file_map.items(), key=lambda kv: kv[0])
    return ordered, qc_rows


def build_daily_profile_from_folder(
    folder: Path,
    *,
    date_str: str,
    pattern: str,
    out_path: Path,
    start_time: str = "",
    recursive: bool = False,
    dr_m: float = 3.75,
    dead_time_ns: float = DEFAULT_DEAD_TIME_NS,
    bg_mode: str = "pretrigger",
    bg_start_m: float = 0.0,
    bg_end_m: float = 3750.0,
    ray_fit_rmin_m: float = 4000.0,
    ray_fit_rmax_m: float = 6000.0,
    ray_fit_sigma_gate: float = 3.0,
    pretrigger_bins: int = 1024,
    first_signal_bin: Optional[int] = None,
    first_signal_range_m: float = 3.75,
    blend_r1_m: float = 1200.0,
    blend_r2_m: float = 1800.0,
    shift_mode: str = "manual",
    bin_shift_bins: int = 0,
    onset_start_m: float = 3500.0,
    onset_end_m: float = 4000.0,
    onset_smooth_bins: int = 5,
    sig_start_m: float = 0.0,
    sig_end_m: float = 15000.0,
    min_toggle_rate: float = NIGHT_MIN_TOGGLE_MHZ,
    max_toggle_rate: float = NIGHT_MAX_TOGGLE_MHZ,
    auto_toggle_selector: bool = True,
    day_min_toggle_rate: float = 75.0,
    day_max_toggle_rate: float = 130.0,
    toggle_bg_switch_threshold_mhz: float = 10.0,
    pretrigger_trim_bins: int = 24,
    energy_mj: float = 25.0,
    auto_blend: bool = True,
    blend_search_start_m: Optional[float] = None,
    blend_search_end_m: Optional[float] = None,
    blend_window_m: float = 300.0,
    blend_step_bins: int = 5,
    blend_r2_threshold: float = 0.985,
    blend_min_points: int = 25,
    blend_norm_rmse_max: float = 0.12,
    blend_cluster_min_m: Optional[float] = None,
    gluing_mode: str = "auto",
    min_range_m: float = DEFAULT_MIN_RANGE_M,
    overlap_O_R: Optional[np.ndarray] = None,
    overlap_O_min: float = 0.1,
    afterpulse_A_R: Optional[np.ndarray] = None,
    snr_gate: bool = True,
    snr_min: float = 3.0,
    channel: str = "parallel",
    exclude_saturated: bool = False,
    strict: bool = True,
    logger: Optional[Callable[[str], None]] = None,
    progress_cb: Optional[Callable[[float], None]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ordered_files, qc_rows = collect_actual_timestamps(
        folder,
        pattern=pattern,
        date_str=date_str,
        start_time=start_time,
        recursive=recursive,
        logger=logger,
    )

    if not ordered_files:
        raise ValueError("No valid .dat files found for the selected date/start time.")

    ref_r: Optional[np.ndarray] = None
    ts_list: List[pd.Timestamp] = []
    nrb_cols: List[np.ndarray] = []
    snr_cols: List[np.ndarray] = []
    total = len(ordered_files)

    for idx, (ts, f) in enumerate(ordered_files, start=1):
        if logger:
            logger(f"[{idx}/{total}] {f.name} -> {ts.strftime('%H:%M')}")
        try:
            profile_one, meta = build_single_profile(
                f,
                dr_m=dr_m,
                dead_time_ns=dead_time_ns,
                bg_mode=bg_mode,
                bg_start_m=bg_start_m,
                bg_end_m=bg_end_m,
                ray_fit_rmin_m=ray_fit_rmin_m,
                ray_fit_rmax_m=ray_fit_rmax_m,
                ray_fit_sigma_gate=ray_fit_sigma_gate,
                pretrigger_bins=pretrigger_bins,
                first_signal_bin=first_signal_bin,
                first_signal_range_m=first_signal_range_m,
                blend_r1_m=blend_r1_m,
                blend_r2_m=blend_r2_m,
                shift_mode=shift_mode,
                bin_shift_bins=bin_shift_bins,
                onset_start_m=onset_start_m,
                onset_end_m=onset_end_m,
                onset_smooth_bins=onset_smooth_bins,
                sig_start_m=sig_start_m,
                sig_end_m=sig_end_m,
                min_toggle_rate=min_toggle_rate,
                max_toggle_rate=max_toggle_rate,
                auto_toggle_selector=auto_toggle_selector,
                day_min_toggle_rate=day_min_toggle_rate,
                day_max_toggle_rate=day_max_toggle_rate,
                toggle_bg_switch_threshold_mhz=toggle_bg_switch_threshold_mhz,
                pretrigger_trim_bins=pretrigger_trim_bins,
                energy_mj=energy_mj,
                auto_blend=auto_blend,
                blend_search_start_m=blend_search_start_m,
                blend_search_end_m=blend_search_end_m,
                blend_window_m=blend_window_m,
                blend_step_bins=blend_step_bins,
                blend_r2_threshold=blend_r2_threshold,
                blend_min_points=blend_min_points,
                blend_norm_rmse_max=blend_norm_rmse_max,
                blend_cluster_min_m=blend_cluster_min_m,
                gluing_mode=gluing_mode,
                min_range_m=min_range_m,
                overlap_O_R=overlap_O_R,
                overlap_O_min=overlap_O_min,
                afterpulse_A_R=afterpulse_A_R,
                channel=channel,
                exclude_saturated=exclude_saturated,
            )
            r = profile_one["range_m"].to_numpy(float)
            snr = profile_one["snr"].to_numpy(float)
            if snr_gate:
                # Normalise within the SNR-trusted lower troposphere (instead of
                # the global-max normalise in "nrb"). mask_above_trusted=False
                # keeps the full profile visible for a full-range overlay.
                nrb, trusted_top = snr_gate_nrb(
                    r, profile_one["nrb_final"].to_numpy(float), snr, snr_min,
                    mask_above_trusted=False)
                meta["snr_gate"] = 1.0
                meta["snr_gate_min"] = float(snr_min)
                meta["snr_gate_trusted_range_m"] = float(trusted_top)
            else:
                # snr_gate off: still normalise by the max within the lower
                # troposphere (r <= SNR_NORM_CAP_M), NOT the global max — the
                # daytime global max is a far-range R^2-amplified noise spike that
                # squashes the real boundary layer. Falls back to the pre-computed
                # global-max "nrb" only if that window is empty.
                nrb_final_arr = profile_one["nrb_final"].to_numpy(float)
                cap = np.isfinite(nrb_final_arr) & (r <= SNR_NORM_CAP_M)
                if cap.any() and np.isfinite(nrb_final_arr[cap]).any():
                    mx = float(np.nanmax(nrb_final_arr[cap]))
                    nrb = (nrb_final_arr / mx if (np.isfinite(mx) and mx > 0)
                           else profile_one["nrb"].to_numpy(float))
                else:
                    nrb = profile_one["nrb"].to_numpy(float)
        except Exception as e:
            if strict:
                raise
            qc_rows.append({"file": f.name, "time": ts, "status": f"error: {e}"})
            if logger:
                logger(f"error: {e}")
            if progress_cb:
                progress_cb(100.0 * idx / total)
            continue

        if ref_r is None:
            ref_r = r.copy()
        elif len(r) != len(ref_r) or np.nanmax(np.abs(r - ref_r)) > 1e-6:
            nrb = np.interp(ref_r, r, nrb, left=np.nan, right=np.nan)
            snr = np.interp(ref_r, r, snr, left=np.nan, right=np.nan)

        ts_list.append(ts)
        nrb_cols.append(nrb.astype(float))
        snr_cols.append(snr.astype(float))
        qc_rows.append({"file": f.name, "time": ts, "status": "ok", **meta})
        if progress_cb:
            progress_cb(100.0 * idx / total)

    if ref_r is None or not ts_list:
        raise ValueError("No valid .dat files processed.")

    mat = np.column_stack(nrb_cols)
    df_profile = pd.DataFrame(mat, columns=ts_list)
    df_profile.insert(0, "Range(m)", ref_r)
    df_snr = pd.DataFrame(np.column_stack(snr_cols), columns=ts_list)
    df_snr.insert(0, "Range(m)", ref_r)
    df_qc = pd.DataFrame(qc_rows)
    if not df_qc.empty and "time" in df_qc.columns and "status" in df_qc.columns:
        df_qc = df_qc.sort_values(["time", "status"], na_position="last").reset_index(drop=True)

    params = pd.DataFrame([
        {
            "version": "v9_2_reference_glue",
            "date": date_str,
            "start_time": str(start_time).strip(),
            "pattern": pattern,
            "recursive": bool(recursive),
            "timestamp_mode": "actual_files",
            "n_profiles_actual": int(len(ts_list)),
            "dr_m": float(dr_m),
            "dead_time_ns": float(dead_time_ns),
            "bg_mode": bg_mode,
            "bg_start_m": float(bg_start_m),
            "bg_end_m": float(bg_end_m),
            "pretrigger_bins": int(pretrigger_bins),
            "first_signal_bin": int(first_signal_bin if first_signal_bin is not None else pretrigger_bins + 1),
            "first_signal_range_m": float(first_signal_range_m),
            "shift_mode": "disabled_zero",
            "bin_shift_bins_software_manual": 0,
            "sig_start_m": float(sig_start_m),
            "sig_end_m": float(sig_end_m),
            "min_toggle_rate_night_default": float(min_toggle_rate),
            "max_toggle_rate_night_default": float(max_toggle_rate),
            "auto_toggle_selector": bool(auto_toggle_selector),
            "day_min_toggle_rate": float(day_min_toggle_rate),
            "day_max_toggle_rate": float(day_max_toggle_rate),
            "toggle_bg_switch_threshold_mhz": float(toggle_bg_switch_threshold_mhz),
            "pretrigger_trim_bins": int(pretrigger_trim_bins),
            "blend_r1_manual_m": float(blend_r1_m),
            "blend_r2_manual_m": float(blend_r2_m),
            "auto_blend_threshold_crossing": bool(auto_blend),
            "gluing_mode": str(gluing_mode),
            "energy_mj": float(energy_mj),
            "strict": bool(strict),
            "min_range_m": float(min_range_m),
            "overlap_correction": "applied" if overlap_O_R is not None else "not_applied",
            "overlap_o_min": float(overlap_O_min) if overlap_O_R is not None else float("nan"),
            "afterpulse_correction": "applied" if afterpulse_A_R is not None else "not_applied",
            "snr_gate": "applied" if snr_gate else "not_applied",
            "snr_gate_min": float(snr_min) if snr_gate else float("nan"),
        }
    ])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out_path, engine="openpyxl") as xw:
        df_profile.to_excel(xw, index=False, sheet_name="NRB profile")
        df_snr.to_excel(xw, index=False, sheet_name="SNR")
        df_qc.to_excel(xw, index=False, sheet_name="QC_params")
        params.to_excel(xw, index=False, sheet_name="Parameters")

    return df_profile, df_qc, params
