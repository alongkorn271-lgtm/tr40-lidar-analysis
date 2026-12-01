"""One folder per local measurement day: <root>/<YYYY-MM-DD>/{raw, mpl, out} (the unattended
pipeline can group the days by month: <root>/<Month-YYYY>/<YYYY-MM-DD>/, see day_path).

The September 2026 campaign was sorted into this layout by hand; Step 1 now builds it
itself. Mini-MPL names carry UTC (MPL_5038_YYYYMMDDHHMM.nc) and the site clock is
UTC+7, so one UTC folder of MPL files splits over two local days: every file goes to
the folder of its own local date, and the early-morning tail waits in the next day's
folder. Licel raw names (aYYMDDhh.mmssxx) are already local time.

Nothing is ever overwritten. A file already in place with the same bytes is skipped;
one with different bytes is reported and left alone. The instrument's Licel raw files are
always copied, never moved ("move" applies to the Mini-MPL files only), so the original
raw files stay where they were put. Every copy or move is appended
to <root>/_manifest-organize.csv (action, from, to, time; paths relative to the root
when they are inside it).
"""
from __future__ import annotations

import csv
import hashlib
import re
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

import pandas as pd

import mpl_reader
import nrb_engine as ne

SUBDIRS = ("raw", "mpl", "out")
DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
MANIFEST = "_manifest-organize.csv"
MPL_SUFFIXES = {".nc", ".csv"}


# ---- Dates -----------------------------------------------------------------------------
def mpl_local_time(path) -> Optional[pd.Timestamp]:
    """Local time of a Mini-MPL file from its name (.nc names are UTC, CSV exports local)."""
    p = Path(path)
    if p.suffix.lower() not in MPL_SUFFIXES:
        return None
    ts = mpl_reader.parse_ts_from_filename(p.name)
    if ts is None:
        return None
    if mpl_reader.is_nc_path(p):
        ts = ts + pd.Timedelta(hours=mpl_reader.NC_TZ_SHIFT_HOURS)
    return ts


def raw_local_time(path) -> Optional[pd.Timestamp]:
    """Local time (end of acquisition) of a Licel raw file from its name."""
    return ne.parse_licel_raw_timestamp(Path(path).name)


def local_dates(folder, kind: str = "mpl") -> Dict[str, int]:
    """Number of files per local date (YYYY-MM-DD) in *folder*, oldest date first."""
    when = mpl_local_time if kind == "mpl" else raw_local_time
    counts: Dict[str, int] = {}
    for f in _files(folder):
        t = when(f)
        if t is not None:
            d = f"{t:%Y-%m-%d}"
            counts[d] = counts.get(d, 0) + 1
    return dict(sorted(counts.items()))


# ---- Where things go -------------------------------------------------------------------
def day_of(path) -> Optional[Path]:
    """The day folder (<root>/<YYYY-MM-DD>) that *path* sits in, or None."""
    p = Path(path).resolve()
    for q in (p, *p.parents):
        if DAY_RE.match(q.name):
            return q
    return None


def infer_root(folder) -> Path:
    """The folder that holds the day folders, guessed from a source folder: the parent of
    an enclosing <YYYY-MM-DD> folder, else the folder (or its parent) that already holds
    day folders, else the source folder's parent."""
    p = Path(folder).resolve()
    d = day_of(p)
    if d is not None:
        return d.parent
    for q in (p, p.parent):
        try:
            if any(c.is_dir() and DAY_RE.match(c.name) for c in q.iterdir()):
                return q
        except OSError:
            pass
    return p.parent


def ensure_day(root, day: str) -> Path:
    """Create <root>/<day>/{raw, mpl, out} and return the day folder."""
    d = Path(root) / day
    for s in SUBDIRS:
        (d / s).mkdir(parents=True, exist_ok=True)
    return d


MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August",
               "September", "October", "November", "December"]


def month_folder(day: str, style: str = "yyyy-mm") -> str:
    """'2026-10', or with style 'month-name' 'October-2026', as the team names its raw folders."""
    if style == "month-name":
        return f"{MONTH_NAMES[int(day[5:7]) - 1]}-{day[:4]}"
    return day[:7]


def day_path(root, day: str, month_style: Optional[str] = None) -> Path:
    """<root>/<day>, or <root>/<month>/<day> when the days are grouped by month."""
    root = Path(root)
    return root / month_folder(day, month_style) / day if month_style else root / day


def out_dir_for(folder) -> Path:
    """Where a step should save by default: the day's out/ when *folder* is inside a day
    folder, otherwise the folder itself (or the file's folder)."""
    d = day_of(folder)
    if d is not None:
        return d / "out"
    p = Path(folder)
    return p if p.is_dir() or not p.suffix else p.parent


def default_output(folder, prefix: str, fallback: str) -> Path:
    """<day>/out/<prefix>-<day>.xlsx inside a day folder, else <folder>/<fallback>."""
    d = day_of(folder)
    if d is not None:
        return d / "out" / f"{prefix}-{d.name}.xlsx"
    return out_dir_for(folder) / fallback


# ---- Sorting files into the layout -----------------------------------------------------
@dataclass
class Placement:
    src: Path
    dst: Path
    day: str
    status: str    # "new" | "same" (identical file already there) | "conflict" | "self"


def _files(folder) -> List[Path]:
    try:
        return sorted(f for f in Path(folder).iterdir() if f.is_file())
    except OSError:
        return []


def _same_bytes(a: Path, b: Path) -> bool:
    if a.stat().st_size != b.stat().st_size:
        return False

    def digest(p: Path) -> str:
        h = hashlib.sha1()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    return digest(a) == digest(b)


def plan(folder, root, kind: str) -> List[Placement]:
    """Where every MPL (kind="mpl") or Licel raw (kind="raw") file of *folder* belongs."""
    when: Callable = mpl_local_time if kind == "mpl" else raw_local_time
    root = Path(root)
    out: List[Placement] = []
    for f in _files(folder):
        t = when(f)
        if t is None:
            continue
        day = f"{t:%Y-%m-%d}"
        dst = root / day / kind / f.name
        if dst.exists():
            status = ("self" if dst.resolve() == f.resolve()
                      else "same" if _same_bytes(f, dst) else "conflict")
        else:
            status = "new"
        out.append(Placement(f, dst, day, status))
    return out


def _rel(p: Path, root: Path) -> str:
    try:
        return str(p.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(p)


def apply(placements: Iterable[Placement], root, *, mode: str = "copy",
          log: Optional[Callable[[str], None]] = None, manifest_dir=None) -> Dict[str, Dict[str, int]]:
    """Copy (or move) the new files into place and log them in the manifest (in *root*, or in
    *manifest_dir* when the root is a shared results folder that should hold results only).
    Licel raw files (placed in a raw/ folder) are always copied, whatever *mode* says.

    Returns counts per day: {day: {"new": n, "same": n, "dup": n, "conflict": n}} — "same"
    counts every file already in place, "dup" those of them that also stay in the source."""
    root = Path(root)
    say = log or (lambda _m: None)
    counts: Dict[str, Dict[str, int]] = {}
    rows = []
    for pl in placements:
        c = counts.setdefault(pl.day, {"new": 0, "same": 0, "dup": 0, "conflict": 0})
        if pl.status in ("same", "self"):
            c["same"] += 1
            c["dup"] += pl.status == "same"
            continue
        if pl.status == "conflict":
            c["conflict"] += 1
            say(f"   [WARN] {pl.dst} already exists with different content — left as it is")
            continue
        ensure_day(root, pl.day)
        if pl.dst.exists():          # appeared since the plan was made
            c["conflict"] += 1
            continue
        act = "copy" if pl.dst.parent.name == "raw" else mode    # raw files: never moved
        if act == "move":
            shutil.move(str(pl.src), str(pl.dst))
        else:
            shutil.copy2(pl.src, pl.dst)
        c["new"] += 1
        rows.append([act, _rel(pl.src, root), _rel(pl.dst, root), f"{datetime.now():%Y-%m-%d %H:%M:%S}"])
    if rows:
        man = Path(manifest_dir or root) / MANIFEST
        try:
            man.parent.mkdir(parents=True, exist_ok=True)
            new_file = not man.exists()
            with open(man, "a", newline="", encoding="utf-8-sig") as fh:
                w = csv.writer(fh)
                if new_file:
                    w.writerow(["action", "from", "to", "time"])
                w.writerows(rows)
        except OSError as e:
            say(f"   [WARN] could not write {man.name}: {e}")
    return counts
