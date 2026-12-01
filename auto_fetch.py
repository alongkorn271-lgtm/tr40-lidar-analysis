"""Fetch new TR40 raw files and Mini-MPL files from the shared cloud folders into the
day-folder layout (<root>/<YYYY-MM-DD>/{raw, mpl}, see day_folder.py; with "month_folders":
"month-name" in the config, <root>/<Month-YYYY>/<YYYY-MM-DD>/{raw, mpl}).

TR40  A OneDrive/SharePoint folder shared as "anyone with the link" (LiDAR-data/TR-data/
      Loop-24h), one sub-folder per month ("October-2026") of Licel files named in local
      time. Listed and downloaded through SharePoint's REST API with the guest session the
      share link opens, so no login is needed.
MPL   A public Google Drive folder, <YYYYMM>/<YYYYMMDD, UTC>/MPL_5038_<UTC stamp>.nc. Listed
      through Drive's embedded folder view and downloaded file by file; no login, no API key.

Nothing is overwritten or deleted, locally or in the cloud. A local file that already
exists with the same size counts as fetched; one with a different size is reported and
left alone. Every fetched file is appended to <root>/_auto/fetched.csv (so a file is
fetched once even if the day folder is rearranged later) and to the day-folder manifest.

The share links live in auto_config.local.json (gitignored), never in the code:

    python auto_fetch.py                        # the last lookback_days local days
    python auto_fetch.py --since 2026-10-01 --only mpl --dry-run
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
import threading
import time
import urllib.parse as up
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple

import requests

import day_folder
import nrb_engine as ne

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "auto_config.local.json"
_TMP: Optional[Path] = None   # where downloads are written before they move into place (fetch sets it)
LEDGER = "fetched.csv"
SETTLE_MIN = 10            # a cloud file modified more recently than this may still be uploading
GOOGLE_PAUSE_S = 0.3       # after each Drive download, per thread: a few files a second, not a burst
PARALLEL = 4               # downloads at once
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december"]
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) TR40-LiDAR-auto-fetch"


class FetchStopped(RuntimeError):
    """The source refused us (quota, sign-in or captcha page): stop that source for this run."""


@dataclass
class Remote:
    source: str          # "tr40" | "mpl"
    key: str             # stable id in the source: server-relative path / Drive file id
    name: str
    size: Optional[int]
    day: str             # local date the file belongs to
    kind: str            # day-folder sub-folder: "raw" | "mpl"
    url: str


# ---- config and ledger -----------------------------------------------------------------
def load_config(path: Optional[Path] = None) -> Dict:
    p = Path(path or DEFAULT_CONFIG)
    if not p.exists():
        raise SystemExit(f"No config at {p}. Copy auto_config.example.json to {p.name} and fill in the links.")
    cfg = json.loads(p.read_text(encoding="utf-8"))
    for k in ("root", "tr40_share_url", "mpl_folder_id"):
        if not cfg.get(k):
            raise SystemExit(f"{p.name}: '{k}' is missing")
    cfg.setdefault("lookback_days", 14)
    return cfg


def state_dir(cfg: Dict) -> Path:
    """Where the run keeps its own records (ledger, manifest, state, logs, lock, block copies):
    "state_dir" in the config, else <root>/_auto. A shared results folder stays clean."""
    return Path(cfg.get("state_dir") or Path(cfg["root"]) / "_auto")


def read_ledger(sd: Path) -> Dict[Tuple[str, str], int]:
    p = sd / LEDGER
    if not p.exists():
        return {}
    with open(p, newline="", encoding="utf-8-sig") as fh:
        return {(r["source"], r["key"]): int(r["size"] or -1) for r in csv.DictReader(fh)}


def append_ledger(sd: Path, rows: List[List]) -> None:
    if not rows:
        return
    p = sd / LEDGER
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()
    with open(p, "a", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["time", "source", "key", "name", "size", "local"])
        w.writerows(rows)


def append_manifest(sd: Path, rows: List[List]) -> None:
    if not rows:
        return
    sd.mkdir(parents=True, exist_ok=True)
    man = sd / day_folder.MANIFEST
    new = not man.exists()
    with open(man, "a", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["action", "from", "to", "time"])
        w.writerows(rows)


def session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = UA
    return s


def _get(s: requests.Session, url: str, *, stream: bool = False, tries: int = 4, **kw) -> requests.Response:
    """GET with a short back-off on 429/5xx and dropped connections."""
    for i in range(tries):
        try:
            r = s.get(url, timeout=120, stream=stream, **kw)
        except requests.RequestException:
            if i == tries - 1:
                raise
        else:
            if r.status_code not in (429, 500, 502, 503, 504):
                return r
            if i == tries - 1:
                return r
            wait = float(r.headers.get("Retry-After") or 0) or 2 ** (i + 1)
            time.sleep(min(wait, 60))
            continue
        time.sleep(2 ** (i + 1))
    raise RuntimeError("unreachable")


# ---- TR40: SharePoint / OneDrive ---------------------------------------------------------
class SharePointFolder:
    """The folder behind an 'anyone with the link' share, browsed with its guest session."""

    def __init__(self, share_url: str, s: Optional[requests.Session] = None):
        self.s = s or session()
        r = _get(self.s, share_url, allow_redirects=True)
        q = up.parse_qs(up.urlparse(r.url).query)
        path = (q.get("id") or [None])[0]
        if r.status_code != 200 or not path:
            raise FetchStopped(f"share link did not open a folder (HTTP {r.status_code}) — was the link changed?")
        self.root_path = path                                  # /personal/<user>/Documents/...
        u = up.urlparse(r.url)
        parts = path.strip("/").split("/")
        self.site = f"{u.scheme}://{u.netloc}/{parts[0]}/{parts[1]}"

    def _api(self, what: str, path: str) -> List[Dict]:
        url = f"{self.site}/_api/web/GetFolderByServerRelativeUrl('{up.quote(path)}')/{what}"
        r = _get(self.s, url, headers={"Accept": "application/json;odata=nometadata"})
        if r.status_code in (401, 403):
            raise FetchStopped(f"SharePoint refused the listing (HTTP {r.status_code})")
        r.raise_for_status()
        return r.json().get("value", [])

    def folders(self, path: Optional[str] = None) -> List[str]:
        return sorted(f["Name"] for f in self._api("Folders", path or self.root_path))

    def files(self, path: str) -> List[Dict]:
        return self._api("Files?$select=Name,Length,TimeLastModified,ServerRelativeUrl&$top=5000", path)

    def files_deep(self, path: str, depth: int = 3) -> List[Dict]:
        """Files of *path* and of its sub-folders: October-2026 holds the Licel files itself,
        September-2026 keeps one sub-folder per day (07-09-2026, ...)."""
        out = self.files(path)
        if depth > 0:
            for sub in self.folders(path):
                out += self.files_deep(f"{path}/{sub}", depth - 1)
        return out

    def file_url(self, server_relative: str) -> str:
        return f"{self.site}/_api/web/GetFileByServerRelativeUrl('{up.quote(server_relative)}')/$value"


def month_of_folder(name: str) -> Optional[date]:
    """'October-2026' / 'june-2026' -> date(2026, 10, 1); anything else -> None."""
    m = re.fullmatch(r"\s*([A-Za-z]+)[-_ ]+(\d{4})\s*", name)
    if not m or m.group(1).lower() not in MONTHS:
        return None
    return date(int(m.group(2)), MONTHS.index(m.group(1).lower()) + 1, 1)


def _months(first: date, last: date) -> List[Tuple[int, int]]:
    out, y, m = [], first.year, first.month
    while (y, m) <= (last.year, last.month):
        out.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def list_tr40(cfg: Dict, first: date, last: date, s: requests.Session, say: Callable) -> List[Remote]:
    sp = SharePointFolder(cfg["tr40_share_url"], s)
    # one month back too: a run that crosses midnight at a month's end is filed under the old
    # month (September-2026/23-09-2026 holds files of 24, 28, 30 Sep and 4 Oct)
    want = set(_months((first.replace(day=1) - timedelta(days=1)).replace(day=1), last))
    out: List[Remote] = []
    now = datetime.now(timezone.utc)
    for name in sp.folders():
        m = month_of_folder(name)
        if m is None or (m.year, m.month) not in want:
            continue
        files = sp.files_deep(f"{sp.root_path}/{name}")
        n_skip = 0
        for f in files:
            ts = ne.parse_licel_raw_timestamp(f["Name"])          # temp.dat etc. -> None
            if ts is None:
                continue
            day = ts.date()
            if not first <= day <= last:
                continue
            mod = datetime.fromisoformat(f["TimeLastModified"].replace("Z", "+00:00"))
            if now - mod < timedelta(minutes=SETTLE_MIN):
                n_skip += 1
                continue
            out.append(Remote("tr40", f["ServerRelativeUrl"], f["Name"], int(f["Length"]), f"{day:%Y-%m-%d}",
                              "raw", sp.file_url(f["ServerRelativeUrl"])))
        say(f"TR40 {name}: {len(files)} files listed" + (f", {n_skip} still settling" if n_skip else ""))
    return out


# ---- MPL: Google Drive ---------------------------------------------------------------------
_GD_ITEM = re.compile(r'href="https://drive\.google\.com/(file/d|drive/folders)/([\w-]+)[^"]*"[^>]*>.*?'
                      r'<div class="flip-entry-title">([^<]+)</div>', re.S)


def gd_list(s: requests.Session, folder_id: str) -> List[Tuple[str, str, str]]:
    """(kind 'file'|'folder', id, name) of everything in a public Drive folder."""
    r = _get(s, f"https://drive.google.com/embeddedfolderview?id={folder_id}")
    if r.status_code != 200:
        raise FetchStopped(f"Drive folder listing refused (HTTP {r.status_code})")
    items = [("folder" if k.startswith("drive") else "file", i, n.strip()) for k, i, n in _GD_ITEM.findall(r.text)]
    if not items and "flip-entry" not in r.text:
        raise FetchStopped("Drive returned a page without a folder listing — the folder may no longer be public")
    return items


def list_mpl(cfg: Dict, first: date, last: date, s: requests.Session, say: Callable,
             days: Optional[Set[str]] = None) -> List[Remote]:
    """Mini-MPL files of local days first..last, or only of *days* (YYYY-MM-DD) when given:
    a local day needs two UTC folders, its own and the one before (00:00-06:55 local)."""
    shift = timedelta(hours=7)        # site clock is UTC+7; the folders and names are UTC
    utc_first = (datetime.combine(first, datetime.min.time()) - shift).date()
    utc_last = last
    out: List[Remote] = []
    need = None
    if days is not None:
        need = set()
        for d in days:
            dd = datetime.strptime(d, "%Y-%m-%d").date()
            need |= {dd, dd - timedelta(days=1)}
    months = {f"{y:04d}{m:02d}" for y, m in _months(utc_first, utc_last)}
    for kind, fid, name in gd_list(s, cfg["mpl_folder_id"]):
        if kind != "folder" or name not in months:
            continue
        for kind2, did, dname in gd_list(s, fid):
            if kind2 != "folder" or not re.fullmatch(r"\d{8}", dname):
                continue
            dday = datetime.strptime(dname, "%Y%m%d").date()
            if not utc_first <= dday <= utc_last or (need is not None and dday not in need):
                continue
            files = gd_list(s, did)
            for kind3, xid, fname in files:
                t = day_folder.mpl_local_time(Path(fname)) if kind3 == "file" else None
                if t is None or not first <= t.date() <= last:
                    continue
                if days is not None and f"{t:%Y-%m-%d}" not in days:
                    continue
                out.append(Remote("mpl", xid, fname, None, f"{t:%Y-%m-%d}", "mpl",
                                  f"https://drive.usercontent.google.com/download?id={xid}&export=download"))
            say(f"MPL {dname}: {len(files)} files listed")
    return out


def _looks_like_netcdf(head: bytes) -> bool:
    return head[:3] == b"CDF" or head[:4] == b"\x89HDF"


# ---- downloading ---------------------------------------------------------------------------
def download(s: requests.Session, item: Remote, dst: Path) -> int:
    """Stream *item* to *dst* through a .part file; returns the byte count."""
    r = _get(s, item.url, stream=True)
    if r.status_code in (401, 403, 429):
        raise FetchStopped(f"{item.source} download refused (HTTP {r.status_code}) at {item.name}")
    r.raise_for_status()
    ctype = r.headers.get("Content-Type", "")
    tmp = (_TMP / (dst.name + ".part")) if _TMP is not None else dst.with_name(dst.name + ".part")
    n, head = 0, b""
    with open(tmp, "wb") as fh:
        for chunk in r.iter_content(1 << 16):
            if not head:
                head = chunk[:8]
                if item.source == "mpl" and ("text/html" in ctype or not _looks_like_netcdf(head)):
                    fh.close(); tmp.unlink(missing_ok=True)
                    raise FetchStopped("Drive sent a web page instead of a netCDF file "
                                       "(quota or verification page) — stopping MPL for this run")
            fh.write(chunk)
            n += len(chunk)
    if item.size is not None and n != item.size:
        tmp.unlink(missing_ok=True)
        raise IOError(f"{item.name}: got {n} bytes, expected {item.size}")
    shutil.move(str(tmp), str(dst))
    return n


def raw_days_here(cfg: Dict, first: date, last: date) -> Set[str]:
    """Local days first..last whose raw/ folder already holds Licel files."""
    root = Path(cfg["root"])
    out: Set[str] = set()
    d = first
    while d <= last:
        raw = day_folder.day_path(root, f"{d:%Y-%m-%d}", cfg.get("month_folders")) / "raw"
        try:
            if any(f.is_file() and ne.parse_licel_raw_timestamp(f.name) for f in raw.iterdir()):
                out.add(f"{d:%Y-%m-%d}")
        except OSError:
            pass
        d += timedelta(days=1)
    return out


def _download_many(todo: List[Tuple[Remote, Path]], *, cookies, workers: int = PARALLEL):
    """Download *todo* with a few threads, yielding (item, dst, bytes, error) as each ends.
    A refusal (FetchStopped) stops the rest: queued files are skipped, not retried."""
    stop = threading.Event()
    local = threading.local()

    def job(it: Remote, dst: Path):
        if stop.is_set():
            return it, dst, None, "STOP skipped after an earlier refusal"
        if not hasattr(local, "s"):
            local.s = session()
            local.s.cookies.update(cookies)          # SharePoint's guest session
        try:
            n = download(local.s, it, dst)
        except FetchStopped as e:
            stop.set()
            return it, dst, None, f"STOP {e}"
        except (IOError, requests.RequestException) as e:
            return it, dst, None, str(e)
        if it.source == "mpl":
            time.sleep(GOOGLE_PAUSE_S)
        return it, dst, n, None

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(job, it, dst) for it, dst in todo]
        for fut in as_completed(futures):
            yield fut.result()


def fetch(cfg: Dict, *, first: date, last: date, only: Iterable[str] = ("tr40", "mpl"),
          dry_run: bool = False, log: Optional[Callable[[str], None]] = None,
          progress: Optional[Callable[[str, int, int], None]] = None) -> Dict[str, Dict[str, int]]:
    """Fetch every new file of local days first..last. Returns {day: {"raw": n, "mpl": n}}.
    *progress(source, done, total)* hears how the downloads go (total 0 = still listing)."""
    say = log or print
    tell = progress or (lambda *_: None)
    root = Path(cfg["root"])
    sd = state_dir(cfg)
    ledger = read_ledger(sd)
    skip = set(cfg.get("skip_days", []))
    # TR40 test days (e.g. the 25-27 Nov 2026 afterpulse test): no TR40 fetch and no run, but the
    # Mini-MPL is fetched as on any other day (the data team wants every day's .nc)
    test = set(cfg.get("test_days", []))
    global _TMP
    _TMP = sd / "tmp"
    _TMP.mkdir(parents=True, exist_ok=True)
    s = session()
    counts: Dict[str, Dict[str, int]] = {}
    raw_days: Set[str] = set()
    for source, lister in (("tr40", list_tr40), ("mpl", list_mpl)):
        if source not in only:
            continue
        tell(source, 0, 0)
        try:
            if source == "mpl" and not cfg.get("mpl_all_days", True):
                # Default (since 2026-12-01): the Mini-MPL .nc of EVERY day goes into the normal day folder
                # <month>/<day>/mpl, also days the TR40 did not fire (the data team wants every day's .nc;
                # those days are fetched, not run). "mpl_all_days": false = only days with TR40 raw.
                raw_days |= raw_days_here(cfg, first, last)
                if not raw_days:
                    say(f"mpl: no TR40 raw file on {first}..{last} — no Mini-MPL needed")
                    continue
                say(f"mpl: only the days with TR40 raw: {', '.join(sorted(raw_days))}")
                items = lister(cfg, first, last, s, say, days=raw_days)
            else:
                items = lister(cfg, first, last, s, say)
                if source == "tr40":
                    raw_days |= {it.day for it in items}
        except (FetchStopped, requests.RequestException) as e:
            say(f"[STOP] {source}: {e}")
            continue
        todo, n_conflict, n_known = [], 0, 0
        for it in items:
            if it.day in skip:               # days kept elsewhere (e.g. the hand-processed campaign)
                continue
            if source == "tr40" and it.day in test:
                continue
            dst = day_folder.day_path(root, it.day, cfg.get("month_folders")) / it.kind / it.name
            if (it.source, it.key) in ledger:
                n_known += 1
                continue
            if dst.exists():
                if it.size is None or dst.stat().st_size == it.size:
                    ledger[(it.source, it.key)] = dst.stat().st_size      # already here: just record it
                    append_ledger(sd, [[f"{datetime.now():%Y-%m-%d %H:%M:%S}", it.source, it.key, it.name,
                                          dst.stat().st_size, str(dst.relative_to(root))]])
                    n_known += 1
                else:
                    n_conflict += 1
                    say(f"   [WARN] {dst.relative_to(root)} exists with a different size — left as it is")
                continue
            todo.append((it, dst))
        size = sum(it.size or 0 for it, _ in todo)
        say(f"{source}: {len(items)} files in range, {n_known} already here, {len(todo)} to fetch"
            + (f" ({size / 1e6:.0f} MB)" if size else "") + (f", {n_conflict} conflicts" if n_conflict else ""))
        if dry_run:
            for it, dst in todo:
                counts.setdefault(it.day, {"raw": 0, "mpl": 0})[it.kind] += 1
            continue
        for day in {it.day for it, _ in todo}:
            dayd = day_folder.day_path(root, day, cfg.get("month_folders"))
            day_folder.ensure_day(dayd.parent, day)
        done = 0
        tell(source, 0, len(todo))
        # Each file takes 1.5–2.5 s of server latency, so a few run side by side; the
        # ledger and manifest are written here, in this thread, as each one finishes.
        for it, dst, n, err in _download_many(todo, cookies=s.cookies):
            if err:
                say(f"   [{'STOP' if err.startswith('STOP') else 'WARN'}] {it.name}: {err}")
                continue
            now = f"{datetime.now():%Y-%m-%d %H:%M:%S}"
            append_ledger(sd, [[now, it.source, it.key, it.name, n, str(dst.relative_to(root))]])
            append_manifest(sd, [["fetch", f"{it.source}:{it.name}", str(dst.relative_to(root)), now]])
            counts.setdefault(it.day, {"raw": 0, "mpl": 0})[it.kind] += 1
            done += 1
            if done % 10 == 0 or done == len(todo):
                tell(source, done, len(todo))
            if done % 200 == 0:
                say(f"   {source}: {done}/{len(todo)}")
        say(f"{source}: fetched {done} of {len(todo)}")
    return dict(sorted(counts.items()))


def window(cfg: Dict, since: Optional[str], until: Optional[str], days: Optional[int]) -> Tuple[date, date]:
    last = datetime.strptime(until, "%Y-%m-%d").date() if until else date.today()
    if since:
        first = datetime.strptime(since, "%Y-%m-%d").date()
    else:
        first = last - timedelta(days=(days or cfg["lookback_days"]) - 1)
    return first, last


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--since", help="first local day YYYY-MM-DD (default: lookback_days before --until)")
    ap.add_argument("--until", help="last local day YYYY-MM-DD (default: today)")
    ap.add_argument("--days", type=int, help="number of local days back from --until")
    ap.add_argument("--only", choices=("tr40", "mpl"), help="one source only")
    ap.add_argument("--dry-run", action="store_true", help="list what would be fetched, download nothing")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    first, last = window(cfg, a.since, a.until, a.days)
    print(f"local days {first} .. {last} -> {cfg['root']}")
    counts = fetch(cfg, first=first, last=last, only=(a.only,) if a.only else ("tr40", "mpl"), dry_run=a.dry_run)
    for d, c in counts.items():
        print(f"  {d}: raw +{c['raw']}  mpl +{c['mpl']}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
