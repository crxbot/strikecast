#!/usr/bin/env python3
"""
strikecast_download.py  –  lädt die ICON-EU-Felder für Strikecast (Gewitterwahrscheinlichkeit).

Enthält auch alle gemeinsamen Helfer (URLs, Pfade, Download); predict_strikecast_icon.py
importiert sie von hier (import strikecast_download as sc). spc_common.py wird nicht mehr gebraucht.

Ablage:
  data/<PARAMETER>/<Lauf YYYYMMDDHH>_PTxxxH00M.grib2            2D-Felder (T_2M, TD_2M, PS, T_G, RAIN_GSP, RAIN_CON, SNOW_CON, ...)
  data/<PARAMETER>/<Lauf YYYYMMDDHH>_PTxxxH00M_<tag>.grib2      Druckflächen (T, RELHUM auf 500/600/700/850/925/1000 hPa)
  data/grid/<NAME>.grib2                                        CLAT, CLON, FR_LAND, HSURF (statisch)

Schritte: stündlich 0, 1, 2, ... hmax (Standard 78 h; ICON-EU ist bis 78 h stündlich;
nur Läufe 00/06/12/18 reichen so weit, 03/09/15/21 nur 30 h)

Aufruf:
  python strikecast_download.py                     # neuester passender Lauf
  python strikecast_download.py 2026-11-23T06:00    # bestimmter Lauf (UTC)
  python strikecast_download.py 2026-11-23T06:00 --hmax 48
  python strikecast_download.py --probe             # nur zeigen, welche URLs gefunden würden
"""
import argparse
import datetime as dt
import re
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from urllib.parse import quote, unquote, urljoin

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE = "https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p"
DATA_DEFAULT = "data"
WORKERS_DEFAULT = 16

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "strikecast/1.0"})


def set_pool(size):
    """Verbindungspool passend zur Worker-Zahl, damit jede Verbindung wiederverwendet wird."""
    SESSION.mount("https://", HTTPAdapter(pool_maxsize=size, max_retries=Retry(
        total=4, backoff_factor=1.0, status_forcelist=(429, 500, 502, 503, 504))))


set_pool(WORKERS_DEFAULT)

FIELDS = {
    "cape": "CAPE_ML", "cin": "CIN_ML",
    "t2m": "T_2M", "td2m": "TD_2M", "ps": "PS",
    "t_pl": "T", "rh_pl": "RELHUM",
    "fr_land": "FR_LAND", "hsurf": "HSURF", "clat": "CLAT", "clon": "CLON",
    "tg": "T_G", "clct": "CLCT", "u10": "U_10M", "v10": "V_10M",
    "rain_gsp": "RAIN_GSP", "rain_con": "RAIN_CON", "snow_con": "SNOW_CON",
    "snow_gsp": "SNOW_GSP",
}

PL_LEVELS = (500, 600, 700, 850, 925, 1000)   # 500: LI, 600/700: RHmean, 700..1000: Suche nach max. theta-e (MU-Parcel)
PL_PA = {500: 50000, 600: 60000, 700: 70000, 850: 85000, 925: 92500, 1000: 100000}    # Level-Ordner sind in Pa
PL_KEYS = ("t_pl", "rh_pl")
STATIC = ("clat", "clon", "fr_land", "hsurf")


# --------------------------------------------------------------------------- Pfade / URLs
def step_name(h):
    return f"PT{h:03d}H00M.grib2"


def run_str(run):
    return quote(run.strftime("%Y-%m-%dT%H:%M"), safe="")


def field_url(run, key, h):
    return f"{BASE}/{FIELDS[key]}/r/{run_str(run)}/s/{step_name(h)}"


def local_path(data, run, key, h):
    """data/<PARAMETER>/<Lauf YYYYMMDDHH>_PTxxxH00M.grib2"""
    return Path(data) / FIELDS[key] / f"{run:%Y%m%d%H}_{step_name(h)}"


def grid_path(data, name):
    return Path(data) / "grid" / f"{name}.grib2"


def list_local_runs(data):
    """Alle Läufe, die lokal in data/ liegen (neuester zuletzt), erkannt am Dateinamen."""
    runs = set()
    for p in Path(data).glob("*/*??????????_PT???H00M*.grib2"):
        m = re.search(r"(?:^|_)(\d{10})_PT\d{3}H00M", p.name)
        if m:
            runs.add(dt.datetime.strptime(m.group(1), "%Y%m%d%H").replace(tzinfo=dt.timezone.utc))
    return sorted(runs)


# --------------------------------------------------------------------------- Netz
def url_ok(url):
    try:
        return SESSION.head(url, timeout=20).status_code == 200
    except requests.RequestException:
        return False


LOADED = 0                      # bisher empfangene Bytes (für die Live-Anzeige)
LOADED_LOCK = threading.Lock()


def show_progress(n, total, errors, sec):
    """Terminal: überschreibt dieselbe Zeile. Log (GitHub Actions): neue Zeile."""
    live = sys.stdout.isatty()
    part = n / total if total else 1.0
    bar = "#" * int(25 * part) + "-" * (25 - int(25 * part))
    eta = f"{int(sec / n * (total - n)) // 60:d}:{int(sec / n * (total - n)) % 60:02d}" if n else "-:--"
    mb = LOADED / 1e6
    print(("\r" if live else "") + f"[{bar}] {part:4.0%}  {n}/{total}  {mb:.0f} MB  {mb / max(sec, 1e-6):.1f} MB/s  "
          f"Rest ~{eta}  Fehler {errors}   ", end="" if live else "\n", flush=True)


def download(url, dest):
    global LOADED
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with SESSION.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 16):
                f.write(chunk)
                with LOADED_LOCK:
                    LOADED += len(chunk)
        tmp.rename(dest)
    return dest


def find_grib(url, depth=5):
    html = SESSION.get(url, timeout=30).text
    links = [l for l in re.findall(r'href="([^"?#]+)"', html) if not l.startswith(("/", "."))]
    files = [l for l in links if l.endswith(".grib2")]
    if files:
        return urljoin(url, sorted(files)[0])
    if depth == 0:
        raise RuntimeError(f"Keine GRIB-Datei unter {url}")
    for d in sorted((l for l in links if l.endswith("/")), reverse=True):
        try:
            return find_grib(urljoin(url, d), depth - 1)
        except RuntimeError:
            continue
    raise RuntimeError(f"Keine GRIB-Datei unter {url}")


# --------------------------------------------------------------------------- Strikecast-Download
def parse_run(s):
    """'2026-11-23T06:00' (auch '2026-11-23 06:00', '2026-11-23T06', '2026112306') -> Lauf UTC."""
    for fmt in ("%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H", "%Y-%m-%d %H", "%Y%m%d%H"):
        try:
            return dt.datetime.strptime(s.strip(), fmt).replace(tzinfo=dt.timezone.utc)
        except ValueError:
            pass
    sys.exit(f"Lauf '{s}' nicht lesbar, erwartet z.B. 2026-11-23T06:00")


def pick_run(hmax, run_arg):
    if run_arg:
        return parse_run(run_arg)
    now = dt.datetime.now(dt.timezone.utc).replace(minute=0, second=0, microsecond=0)
    run = now.replace(hour=now.hour - now.hour % 3)
    for _ in range(16):
        if url_ok(field_url(run, "rain_con", hmax)):
            return run
        run -= dt.timedelta(hours=3)
    sys.exit(f"Kein Lauf mit Schritt {hmax} h gefunden (hmax kleiner wählen?).")


def crawl(url, wanted_steps, run_tag, depth=6):
    """Alle .grib2-Links unterhalb url (Verzeichnislisting); nicht benötigte Schritt-Ordner werden übersprungen."""
    try:
        html = SESSION.get(url, timeout=30).text
    except requests.RequestException:
        return []
    out = []
    for l in re.findall(r'href="([^"?#]+)"', html):
        if l.startswith(("/", ".")):
            continue
        m = re.search(r"PT(\d{3})H", l)
        if m and int(m.group(1)) not in wanted_steps:
            continue
        r = re.search(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}", unquote(l))
        if r and r.group(0) != run_tag:                       # fremde Läufe gar nicht erst öffnen
            continue
        u = urljoin(url, l)
        if l.endswith(".grib2"):
            out.append(u)
        elif l.endswith("/") and depth > 0:
            out += crawl(u, wanted_steps, run_tag, depth - 1)
    return out


def pl_base(key, lev):
    return f"{BASE}/{FIELDS[key]}/lvt1/100/lv1/{PL_PA[lev]}"


def pl_url(run, key, lev, h):
    return f"{pl_base(key, lev)}/r/{run_str(run)}/s/{step_name(h)}"


def pl_urls(run, key, lev, wanted):
    """{Schritt: URL} für eine Druckfläche. Erst direkter Pfad, sonst Crawl unterhalb des Level-Ordners."""
    if url_ok(pl_url(run, key, lev, min(wanted))):
        return {h: pl_url(run, key, lev, h) for h in sorted(wanted)}
    run_tags = (run_str(run), run.strftime("%Y-%m-%dT%H:%M"))
    out = {}
    for u in crawl(pl_base(key, lev) + "/", wanted, run_tags[1]):
        if not any(t in u for t in run_tags):                 # nur der gewünschte Lauf
            continue
        m = re.search(r"PT(\d{3})H00M", u)
        if m and int(m.group(1)) in wanted:
            out[int(m.group(1))] = u
    return out


def build_jobs(run, hmax, workers=WORKERS_DEFAULT):
    state_steps = list(range(0, hmax))               # Zustand am Intervallanfang (stündlich)
    prec_steps = list(range(1, hmax + 1))            # akkumulierter Niederschlag am Intervallende
    jobs = []
    for key in ("t2m", "td2m", "ps", "cape", "cin", "tg", "clct", "u10", "v10"):
        for h in state_steps:
            jobs.append((field_url(run, key, h), local_path(DATA, run, key, h)))
    for key in ("rain_con", "snow_con", "rain_gsp", "snow_gsp"):
        for h in prec_steps:
            jobs.append((field_url(run, key, h), local_path(DATA, run, key, h)))

    wanted = set(state_steps)
    levels = [(key, lev) for key in PL_KEYS for lev in PL_LEVELS]
    with ThreadPoolExecutor(workers) as ex:                   # Druckflächen parallel suchen
        found = ex.map(lambda kl: pl_urls(run, *kl, wanted), levels)
        for (key, lev), urls in zip(levels, found):
            if not urls:
                print(f"⚠️  {FIELDS[key]} {lev} hPa: keine Dateien gefunden ({pl_base(key, lev)})", file=sys.stderr)
            for h, u in urls.items():
                dest = Path(DATA) / FIELDS[key] / f"{run:%Y%m%d%H}_{step_name(h)[:-6]}_L{lev}.grib2"
                jobs.append((u, dest))
    return jobs


def ensure_static(run):
    for key in STATIC:
        dest = grid_path(DATA, FIELDS[key])
        if dest.exists() and dest.stat().st_size > 0:
            continue
        url = find_grib(f"{BASE}/{FIELDS[key]}/r/{run_str(run)}/")
        print(f"statisch: {FIELDS[key]} <- {url}")
        download(url, dest)


def main():
    global DATA
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA_DEFAULT)
    ap.add_argument("run", nargs="?", help="Lauf UTC, z.B. 2026-11-23T06:00 (Standard: neuester)")
    ap.add_argument("--hmax", type=int, default=78, help="letzter Schritt in h (Standard 78, stündlich verfügbar bis 78)")
    ap.add_argument("--workers", type=int, default=WORKERS_DEFAULT, help="parallele Downloads (Standard 16)")
    ap.add_argument("--probe", action="store_true", help="nur URLs auflisten, nichts laden")
    a = ap.parse_args()
    DATA = Path(a.data)
    if not 1 <= a.hmax <= 78:
        sys.exit("--hmax muss zwischen 1 und 78 liegen (darüber ist ICON-EU nur 3-stündlich)")

    if a.workers < 1:
        sys.exit("--workers muss mindestens 1 sein")
    set_pool(a.workers)

    t0 = time.monotonic()
    run = pick_run(a.hmax, a.run)
    print(f"Lauf: {run:%Y-%m-%d %H} UTC, Schritte 0..{a.hmax} h (stündlich)")
    print("Suche Dateien ...", flush=True)
    jobs = build_jobs(run, a.hmax, a.workers)
    print(f"{len(jobs)} Dateien")

    if a.probe:
        pl = [j for j in jobs if "/lvt1/" in j[0]]
        print(f"{len(pl)} Druckflächen-Dateien")
        for u, d in jobs[:3] + pl[:5] + pl[-3:]:
            print(u, "->", d)
        return

    ensure_static(run)

    todo = [(u, d) for u, d in jobs if not (d.exists() and d.stat().st_size > 0)]
    print(f"{len(jobs) - len(todo)} schon vorhanden, {len(todo)} zu laden ({a.workers} Worker)")

    def work(j):
        u, d = j
        try:
            download(u, d)
            return None
        except Exception as e:           # noqa: BLE001
            return f"{u}: {e}"

    errs, n, t1 = [], 0, time.monotonic()
    every = 0 if sys.stdout.isatty() else 10          # im Log nur alle 10 s
    shown = t1
    with ThreadPoolExecutor(a.workers) as ex:
        pending = {ex.submit(work, j) for j in todo}
        try:
            while pending:
                done, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
                n += len(done)
                errs += [f.result() for f in done if f.result()]
                now = time.monotonic()
                if now - shown >= every or not pending:
                    show_progress(n, len(todo), len(errs), now - t1)
                    shown = now
        except KeyboardInterrupt:
            ex.shutdown(wait=False, cancel_futures=True)      # Strg+C: wartende Jobs verwerfen
            raise
    if todo and sys.stdout.isatty():
        print()
    if errs:
        print(f"⚠️  {len(errs)} Fehler, z.B.:\n  " + "\n  ".join(errs[:5]))
        sys.exit(1)
    print(f"✅ Download fertig in {time.monotonic() - t0:.0f} s")


DATA = Path(DATA_DEFAULT)

if __name__ == "__main__":
    main()