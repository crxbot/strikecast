#!/usr/bin/env python3
"""
strikecast_download.py  –  lädt die ICON-EU-Felder für Strikecast (Gewitterwahrscheinlichkeit).

Enthält auch alle gemeinsamen Helfer (URLs, Pfade, Download); predict_strikecast_icon.py
importiert sie von hier (import strikecast_download as sc).

Ablage:
  data/<PARAMETER>/<Lauf YYYYMMDDHH>_PTxxxH00M.grib2         2D-Felder
  data/<PARAMETER>/<Lauf YYYYMMDDHH>_PTxxxH00M_L<hPa>.grib2  Druckflächen (T, RELHUM)
  data/grid/<NAME>.grib2                                     CLAT, CLON, FR_LAND, HSURF (statisch)

Aufruf:
  python strikecast_download.py                     # neuester passender Lauf
  python strikecast_download.py 2026-11-23T06:00    # bestimmter Lauf (UTC)
  python strikecast_download.py 2026-11-23T06:00 --hmax 48 --workers 8
"""
import argparse
import datetime as dt
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote, urljoin

import requests

BASE = "https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p"
DATA_DEFAULT = "data"
WORKERS_DEFAULT = 8
FILE_TIMEOUT = 30        # max. Sekunden pro Datei (~1 MB), danach Abbruch und neue Verbindung
TRIES = 4                # Versuche pro Datei

FIELDS = {
    "cape": "CAPE_ML", "cin": "CIN_ML",
    "t2m": "T_2M", "td2m": "TD_2M", "ps": "PS",
    "t_pl": "T", "rh_pl": "RELHUM",
    "fr_land": "FR_LAND", "hsurf": "HSURF", "clat": "CLAT", "clon": "CLON",
    "tg": "T_G", "clct": "CLCT", "u10": "U_10M", "v10": "V_10M",
    "rain_gsp": "RAIN_GSP", "rain_con": "RAIN_CON", "snow_con": "SNOW_CON",
    "snow_gsp": "SNOW_GSP",
}

PL_LEVELS = (500, 600, 700, 850, 925, 1000)
PL_PA = {500: 50000, 600: 60000, 700: 70000, 850: 85000, 925: 92500, 1000: 100000}
PL_KEYS = ("t_pl", "rh_pl")
STATIC = ("clat", "clon", "fr_land", "hsurf")
STATE_KEYS = ("t2m", "td2m", "ps", "cape", "cin", "tg", "clct", "u10", "v10")
PREC_KEYS = ("rain_con", "snow_con", "rain_gsp", "snow_gsp")


# --------------------------------------------------------------------------- Pfade / URLs
def step_name(h):
    return f"PT{h:03d}H00M.grib2"


def run_str(run):
    return quote(run.strftime("%Y-%m-%dT%H:%M"), safe="")


def field_url(run, key, h):
    return f"{BASE}/{FIELDS[key]}/r/{run_str(run)}/s/{step_name(h)}"


def pl_base(key, lev):
    return f"{BASE}/{FIELDS[key]}/lvt1/100/lv1/{PL_PA[lev]}"


def pl_url(run, key, lev, h):
    return f"{pl_base(key, lev)}/r/{run_str(run)}/s/{step_name(h)}"


def local_path(data, run, key, h):
    return Path(data) / FIELDS[key] / f"{run:%Y%m%d%H}_{step_name(h)}"


def pl_path(data, run, key, lev, h):
    return Path(data) / FIELDS[key] / f"{run:%Y%m%d%H}_{step_name(h)[:-6]}_L{lev}.grib2"


def grid_path(data, name):
    return Path(data) / "grid" / f"{name}.grib2"


def list_local_runs(data):
    """Alle Läufe, die lokal in data/ liegen (neuester zuletzt)."""
    runs = set()
    for p in Path(data).glob("*/*??????????_PT???H00M*.grib2"):
        m = re.search(r"(?:^|_)(\d{10})_PT\d{3}H00M", p.name)
        if m:
            runs.add(dt.datetime.strptime(m.group(1), "%Y%m%d%H").replace(tzinfo=dt.timezone.utc))
    return sorted(runs)


# --------------------------------------------------------------------------- Netz
def url_ok(url):
    try:
        return requests.head(url, timeout=20).status_code == 200
    except requests.RequestException:
        return False


def download(url, dest):
    """Lädt eine Datei. Zu langsam (> FILE_TIMEOUT) oder Fehler -> neue Verbindung, neuer Versuch.
    Gibt die geladenen Bytes zurück (0, wenn die Datei schon da war)."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(TRIES):
        try:
            t0 = time.monotonic()
            with requests.get(url, stream=True, timeout=(5, 10)) as r:
                if r.status_code == 404:
                    raise FileNotFoundError(url)
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 16):
                        if time.monotonic() - t0 > FILE_TIMEOUT:
                            raise requests.Timeout("zu langsam")
                        f.write(chunk)
            size = tmp.stat().st_size
            tmp.replace(dest)
            return size
        except FileNotFoundError:
            tmp.unlink(missing_ok=True)
            raise
        except (requests.RequestException, OSError):
            tmp.unlink(missing_ok=True)
            if attempt == TRIES - 1:
                raise
            time.sleep(1 + attempt)


def find_grib(url, depth=5):
    """Erste .grib2-Datei unterhalb eines Verzeichnislistings (für die statischen Felder)."""
    html = requests.get(url, timeout=30).text
    links = [l for l in re.findall(r'href="([^"?#]+)"', html) if not l.startswith(("/", "."))]
    files = [l for l in links if l.endswith(".grib2")]
    if files:
        return urljoin(url, sorted(files)[0])
    if depth > 0:
        for d in sorted((l for l in links if l.endswith("/")), reverse=True):
            try:
                return find_grib(urljoin(url, d), depth - 1)
            except RuntimeError:
                continue
    raise RuntimeError(f"Keine GRIB-Datei unter {url}")


# --------------------------------------------------------------------------- Strikecast-Download
def parse_run(s):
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


def build_jobs(run, hmax, data=DATA_DEFAULT):
    """Liste von (URL, Zieldatei). Alle URLs werden direkt gebaut, keine Suche nötig."""
    jobs = []
    for key in STATE_KEYS:                                   # Zustand am Intervallanfang
        for h in range(0, hmax):
            jobs.append((field_url(run, key, h), local_path(data, run, key, h)))
    for key in PREC_KEYS:                                    # akkumuliert am Intervallende
        for h in range(1, hmax + 1):
            jobs.append((field_url(run, key, h), local_path(data, run, key, h)))
    for key in PL_KEYS:
        for lev in PL_LEVELS:
            for h in range(0, hmax):
                jobs.append((pl_url(run, key, lev, h), pl_path(data, run, key, lev, h)))
    return jobs


def ensure_static(run, data):
    for key in STATIC:
        dest = grid_path(data, FIELDS[key])
        if dest.exists() and dest.stat().st_size > 0:
            continue
        url = find_grib(f"{BASE}/{FIELDS[key]}/r/{run_str(run)}/")
        print(f"statisch: {FIELDS[key]} <- {url}")
        download(url, dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", help="Lauf UTC, z.B. 2026-11-23T06:00 (Standard: neuester)")
    ap.add_argument("--data", default=DATA_DEFAULT)
    ap.add_argument("--hmax", type=int, default=78, help="letzter Schritt in h (1..78)")
    ap.add_argument("--workers", type=int, default=WORKERS_DEFAULT)
    a = ap.parse_args()
    if not 1 <= a.hmax <= 78:
        sys.exit("--hmax muss zwischen 1 und 78 liegen")
    if a.workers < 1:
        sys.exit("--workers muss mindestens 1 sein")

    t0 = time.monotonic()
    run = pick_run(a.hmax, a.run)
    print(f"Lauf: {run:%Y-%m-%d %H} UTC, Schritte 0..{a.hmax} h")
    ensure_static(run, a.data)

    jobs = [(u, d) for u, d in build_jobs(run, a.hmax, a.data) if not (d.exists() and d.stat().st_size > 0)]
    print(f"{len(jobs)} Dateien zu laden ({a.workers} Worker)")

    def work(job):
        try:
            return download(*job), None
        except Exception as e:                               # noqa: BLE001
            return 0, f"{job[0]}: {e}"

    errs, n, loaded = [], 0, 0
    last_t, last_b = time.monotonic(), 0
    live = sys.stdout.isatty()
    with ThreadPoolExecutor(a.workers) as ex:
        try:
            for f in as_completed([ex.submit(work, j) for j in jobs]):
                size, err = f.result()
                n += 1
                loaded += size
                if err:
                    errs.append(err)
                now = time.monotonic()
                if now - last_t >= (1 if live else 10) or n == len(jobs):
                    rate = (loaded - last_b) / 1e6 / (now - last_t)
                    print(("\r" if live else "") + f"{n}/{len(jobs)}  {loaded / 1e6:.0f} MB  "
                          f"{rate:.1f} MB/s  Fehler {len(errs)}   ", end="" if live else "\n", flush=True)
                    last_t, last_b = now, loaded
        except KeyboardInterrupt:
            ex.shutdown(wait=False, cancel_futures=True)
            raise
    if live and jobs:
        print()
    if errs:
        print(f"⚠️  {len(errs)} Fehler, z.B.:\n  " + "\n  ".join(errs[:5]))
        sys.exit(1)
    print(f"✅ Download fertig in {time.monotonic() - t0:.0f} s")


if __name__ == "__main__":
    main()