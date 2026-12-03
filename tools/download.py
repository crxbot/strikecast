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

Voraussetzung:
  pip install "httpx[http2]"

Netz-Details:
  - EIN gemeinsamer httpx-Client für alle Threads, HTTP/2 (Multiplexing über wenige Verbindungen)
  - Fallback auf HTTP/1.1 mit Keep-Alive, falls der Server kein HTTP/2 anbietet
  - Stillstand wird per Read-Timeout erkannt, nicht per fester Gesamtzeit pro Datei
  - 429/503: Retry-After wird beachtet
  - abgebrochene Downloads werden per HTTP-Range aus der .part-Datei fortgesetzt
  - Kontrolle: Protokollversion und Anzahl echter TCP-Verbindungen werden ausgegeben
"""
import argparse
import datetime as dt
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote, urljoin

import httpx

BASE = "https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p"
DATA_DEFAULT = "data"
WORKERS_DEFAULT = 8
FILE_TIMEOUT = 120       # max. Sekunden pro Versuch (Notbremse); Stillstand fängt das Read-Timeout ab
READ_TIMEOUT = 20        # so lange darf eine Verbindung ohne Daten stehen
TRIES = 4                # Versuche pro Datei
RETRY_AFTER_MAX = 60     # längste Wartezeit (s) bei 429/503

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
_client = None
_client_lock = threading.Lock()
_workers = WORKERS_DEFAULT

_stat_lock = threading.Lock()
_bytes_total = 0
_versions = Counter()        # Protokollversion -> Anzahl Antworten
_conns = set()               # lokale (IP, Port) -> je Eintrag eine echte TCP-Verbindung
_first_seen = False


class RetryLater(Exception):
    """Server will, dass wir warten (429/503) oder die Range war ungültig (416)."""

    def __init__(self, wait, msg=""):
        super().__init__(msg or f"warte {wait:.0f}s")
        self.wait = wait


def session():
    """Ein gemeinsamer, threadsicherer Client. HTTP/2 multiplext alle Anfragen über wenige Verbindungen."""
    global _client
    with _client_lock:
        if _client is None:
            try:
                import h2  # noqa: F401
                http2 = True
            except ImportError:
                http2 = False
                print("⚠️  Paket 'h2' fehlt -> nur HTTP/1.1. Installieren: pip install \"httpx[http2]\"")
            _client = httpx.Client(
                http2=http2,
                follow_redirects=True,
                timeout=httpx.Timeout(connect=10, read=READ_TIMEOUT, write=10, pool=120),
                limits=httpx.Limits(max_connections=max(_workers, 4),
                                    max_keepalive_connections=max(_workers, 4),
                                    keepalive_expiry=60),
            )
        return _client


def drop_session():
    """Nur nach schweren Fehlern: Client verwerfen, damit alles frisch aufgebaut wird."""
    global _client
    with _client_lock:
        if _client is not None:
            try:
                _client.close()
            except Exception:                                # noqa: BLE001
                pass
        _client = None


def note_response(r):
    """Kontrolle: welche Protokollversion, welche TCP-Verbindung."""
    global _first_seen
    with _stat_lock:
        _versions[r.http_version] += 1
        try:
            addr = r.extensions["network_stream"].get_extra_info("client_addr")
            if addr:
                _conns.add(tuple(addr))
        except Exception:                                    # noqa: BLE001
            pass
        if not _first_seen:
            _first_seen = True
            print(f"[Kontrolle] erste Antwort: {r.http_version}, Status {r.status_code}")


def conn_report():
    with _stat_lock:
        n = sum(_versions.values())
        c = len(_conns)
        vers = ", ".join(f"{k}: {v}" for k, v in _versions.items()) or "-"
    per = f"{n / c:.0f} Requests/Verbindung" if c else "Verbindungen nicht ermittelbar"
    return f"{vers} | TCP-Verbindungen: {c} | {per}"


def add_bytes(n):
    global _bytes_total
    with _stat_lock:
        _bytes_total += n


def bytes_total():
    with _stat_lock:
        return _bytes_total


def retry_after(r, default=5.0):
    try:
        return min(float(r.headers.get("Retry-After", default)), RETRY_AFTER_MAX)
    except ValueError:
        return default


def url_ok(url):
    try:
        r = session().head(url, timeout=20)
        note_response(r)
        return r.status_code == 200
    except httpx.HTTPError:
        drop_session()
        return False


def download(url, dest):
    """Lädt eine Datei. Stillstand oder Fehler -> neuer Versuch, Fortsetzen per Range aus der
    .part-Datei. Gibt die Dateigröße zurück (0, wenn schon vorhanden)."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")

    for attempt in range(TRIES):
        wait = 1 + attempt
        try:
            t0 = time.monotonic()
            pos = tmp.stat().st_size if tmp.exists() else 0
            headers = {"Range": f"bytes={pos}-"} if pos else {}
            with session().stream("GET", url, headers=headers) as r:
                note_response(r)
                if r.status_code == 404:
                    raise FileNotFoundError(url)
                if r.status_code == 416:                     # Range passt nicht -> von vorn
                    tmp.unlink(missing_ok=True)
                    raise RetryLater(0, "416 Range nicht erfüllbar")
                if r.status_code in (429, 503):
                    raise RetryLater(retry_after(r), f"HTTP {r.status_code}")
                r.raise_for_status()
                mode = "ab" if (pos and r.status_code == 206) else "wb"
                with open(tmp, mode) as f:
                    for chunk in r.iter_raw(1 << 16):
                        if time.monotonic() - t0 > FILE_TIMEOUT:
                            raise httpx.ReadTimeout("Gesamtzeit überschritten")
                        f.write(chunk)
                        add_bytes(len(chunk))
            size = tmp.stat().st_size
            tmp.replace(dest)
            return size
        except FileNotFoundError:
            tmp.unlink(missing_ok=True)
            raise
        except RetryLater as e:
            if attempt == TRIES - 1:
                raise
            wait = e.wait
        except (httpx.HTTPError, OSError):
            # HTTP/2: httpx baut tote Verbindungen selbst neu auf, ein Reset des ganzen Clients
            # würde die anderen Worker unnötig stören -> nur Wartezeit, dann nächster Versuch.
            if attempt == TRIES - 1:
                raise
        time.sleep(wait)


def find_grib(url, depth=5):
    """Erste .grib2-Datei unterhalb eines Verzeichnislistings (für die statischen Felder)."""
    html = session().get(url, timeout=30).text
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
    global _workers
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
    _workers = a.workers

    t0 = time.monotonic()
    run = pick_run(a.hmax, a.run)
    print(f"Lauf: {run:%Y-%m-%d %H} UTC, Schritte 0..{a.hmax} h")
    url_ok(field_url(run, "rain_con", a.hmax))               # Aufwärmen: Verbindung steht vor dem Ansturm
    ensure_static(run, a.data)

    jobs = [(u, d) for u, d in build_jobs(run, a.hmax, a.data) if not (d.exists() and d.stat().st_size > 0)]
    print(f"{len(jobs)} Dateien zu laden ({a.workers} Worker)")

    def work(job):
        try:
            download(*job)
            return None
        except Exception as e:                               # noqa: BLE001
            return f"{job[0]}: {e!r}"

    errs, n = [], 0
    start_b = bytes_total()                                  # statische Felder nicht mitzählen
    last_t, last_b = time.monotonic(), start_b
    live = sys.stdout.isatty()
    with ThreadPoolExecutor(a.workers) as ex:
        try:
            for f in as_completed([ex.submit(work, j) for j in jobs]):
                err = f.result()
                n += 1
                if err:
                    errs.append(err)
                now = time.monotonic()
                if now - last_t >= (1 if live else 10) or n == len(jobs):
                    total = bytes_total()
                    rate = (total - last_b) / 1e6 / max(now - last_t, 1e-6)
                    print(("\r" if live else "") + f"{n}/{len(jobs)}  {(total - start_b) / 1e6:.0f} MB  "
                          f"{rate:.1f} MB/s  Fehler {len(errs)}  Verb. {len(_conns)}   ",
                          end="" if live else "\n", flush=True)
                    last_t, last_b = now, total
        except KeyboardInterrupt:
            ex.shutdown(wait=False, cancel_futures=True)
            raise
    if live and jobs:
        print()
    print(f"[Kontrolle] {conn_report()}")
    if errs:
        print(f"⚠️  {len(errs)} Fehler, z.B.:\n  " + "\n  ".join(errs[:5]))
        sys.exit(1)
    print(f"✅ Download fertig in {time.monotonic() - t0:.0f} s")


if __name__ == "__main__":
    main()