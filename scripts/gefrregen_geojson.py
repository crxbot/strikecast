#!/usr/bin/env python3
"""
gefrregen_geojson.py  –  Gefrierender Regen als GeoJSON (eine einzige Risikofläche)
  Gefrierender Regen = Regen bei T2m < -0.1 °C ODER T_Erdoberfläche < -0.1 °C

Eigenständig (kein Import aus gewitter_geojson.py).

Es gibt keine Prozent-Stufen mehr: Eingezeichnet wird nur die Fläche, in der gefrierender
Regen auftreten könnte, also überall dort, wo im Umkreis (--radius-km) mindestens ein
Gitterpunkt des Modells gefrierenden Regen zeigt.

Regen = RAIN_GSP + RAIN_CON (ohne Schnee/Graupel), im Prädiktor als RAIN_MM (mm pro 1-h-Fenster).
Benötigt in predictors_*.nc die Variablen RAIN_MM und T2M. Optional: TG (sonst nur T2m-Kriterium).

Pro Fenster entsteht ein Feature (Polygon/MultiPolygon, Löcher korrekt)
mit den Properties: label, color, fill.
Ausgabe: <out>/tag1/latest.geojson, <out>/tag2/latest.geojson, ...
Gültigkeit (valid_from/valid_to, UTC), run, window_hours und has_risk stehen einmal im Kopf.

Die Polygone werden auf den Umriss aus --clip (Standard json/deutschland.json) geschnitten;
has_risk im Kopf bezieht sich nur auf Gitterpunkte innerhalb des Umrisses. --no-clip schaltet das ab.

Aufruf:
  python gefrregen_geojson.py
  python gefrregen_geojson.py --radius-km 15 --temp -0.1 --rain-min 0.1 --pretty

Die 24-h-Fenster beginnen automatisch zur Laufzeit (z.B. Lauf 06Z -> 06Z bis 06Z).
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import xarray as xr
from contourpy import FillType, contour_generator
from scipy.ndimage import convolve, gaussian_filter
from shapely import contains_xy, make_valid
from shapely.errors import GEOSException
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

TITLE = "Gefrierender Regen"

# Eine einzige Fläche: überall, wo im Umkreis mind. ein Gitterpunkt das Ereignis zeigt
LEVELS = np.array([5.0 , 100.0])      # > 0 % (0.01 gegen Rundungsrauschen)
CLASS_NAMES = ["Gefrierender Regen möglich"]
COLORS = ["#1e88e5"]


# -------------------------------------------------------
# Umkreis / Glättung
# -------------------------------------------------------
def neighbourhood(event, lat, lon, radius_km):
    """event: bool/0-1 2D -> Anteil der Ereignispunkte im elliptischen Umkreis in % (0..100).
    Werte > 0 bedeuten: im Umkreis tritt das Ereignis mindestens einmal auf."""
    dlat = abs(float(lat[1] - lat[0]))
    dlon = abs(float(lon[1] - lon[0]))
    coslat = np.cos(np.radians(float(np.mean(lat))))
    ry = radius_km / (111.0 * dlat)
    rx = radius_km / (111.0 * coslat * dlon)
    y, x = np.mgrid[-int(np.ceil(ry)):int(np.ceil(ry)) + 1, -int(np.ceil(rx)):int(np.ceil(rx)) + 1]
    k = ((x / max(rx, 1e-6)) ** 2 + (y / max(ry, 1e-6)) ** 2 <= 1.0).astype(np.float64)
    k /= k.sum()
    return np.clip(convolve(event.astype(np.float64), k, mode="nearest") * 100.0, 0.0, 100.0)


def smooth(prob, lat, lon, smooth_km):
    """Gauß-Glättung in km (Längengrad mit cos(lat) korrigiert)."""
    if smooth_km <= 0:
        return prob
    dlat = abs(float(lat[1] - lat[0]))
    dlon = abs(float(lon[1] - lon[0]))
    coslat = np.cos(np.radians(float(np.mean(lat))))
    sig = (smooth_km / (111.0 * dlat), smooth_km / (111.0 * coslat * dlon))
    return np.clip(gaussian_filter(prob, sigma=sig, mode="nearest"), 0.0, 100.0)


# -------------------------------------------------------
# Clipping
# -------------------------------------------------------
def fix_geom(g):
    """Geometrie gültig machen: make_valid -> make_valid(structure) -> buffer(0).
    Neuere GEOS-Versionen werfen bei make_valid teils 'Overlay input is mixed-dimension'."""
    if g.is_valid:
        return g
    attempts = (
        lambda: make_valid(g),
        lambda: make_valid(g, method="structure"),   # Shapely >= 2.1
        lambda: g.buffer(0),
    )
    for fn in attempts:
        try:
            r = fn()
            if r is not None and not r.is_empty and r.is_valid:
                return r
        except (GEOSException, TypeError, ValueError):
            continue
    return g.buffer(0)


def safe_intersection(g, clip):
    """Schnitt mit mehrstufigem Fallback; None, wenn er nicht gelingt."""
    for a, b in ((g, clip),
                 (fix_geom(g.buffer(0)), clip),
                 (fix_geom(g.buffer(0)), fix_geom(clip.buffer(0)))):
        try:
            return a.intersection(b)
        except GEOSException:
            continue
    return None


def load_clip(path):
    """GeoJSON (Feature/FeatureCollection/Geometry) -> eine vereinigte, gültige Shapely-Geometrie."""
    with open(path, encoding="utf-8") as fh:
        gj = json.load(fh)
    feats = gj["features"] if gj.get("type") == "FeatureCollection" else [gj]
    geoms = [fix_geom(shape(f["geometry"] if "geometry" in f else f)) for f in feats]
    try:
        g = unary_union(geoms)
    except GEOSException:
        g = unary_union([x.buffer(0) for x in geoms])
    return fix_geom(g)


def _polygons(g):
    """Alle Polygon-Anteile einer beliebigen Geometrie (Linien/Punkte aus Schnitten fallen weg)."""
    if g is None or g.is_empty:
        return []
    if isinstance(g, Polygon):
        return [g] if g.area > 0 else []
    if hasattr(g, "geoms"):
        return [p for sub in g.geoms for p in _polygons(sub)]
    return []


def _round(c, nd):
    if isinstance(c, (int, float)):
        return round(float(c), nd)
    return [_round(x, nd) for x in c]


def clip_features(features, clip, decimals=3):
    """Jedes Feature mit der Clip-Geometrie schneiden; leere Features entfallen.
    Orientierung bleibt RFC 7946: außen CCW, Löcher CW."""
    out = []
    for ft in features:
        g = fix_geom(shape(ft["geometry"]))
        inter = safe_intersection(g, clip)
        if inter is None:
            print(f"  ⚠️  Schnitt für '{ft['properties'].get('label', '?')}' fehlgeschlagen, übersprungen")
            continue
        polys = [orient(p, 1.0) for p in _polygons(inter)]
        if not polys:
            continue
        geom = mapping(polys[0] if len(polys) == 1 else MultiPolygon(polys))
        out.append({**ft, "geometry": {"type": geom["type"],
                                       "coordinates": _round(geom["coordinates"], decimals)}})
    return out


# -------------------------------------------------------
# GeoJSON
# -------------------------------------------------------
def _ring(pts, ccw, nd):
    """Ring schließen, runden und Orientierung erzwingen (außen CCW, Löcher CW)."""
    pts = np.asarray(pts, dtype=float)
    if not np.allclose(pts[0], pts[-1]):
        pts = np.vstack([pts, pts[:1]])
    x, y = pts[:, 0], pts[:, 1]
    area = 0.5 * np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])
    if (area > 0) != ccw:
        pts = pts[::-1]
    return np.round(pts, nd).tolist()


def prob_to_features(prob, lat, lon, min_level=0, decimals=3):
    """Füllkontur der Risikofläche -> Liste von GeoJSON-Features (ohne Zeitinfo)."""
    gen = contour_generator(np.asarray(lon, float), np.asarray(lat, float),
                            np.asarray(prob, float), name="serial",
                            fill_type=FillType.OuterOffset)
    features = []
    for i in range(len(LEVELS) - 1):
        lo, hi = float(LEVELS[i]), float(LEVELS[i + 1])
        if lo < min_level:
            continue
        hi_eff = hi + 1e-6 if i == len(LEVELS) - 2 else hi   # 100 % mit einschließen
        points_list, offsets_list = gen.filled(lo, hi_eff)

        polys = []
        for pts, offs in zip(points_list, offsets_list):
            rings = []
            for k in range(len(offs) - 1):
                seg = pts[offs[k]:offs[k + 1]]
                if len(seg) < 4:
                    continue
                rings.append(_ring(seg, ccw=(k == 0), nd=decimals))
            if rings:
                polys.append(rings)
        if not polys:
            continue

        geom = ({"type": "Polygon", "coordinates": polys[0]} if len(polys) == 1
                else {"type": "MultiPolygon", "coordinates": polys})
        features.append({
            "type": "Feature",
            "properties": {
                "label": CLASS_NAMES[i],
                "color": COLORS[i], "fill": COLORS[i],
            },
            "geometry": geom,
        })
    return features


def make_window(t0_utc, t1_utc, hours, prob):
    return {
        "valid_from": f"{t0_utc:%Y-%m-%dT%H:%M:%S}Z",
        "valid_to": f"{t1_utc:%Y-%m-%dT%H:%M:%S}Z",
        "window_hours": int(hours),
        "has_risk": bool(np.nanmax(prob) >= LEVELS[0]),
    }


def _j(x):
    return json.dumps(x, separators=(",", ":"), ensure_ascii=False)


def write_geojson(path, window, features, run_str, title=TITLE, compact=False):
    """Eine normale GeoJSON-FeatureCollection. Gültigkeit steht einmal im Kopf, nie in den Polygonen.
    compact=True: alles in einer Zeile. Sonst: Kopf je Zeile, ein Feature pro Zeile."""
    head = {"name": title, "run": run_str, **window}
    if compact:
        text = _j({"type": "FeatureCollection", **head, "features": features})
    else:
        out = ["{", '  "type": "FeatureCollection",']
        out += [f'  "{k}": {_j(v)},' for k, v in head.items()]
        out.append('  "features": [')
        for i, ft in enumerate(features):
            out.append("    " + _j(ft) + ("," if i < len(features) - 1 else ""))
        out += ["  ]", "}"]
        text = "\n".join(out)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


def write_days(outdir, windows, run_str, compact=False, filename="latest.geojson"):
    """Tag n -> <outdir>/tag<n>/latest.geojson; alte, nicht mehr belegte tagN-Ordner werden geleert."""
    paths = []
    for n, (w, feats) in enumerate(windows, start=1):
        d = os.path.join(outdir, f"tag{n}")
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, filename)
        write_geojson(path, w, feats, run_str, compact=compact)
        paths.append(path)
    n = len(windows) + 1
    while os.path.exists(os.path.join(outdir, f"tag{n}", filename)):   # Reste älterer Läufe entfernen
        os.remove(os.path.join(outdir, f"tag{n}", filename))
        n += 1
    return paths


# -------------------------------------------------------
# main
# -------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="data/output")
    ap.add_argument("--out", default="gefrregen", help="Ausgabeordner (-> <out>/tag1/latest.geojson, tag2, ...)")
    ap.add_argument("--start", type=int, default=None, metavar="UTC_HOUR",
                    help="optional: 24-h-Fenster zu dieser UTC-Stunde beginnen (Standard: Laufzeit)")
    ap.add_argument("--radius-km", type=float, default=50.0,
                    help="Umkreis: Fläche reicht so weit über jeden Ereignispunkt hinaus")
    ap.add_argument("--smooth-km", type=float, default=0.0, help="zusätzliche Gauß-Glättung, 0 = aus")
    ap.add_argument("--temp", type=float, default=-0.1, help="Schwelle T2m / Oberfläche (°C), Kriterium: < Wert")
    ap.add_argument("--rain-min", type=float, default=0.1, help="Regen im 1-h-Fenster >= Wert (mm)")
    ap.add_argument("--clip", default="json/deutschland.json", help="GeoJSON, auf das geschnitten wird")
    ap.add_argument("--no-clip", action="store_true", help="nicht auf --clip zuschneiden")
    ap.add_argument("--partial", action="store_true", help="auch unvollständige 24-h-Fenster ausgeben")
    ap.add_argument("--decimals", type=int, default=3, help="Nachkommastellen der Koordinaten (3 ≈ 100 m)")
    ap.add_argument("--pretty", action="store_true", help="lesbar: Kopf und Features zeilenweise")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    files = sorted(glob.glob(os.path.join(a.pred, "predictors_*.nc")))
    if not files:
        raise SystemExit(f"Keine predictors_*.nc in {a.pred}")

    clip = None if a.no_clip else load_clip(a.clip)

    items, lat, lon, run_str, run_dt = [], None, None, "?", None
    for fn in files:
        ds = xr.open_dataset(fn)
        if "RAIN_MM" not in ds or "T2M" not in ds:
            raise SystemExit("RAIN_MM/T2M fehlen in den predictors_*.nc -> strikecast_download.py und "
                             "predict_strikecast_icon.py mit RAIN_GSP/RAIN_CON erneut laufen lassen (--clean).")
        run_str = f"{ds.attrs.get('date', '?')} {ds.attrs.get('run', '??Z')}"
        run_dt = pd.Timestamp(f"{ds.attrs['date']} {str(ds.attrs['run'])[:2]}:00")
        lat, lon = ds["latitude"].values, ds["longitude"].values
        t = pd.to_datetime(ds["time"].values)
        interval = int(ds.attrs.get("interval_hours", 1))

        rain = ds["RAIN_MM"].isel(time=0).values.astype(np.float64)
        t2m_c = ds["T2M"].isel(time=0).values.astype(np.float64) - 273.15
        tg_c = (ds["TG"].isel(time=0).values.astype(np.float64) - 273.15) if "TG" in ds else None
        items.append((t[0], t[-1], interval, rain, t2m_c, tg_c))
        ds.close()
    items.sort(key=lambda x: x[0])

    inside = None
    if clip is not None:
        inside = contains_xy(clip, *np.meshgrid(lon, lat))   # Gitterpunkte innerhalb des Umrisses

    ref = run_dt if a.start is None else run_dt.normalize() + pd.Timedelta(hours=a.start)
    groups = {}
    for it in items:
        key = ref + ((it[0] - ref) // pd.Timedelta(hours=24)) * pd.Timedelta(hours=24)
        groups.setdefault(key, []).append(it)

    windows = []
    for key, g in sorted(groups.items()):
        hours = sum(x[2] for x in g)
        if hours < 24 and not a.partial:
            print(f"  (Fenster ab {key:%d.%m. %H} UTC: nur {hours} h vorhanden, übersprungen; --partial zum Erzwingen)")
            continue
        t_start, t_end = g[0][0], g[-1][1]

        # Gefrierender Regen: Regen bei T2m oder Oberfläche < Schwelle
        ice = np.zeros_like(g[0][3], dtype=bool)
        for x in g:
            rain, t2m_c, tg_c = x[3:]
            cold = t2m_c < a.temp
            if tg_c is not None:
                cold |= tg_c < a.temp
            ice |= (rain >= a.rain_min) & cold

        p = smooth(neighbourhood(ice, lat, lon, a.radius_km), lat, lon, a.smooth_km)
        feats = prob_to_features(p, lat, lon, decimals=a.decimals)
        p_win = p
        if clip is not None:
            feats = clip_features(feats, clip, a.decimals)
            if inside.any():
                p_win = np.where(inside, p, np.nan)          # has_risk nur innerhalb des Clips
        w = make_window(t_start, t_end, hours, p_win)
        windows.append((w, feats))
        print(f"  + {w['valid_from']} – {w['valid_to']}  ({hours} h, "
              f"Risiko: {'ja' if w['has_risk'] else 'nein'}, {len(feats)} Fläche(n))")

    if not windows:
        raise SystemExit("Kein Fenster erzeugt (evtl. --partial verwenden)")
    for pth in write_days(a.out, windows, run_str, compact=not a.pretty):
        print(f"  → {pth}")

    print("✅ Fertig!")


if __name__ == "__main__":
    main()