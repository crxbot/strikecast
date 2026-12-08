#!/usr/bin/env python3
"""
schnee_geojson.py  –  Neuschnee je 24 h als GeoJSON

Klassen (cm/24 h): 0,1–5 | 5–10 | 10–20 | 20–40 | ≥ 40

Fenster: immer volle 24 h ab Laufstunde (siehe snow_windows in tools/windows.py), z. B. 06Z-Lauf:
  tag1 06 UTC -> 06 UTC (Folgetag), tag2 und tag3 jeweils die nächsten 24 h.

Liest direkt die GRIB-Dateien in data/ (nicht die predictors_*.nc, die bei 12Z/18Z vor 72 h enden):
  Neuschnee = (SNOW_GSP + SNOW_CON am Fensterende) - (dasselbe am Fensteranfang)
Umrechnung mm Wasseräquivalent -> cm über SNOW_CM_PER_MM aus tools/predict.py (1.0 = Verhältnis 10:1).
Radius: je Gitterpunkt zählt das MAXIMUM im Umkreis von --radius-km (Standard 15), danach leichte Glättung.
Die Karte zeigt also "bis zu X cm in der Nähe"; auch max_cm bezieht sich darauf.
Setzen/Schmelzen ist nicht berücksichtigt (gefallener Schnee, nicht Schneehöhe am Boden).

Ausgabe: <out>/tag1/latest.geojson, tag2, tag3
Kopf: name, run, unit, valid_from, valid_to, window_hours, has_risk, max_cm, method
Properties je Feature: label, color, fill, cm_min, cm_max (null bei der obersten Klasse)

Aufruf: python scripts/schnee_geojson.py [--out schnee] [--pretty]
"""
import argparse
import os
import sys
from datetime import timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))   # windows.py, predict.py
import download as sc  # noqa: E402
import predict  # noqa: E402
from windows import snow_windows  # noqa: E402

import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter, maximum_filter, zoom  # noqa: E402
from shapely import contains_xy  # noqa: E402
from shapely.geometry import MultiPolygon, mapping, shape  # noqa: E402
from shapely.geometry.polygon import orient  # noqa: E402

# Konturen, Zuschnitt und Schreiben wie beim gefrierenden Regen
from gefrregen_geojson import _polygons, clip_features, fix_geom, field_to_features, load_clip, write_geojson  # noqa: E402

TITLE = "Schneefall"
LEVELS = np.array([1.0, 5.0, 10.0, 20.0, 40.0, 10000.0])
NAMES = ["1–5 cm", "5–10 cm", "10–20 cm", "20–40 cm", "≥ 40 cm"]
COLORS = ["#b3e5fc", "#42a5f5", "#1a4fb4", "#7b1fa2", "#e91e63"]
METHOD = "Neuschnee aus SNOW_GSP + SNOW_CON eines Modelllaufs (10:1, ohne Setzen/Schmelzen)"   # Radius wird in main() angehängt


def accumulated(run, h):
    """Seit Laufbeginn gefallener Schnee (cm) bei Schritt h."""
    if h == 0:
        return np.zeros((predict.TARGET_LAT.size, predict.TARGET_LON.size), dtype=np.float32)
    total = predict.read_2d(run, "snow_gsp", h) + predict.read_2d(run, "snow_con", h)
    return total * predict.SNOW_CM_PER_MM


def neighborhood_max(field, radius_km, dlat_km, dlon_km):
    """Maximum je Gitterpunkt über einen Kreis mit radius_km."""
    ry, rx = int(radius_km / dlat_km), int(radius_km / dlon_km)
    y, x = np.mgrid[-ry:ry + 1, -rx:rx + 1]
    circle = (y * dlat_km) ** 2 + (x * dlon_km) ** 2 <= radius_km ** 2
    return maximum_filter(field, footprint=circle, mode="nearest")


def repair(feats):
    """Durch das Runden nach dem Zuschneiden können Ränder sich selbst schneiden (z. B. an der Küste)."""
    for ft in feats:
        g = shape(ft["geometry"])
        if not g.is_valid:
            polys = [orient(p, 1.0) for p in _polygons(fix_geom(g))]
            ft["geometry"] = mapping(polys[0] if len(polys) == 1 else MultiPolygon(polys))
    return feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="schnee", help="Ausgabeordner (-> <out>/tag1/latest.geojson, tag2, tag3)")
    ap.add_argument("--radius-km", type=float, default=15.0, help="Maximum im Umkreis (0 = aus)")
    ap.add_argument("--sigma-km", type=float, default=5.0, help="leichte Gauß-Glättung (0 = aus)")
    ap.add_argument("--upsample", type=int, default=4, help="Verfeinerung für rundere Konturen (1 = aus)")
    ap.add_argument("--clip", default="json/deutschland.json", help="GeoJSON, auf das geschnitten wird")
    ap.add_argument("--no-clip", action="store_true", help="nicht auf --clip zuschneiden")
    ap.add_argument("--decimals", type=int, default=3, help="Nachkommastellen der Koordinaten")
    ap.add_argument("--pretty", action="store_true", help="lesbar: Kopf und Features zeilenweise")
    a = ap.parse_args()

    predict.DATA = Path(a.data)
    runs = sc.list_local_runs(a.data)
    if not runs:
        raise SystemExit(f"Keine lokalen Läufe in {a.data}/ gefunden")
    run = runs[-1].astimezone(timezone.utc)

    lat, lon = predict.TARGET_LAT, predict.TARGET_LON
    dlat_km = abs(float(lat[1] - lat[0])) * 111.0
    dlon_km = abs(float(lon[1] - lon[0])) * 111.0 * np.cos(np.radians(float(np.mean(lat))))

    clip = None if a.no_clip else load_clip(a.clip)
    inside = None if clip is None else contains_xy(clip, *np.meshgrid(lon, lat))

    for n, (ws, we) in enumerate(snow_windows(run), start=1):
        h0 = int((ws - run).total_seconds() // 3600)
        h1 = int((we - run).total_seconds() // 3600)
        try:
            snow = np.maximum(accumulated(run, h1) - accumulated(run, h0), 0.0).astype(np.float64)
        except FileNotFoundError as e:
            raise SystemExit(f"tag{n}: Datei fehlt: {e}")

        if a.radius_km > 0:
            snow = neighborhood_max(snow, a.radius_km, dlat_km, dlon_km)
        if a.sigma_km > 0:
            snow = gaussian_filter(snow, sigma=(a.sigma_km / dlat_km, a.sigma_km / dlon_km), mode="nearest")

        fine, lat_f, lon_f = snow, lat, lon
        if a.upsample > 1:
            fine = zoom(snow, a.upsample, order=1)            # linear: keine Überschwinger
            lat_f = np.linspace(lat[0], lat[-1], fine.shape[0])
            lon_f = np.linspace(lon[0], lon[-1], fine.shape[1])

        feats = field_to_features(fine, lat_f, lon_f, LEVELS, NAMES, COLORS,
                                  with_prob=False, decimals=a.decimals)
        for ft in feats:
            i = NAMES.index(ft["properties"]["label"])
            ft["properties"]["cm_min"] = float(LEVELS[i])
            ft["properties"]["cm_max"] = float(LEVELS[i + 1]) if i < len(NAMES) - 1 else None

        values = snow
        if clip is not None:
            feats = repair(clip_features(feats, clip, a.decimals))
            if inside.any():
                values = snow[inside]                         # has_risk/max_cm nur innerhalb des Umrisses
        vmax = float(np.nanmax(values))

        window = {
            "unit": "cm/24h",
            "valid_from": f"{ws:%Y-%m-%dT%H:%M:%S}Z",
            "valid_to": f"{we:%Y-%m-%dT%H:%M:%S}Z",
            "window_hours": 24,
            "has_risk": bool(vmax >= LEVELS[0]),
            "max_cm": round(vmax, 1),
            "method": METHOD + (f", Maximum im Umkreis von {a.radius_km:g} km" if a.radius_km > 0 else ""),
        }
        day_dir = os.path.join(a.out, f"tag{n}")
        os.makedirs(day_dir, exist_ok=True)
        path = os.path.join(day_dir, "latest.geojson")
        write_geojson(path, window, feats, f"{run:%Y%m%d %H}Z", title=TITLE, compact=not a.pretty)
        print(f"  + tag{n}: {window['valid_from']} – {window['valid_to']}  "
              f"(max {window['max_cm']} cm, {len(feats)} Klasse(n)) → {path}")

    print("✅ Fertig!")


if __name__ == "__main__":
    main()