#!/usr/bin/env python3
"""
schnee_geojson.py  –  Neuschnee je Tagesfenster als GeoJSON

Klassen (cm im Fenster): 1–5 | 5–10 | 10–20 | 20–40 | ≥ 40

Fenster: dieselben Zeiträume wie bei Gewitter/Gefrierendem Regen (run_windows in tools/windows.py).
Es zählt nur der Schnee, der im jeweiligen Zeitraum fällt, keine festen 24 h:
  00Z: tag1 00 -> 06 UTC Folgetag (30 h) | 06Z: 06 -> 06 (24 h) | 12Z: 12 -> 06 (18 h) | 18Z: 18 -> 06 (12 h)
  tag2 und tag3 immer 06 -> 06 UTC (24 h).

Liest nur noch die predictors_*.nc (--pred, Standard data/output) und summiert das Feld SNOW_CM
(Neuschnee in cm je 1-h-Fenster, von tools/predict.py aus SNOW_GSP + SNOW_CON berechnet) über das Fenster.
Die Umrechnung mm Wasseräquivalent -> cm (SNOW_CM_PER_MM, 1.0 = Verhältnis 10:1) steht in tools/predict.py.
Radius: je Gitterpunkt zählt das MAXIMUM im Umkreis von --radius-km (Standard 15), danach leichte Glättung.
Die Karte zeigt also "bis zu X cm in der Nähe"; auch max_cm bezieht sich darauf.
Setzen/Schmelzen ist nicht berücksichtigt (gefallener Schnee, nicht Schneehöhe am Boden).

Ausgabe: <out>/tag1/latest.geojson, tag2, tag3
Kopf: name, run, unit, valid_from, valid_to, window_hours, has_risk, max_cm, method
Properties je Feature: label, color, fill, cm_min, cm_max (null bei der obersten Klasse)

Aufruf: python scripts/schnee_geojson.py [--pred data/output] [--out schnee] [--pretty]
"""
import argparse
import glob
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))   # windows.py
from windows import run_windows  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402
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
METHOD = "Neuschnee im Zeitfenster aus SNOW_GSP + SNOW_CON eines Modelllaufs (10:1, ohne Setzen/Schmelzen)"   # Radius wird in main() angehängt


def load_snow(pred_dir):
    """Liest alle predictors_*.nc -> (Liste (t_start, t_ende, interval_h, SNOW_CM), lat, lon, Lauf als Timestamp)."""
    files = sorted(glob.glob(os.path.join(pred_dir, "predictors_*.nc")))
    if not files:
        raise SystemExit(f"Keine predictors_*.nc in {pred_dir}")
    items, lat, lon, run = [], None, None, None
    for fn in files:
        ds = xr.open_dataset(fn)
        if "SNOW_CM" not in ds:
            raise SystemExit("SNOW_CM fehlt in den predictors_*.nc -> tools/predict.py (mit --clean) erneut laufen lassen.")
        run = pd.Timestamp(f"{ds.attrs['date']} {str(ds.attrs['run'])[:2]}:00")
        lat, lon = ds["latitude"].values, ds["longitude"].values
        t = pd.to_datetime(ds["time"].values)
        interval = int(ds.attrs.get("interval_hours", 1))
        items.append((t[0], t[-1], interval, ds["SNOW_CM"].isel(time=0).values.astype(np.float64)))
        ds.close()
    items.sort(key=lambda x: x[0])
    return items, lat, lon, run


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
    ap.add_argument("--pred", default="data/output", help="Ordner mit predictors_*.nc")
    ap.add_argument("--out", default="schnee", help="Ausgabeordner (-> <out>/tag1/latest.geojson, tag2, tag3)")
    ap.add_argument("--radius-km", type=float, default=15.0, help="Maximum im Umkreis (0 = aus)")
    ap.add_argument("--sigma-km", type=float, default=5.0, help="leichte Gauß-Glättung (0 = aus)")
    ap.add_argument("--upsample", type=int, default=4, help="Verfeinerung für rundere Konturen (1 = aus)")
    ap.add_argument("--clip", default="json/deutschland.json", help="GeoJSON, auf das geschnitten wird")
    ap.add_argument("--no-clip", action="store_true", help="nicht auf --clip zuschneiden")
    ap.add_argument("--decimals", type=int, default=3, help="Nachkommastellen der Koordinaten")
    ap.add_argument("--pretty", action="store_true", help="lesbar: Kopf und Features zeilenweise")
    a = ap.parse_args()

    items, lat, lon, run = load_snow(a.pred)
    dlat_km = abs(float(lat[1] - lat[0])) * 111.0
    dlon_km = abs(float(lon[1] - lon[0])) * 111.0 * np.cos(np.radians(float(np.mean(lat))))

    clip = None if a.no_clip else load_clip(a.clip)
    inside = None if clip is None else contains_xy(clip, *np.meshgrid(lon, lat))

    for n, (ws, we) in enumerate(run_windows(run), start=1):
        h0 = int((ws - run).total_seconds() // 3600)
        h1 = int((we - run).total_seconds() // 3600)
        idx = [x for x in items if x[0] >= ws and x[1] <= we]
        if sum(x[2] for x in idx) < h1 - h0:
            raise SystemExit(f"tag{n} ({ws:%d.%m. %H}Z–{we:%d.%m. %H}Z): Fenster unvollständig "
                             f"({sum(x[2] for x in idx)} von {h1 - h0} h in den predictors_*.nc)")
        snow = np.sum([x[3] for x in idx], axis=0)           # cm Neuschnee im Fenster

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
            "unit": "cm",
            "valid_from": f"{ws:%Y-%m-%dT%H:%M:%S}Z",
            "valid_to": f"{we:%Y-%m-%dT%H:%M:%S}Z",
            "window_hours": h1 - h0,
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