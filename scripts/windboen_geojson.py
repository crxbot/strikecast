#!/usr/bin/env python3
"""
windboen_geojson.py  –  Windböen je Tagesfenster als GeoJSON

Klassen (km/h):  50–80 (gelb) | 80–110 (orange) | > 110 (rot)

Fenster: dieselben Zeiträume wie bei Gewitter/Gefrierendem Regen/Schnee (run_windows in tools/windows.py).

Liest nur die predictors_*.nc (--pred, Standard data/output) und nimmt das Feld VMAX_KMH
(maximale Böe im 1-h-Fenster in km/h, von tools/predict.py aus VMAX_10M berechnet).
Je Gitterpunkt zählt das MAXIMUM über alle Stunden des Fensters. Es gibt bewusst keinen Radius und
keine Glättung: Eingefärbt ist genau dort, wo das Modell im Zeitraum die Schwelle erreicht.

Ausgabe: <out>/tag1/latest.geojson, tag2, tag3
Kopf: name, run, unit, valid_from, valid_to, window_hours, has_risk, max_kmh, method
Properties je Feature: label, color, fill, kmh_min, kmh_max (null bei der obersten Klasse)

Aufruf: python scripts/windboen_geojson.py [--pred data/output] [--out windboen] [--pretty]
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
from shapely import contains_xy  # noqa: E402
from shapely.geometry import MultiPolygon, mapping, shape  # noqa: E402
from shapely.geometry.polygon import orient  # noqa: E402

# Konturen, Zuschnitt und Schreiben wie bei Schnee / Gefrierendem Regen
from gefrregen_geojson import _polygons, clip_features, fix_geom, field_to_features, load_clip, write_geojson  # noqa: E402

TITLE = "Windböen"
LEVELS = np.array([50.0, 80.0, 110.0, 10000.0])
NAMES = ["50–80 km/h", "80–110 km/h", "> 110 km/h"]
COLORS = ["#ffd600", "#ff9100", "#e53935"]          # gelb, orange, rot
METHOD = "Maximale Windböen (VMAX_10M) im Zeitfenster aus ICON-EU eines Modelllaufs"


def load_gusts(pred_dir):
    """Liest alle predictors_*.nc -> (Liste (t_start, t_ende, interval_h, VMAX_KMH), lat, lon, Lauf als Timestamp)."""
    files = sorted(glob.glob(os.path.join(pred_dir, "predictors_*.nc")))
    if not files:
        raise SystemExit(f"Keine predictors_*.nc in {pred_dir}")
    items, lat, lon, run = [], None, None, None
    for fn in files:
        ds = xr.open_dataset(fn)
        if "VMAX_KMH" not in ds:
            raise SystemExit("VMAX_KMH fehlt in den predictors_*.nc -> tools/predict.py (mit --clean) erneut laufen lassen.")
        run = pd.Timestamp(f"{ds.attrs['date']} {str(ds.attrs['run'])[:2]}:00")
        lat, lon = ds["latitude"].values, ds["longitude"].values
        t = pd.to_datetime(ds["time"].values)
        interval = int(ds.attrs.get("interval_hours", 1))
        items.append((t[0], t[-1], interval, ds["VMAX_KMH"].isel(time=0).values.astype(np.float64)))
        ds.close()
    items.sort(key=lambda x: x[0])
    return items, lat, lon, run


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
    ap.add_argument("--out", default="windboen", help="Ausgabeordner (-> <out>/tag1/latest.geojson, tag2, tag3)")
    ap.add_argument("--clip", default="json/deutschland.json", help="GeoJSON, auf das geschnitten wird")
    ap.add_argument("--no-clip", action="store_true", help="nicht auf --clip zuschneiden")
    ap.add_argument("--decimals", type=int, default=3, help="Nachkommastellen der Koordinaten")
    ap.add_argument("--pretty", action="store_true", help="lesbar: Kopf und Features zeilenweise")
    a = ap.parse_args()

    items, lat, lon, run = load_gusts(a.pred)

    clip = None if a.no_clip else load_clip(a.clip)
    inside = None if clip is None else contains_xy(clip, *np.meshgrid(lon, lat))

    for n, (ws, we) in enumerate(run_windows(run), start=1):
        h0 = int((ws - run).total_seconds() // 3600)
        h1 = int((we - run).total_seconds() // 3600)
        idx = [x for x in items if x[0] >= ws and x[1] <= we]
        if sum(x[2] for x in idx) < h1 - h0:
            raise SystemExit(f"tag{n} ({ws:%d.%m. %H}Z–{we:%d.%m. %H}Z): Fenster unvollständig "
                             f"({sum(x[2] for x in idx)} von {h1 - h0} h in den predictors_*.nc)")

        # stärkste Böe je Gitterpunkt im Fenster (kein Radius, keine Glättung)
        gust = np.nan_to_num(np.max([x[3] for x in idx], axis=0), nan=0.0)

        feats = field_to_features(gust, lat, lon, LEVELS, NAMES, COLORS,
                                  with_prob=False, decimals=a.decimals)
        for ft in feats:
            i = NAMES.index(ft["properties"]["label"])
            ft["properties"]["kmh_min"] = float(LEVELS[i])
            ft["properties"]["kmh_max"] = float(LEVELS[i + 1]) if i < len(NAMES) - 1 else None

        values = gust
        if clip is not None:
            feats = repair(clip_features(feats, clip, a.decimals))
            if inside.any():
                values = gust[inside]                         # has_risk/max_kmh nur innerhalb des Umrisses
        vmax = float(np.nanmax(values))

        window = {
            "unit": "km/h",
            "valid_from": f"{ws:%Y-%m-%dT%H:%M:%S}Z",
            "valid_to": f"{we:%Y-%m-%dT%H:%M:%S}Z",
            "window_hours": h1 - h0,
            "has_risk": bool(vmax >= LEVELS[0]),
            "max_kmh": round(vmax),
            "method": METHOD,
        }
        day_dir = os.path.join(a.out, f"tag{n}")
        os.makedirs(day_dir, exist_ok=True)
        path = os.path.join(day_dir, "latest.geojson")
        write_geojson(path, window, feats, f"{run:%Y%m%d %H}Z", title=TITLE, compact=not a.pretty)
        print(f"  + tag{n}: {window['valid_from']} – {window['valid_to']}  "
              f"(max {window['max_kmh']} km/h, {len(feats)} Klasse(n)) → {path}")

    print("✅ Fertig!")


if __name__ == "__main__":
    main()