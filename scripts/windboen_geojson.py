#!/usr/bin/env python3
"""
windboen_geojson.py  –  Windböen-Outlook als Nachbarschaftswahrscheinlichkeit (GeoJSON)

Aus EINEM deterministischen ICON-EU-Lauf (kein echtes Ensemble). Je Tagesfenster und je Schwelle:

  1. Stärkste Böe je Gitterpunkt im Fenster (VMAX_KMH, Maximum über alle Stunden).
  2. Weiche Schwelle:  p_event = expit((Böe - Schwelle) / --soft-width)      (0 = harte Schwelle)
  3. Nachbarschaft:    Mittelwert von p_event im Kreis (Radius je Schwelle), Gauß-Glättung (--sigma-km),
                       Hochinterpolation (--upsample) -> Prozent.
  4. Konturen bei 5 / 15 / 30 / 50 % -> gefüllte Flächen, zugeschnitten auf --clip.

Das Ergebnis ist ein Modell-Signal in Prozent, keine kalibrierte Wahrscheinlichkeit.

Schwellen (angelehnt an DWD-Warnstufen):  >= 50 km/h (Windböen) | >= 65 km/h (Sturmböen)
                                          | >= 90 km/h (schwere Sturmböen) | >= 105 km/h (orkanartige Böen)
Radien (km):                               40 | 40 | 50 | 75  (überschreibbar mit --radii)

Je Schwelle ein eigener Ordner (wie ein eigener Typ, mit tag1/tag2/tag3 und metadata.json):
  <out>50/tag1/latest.geojson, <out>65/tag1/latest.geojson, <out>90/..., <out>105/...   (Standard --out windboen)
Kopf: name, run, unit, threshold_kmh, radius_km, valid_from, valid_to, window_hours, has_risk,
      max_prob, method, max_kmh (stärkste Böe im Fenster innerhalb des Umrisses)
Properties je Feature: label, color, fill, prob_min, prob_max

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
from scipy.special import expit  # noqa: E402
from shapely import contains_xy  # noqa: E402
from shapely.geometry import MultiPolygon, mapping, shape  # noqa: E402
from shapely.geometry.polygon import orient  # noqa: E402

# Konturen, Nachbarschaftsfeld, Zuschnitt und Schreiben wie bei Gefrierendem Regen
from gefrregen_geojson import (_polygons, clip_features, field_to_features, fix_geom,  # noqa: E402
                               load_clip, make_window, prob_field, write_geojson)

TITLE = "Windböen"
THRESHOLDS = [50, 65, 90, 105]              # km/h
RADII_KM = [40.0, 40.0, 50.0, 75.0]         # je Schwelle
PROB_LEVELS = np.array([5.0, 15.0, 30.0, 50.0, 100.0])
PROB_NAMES = ["5–15 %", "15–30 %", "30–50 %", "≥ 50 %"]
PROB_COLORS = ["#ffee58", "#ffa726", "#ef5350", "#8e24aa"]
METHOD = "Nachbarschaftswahrscheinlichkeit der Böen (VMAX_10M) eines ICON-EU-Modelllaufs (kein Ensemble)"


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


def exceed_prob(gust, thresh, soft_width):
    """Weiche Variante von 'Böe >= thresh' -> 0..1 (soft_width <= 0: harte Schwelle)."""
    if soft_width > 0:
        return expit((gust - thresh) / soft_width).astype(np.float32)
    return (gust >= thresh).astype(np.float32)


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
    ap.add_argument("--out", default="windboen",
                    help="Ordnerpräfix; je Schwelle <out><km/h>/tagN/latest.geojson (z. B. windboen50/tag1/latest.geojson)")
    ap.add_argument("--radii", default=",".join(f"{r:g}" for r in RADII_KM),
                    help=f"Nachbarschaftsradien in km, je Schwelle {THRESHOLDS} (kommagetrennt)")
    ap.add_argument("--soft-width", type=float, default=3.0,
                    help="Breite der weichen Böenschwelle in km/h (0 = harte Schwelle)")
    ap.add_argument("--sigma-km", type=float, default=10.0, help="Gauß-Glättung in km (0 = aus)")
    ap.add_argument("--upsample", type=int, default=4, help="Verfeinerung des Gitters für runde Konturen (1 = aus)")
    ap.add_argument("--clip", default="json/deutschland.json", help="GeoJSON, auf das geschnitten wird")
    ap.add_argument("--no-clip", action="store_true", help="nicht auf --clip zuschneiden")
    ap.add_argument("--decimals", type=int, default=3, help="Nachkommastellen der Koordinaten")
    ap.add_argument("--pretty", action="store_true", help="lesbar: Kopf und Features zeilenweise")
    a = ap.parse_args()

    radii = [float(x) for x in a.radii.split(",")]
    if len(radii) != len(THRESHOLDS):
        raise SystemExit(f"--radii braucht {len(THRESHOLDS)} Werte (für {THRESHOLDS} km/h)")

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

        # stärkste Böe je Gitterpunkt im Fenster; expit ist monoton, daher reicht das Maximum vorab
        gust = np.nan_to_num(np.max([x[3] for x in idx], axis=0), nan=0.0)
        vmax = float(np.nanmax(gust[inside] if clip is not None and inside.any() else gust))

        for thr, radius in zip(THRESHOLDS, radii):
            p_event = exceed_prob(gust, thr, a.soft_width)
            p, p_fine, lat_f, lon_f = prob_field(p_event, lat, lon, radius, a.sigma_km, a.upsample)

            feats = field_to_features(p_fine, lat_f, lon_f, PROB_LEVELS, PROB_NAMES, PROB_COLORS,
                                      with_prob=True, decimals=a.decimals)
            p_win = p
            if clip is not None:
                feats = repair(clip_features(feats, clip, a.decimals))
                if inside.any():
                    p_win = np.where(inside, p, np.nan)       # has_risk/max_prob nur innerhalb des Umrisses

            w = make_window(ws, we, h1 - h0, p_win, PROB_LEVELS, METHOD, with_prob=True)
            window = {"unit": "km/h", "threshold_kmh": thr, "radius_km": radius, **w, "max_kmh": round(vmax)}

            day_dir = os.path.join(f"{a.out}{thr}", f"tag{n}")
            os.makedirs(day_dir, exist_ok=True)
            path = os.path.join(day_dir, "latest.geojson")
            write_geojson(path, window, feats, f"{run:%Y%m%d %H}Z",
                          title=f"{TITLE} ≥ {thr} km/h", compact=not a.pretty)
            print(f"  + tag{n} ≥{thr} km/h: {w['valid_from']} – {w['valid_to']}  "
                  f"(max {w['max_prob']} %, {len(feats)} Klasse(n)) → {path}")

    print("✅ Fertig!")


if __name__ == "__main__":
    main()