#!/usr/bin/env python3
"""
gewitter_geojson.py  –  Gewitterwahrscheinlichkeit als GeoJSON (Stufen 0, 5, 10, ... 100 %)

Liest data/output/predictors_*.nc (von predict_strikecast_icon.py), berechnet die Wahrscheinlichkeit
mit dem XGBoost-Modell aus dem Repo lightning_modelling (<models-dir>/xgb.pkl)
und schreibt pro Tag/Fenster eine Datei in den Ordner gewitter/ (Standard).

Das Modell erwartet fünf Eingaben in den Einheiten seines Trainings (ERA5): Feuchte als Anteil 0-1
(die predictors-Dateien haben Prozent -> wird hier durch 100 geteilt), cp in m/h.
Eingaben werden mit dem Scaler des Repos normalisiert (Werte unten aus data/scaler/scaler_full.pkl).
Zum Laden der Pickle-Datei: xgboost==3.1.1 und scikit-learn==1.7.0 (wie im Repo gepinnt).

Pro Fenster und 5-%-Klasse entsteht ein Feature (Polygon/MultiPolygon, Löcher korrekt)
mit den Properties: prob_min, prob_max, label, color, fill.
Jeder Tag/jedes Fenster wird eine eigene Datei: <out>/tag1/latest.geojson, <out>/tag2/latest.geojson, ...
Die Gültigkeit (valid_from/valid_to, UTC), run, model, window_hours und max_prob stehen einmal im Kopf der Datei,
nie in den einzelnen Polygonen.

Die Polygone werden auf den Umriss aus --clip (Standard json/deutschland.json) geschnitten;
max_prob im Kopf bezieht sich nur auf Gitterpunkte innerhalb des Umrisses. --no-clip schaltet das ab.
"""
import argparse
import glob
import json
import os
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))   # windows.py
from windows import run_windows  # noqa: E402

import numpy as np
import pandas as pd
import xarray as xr
from contourpy import FillType, contour_generator
from scipy.ndimage import convolve
from shapely import contains_xy, make_valid
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

VAR_TYPE = "gewitter"
MODEL_NAME = "xgb"
MODELS_PATH = "tools/"           # xgb.pkl
BLOCK_HOURS = 3     # Blocklänge für --combine block (Annahme, nicht kalibriert)

LEVELS = np.arange(0, 105, 5)          # Grenzen 0,5,...,100 -> 20 Klassen
_COLORS = ["#ffffff", "#d9f0d3", "#a6dba0", "#5aae61", "#1b7837", "#f7f700",
           "#fdc22b", "#fd8d3c", "#f03b20", "#bd0026", "#800026", "#7a0177", "#49006a"]


def class_colors(n):
    """n Farben (Hex) per linearer Interpolation der Farbliste (entspricht der alten Colormap)."""
    rgb = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in _COLORS], dtype=float)
    pos = np.linspace(0, 1, len(rgb))
    xs = (np.arange(n) + 0.5) / n
    out = np.stack([np.interp(xs, pos, rgb[:, k]) for k in range(3)], axis=1).round().astype(int)
    return ["#%02x%02x%02x" % tuple(c) for c in out]


COLORS = class_colors(len(LEVELS) - 1)


# -------------------------------------------------------
# Eingaben für das XGBoost-Modell
# -------------------------------------------------------
# Kanalreihenfolge wie im Training: MU_LI, MU_MIXR, RH_500850, cp, lsm
ML_ORDER = ("MU_LI", "MU_MIXR", "RHmean", "mcpr", "lsm")
# Mittelwert / Standardabweichung des Trainings (aus data/scaler/scaler_full.pkl, StandardScaler)
ML_MEAN = np.array([3.085722, 5.7506557, 0.49396226, 4.3215674e-05, 0.51825356], dtype=np.float32)
ML_SCALE = np.array([3.8816628, 4.086744, 0.21837673, 0.00019622735, 0.48005262], dtype=np.float32)
# Begrenzung der Eingaben vor der Normalisierung, in den Einheiten der predictors-Dateien
# (Feuchte hier noch in %). Grobe Grenzen nach den Beispieldaten des Repos, bei Bedarf anpassen.
ML_CLIP = {
    "MU_LI":   (-15.0, 15.0),     # K
    "MU_MIXR": (0.0, 25.0),       # g/kg
    "RHmean":  (0.0, 100.0),      # %
    "mcpr":    (0.0, 0.0105),     # m pro Stunde
    "lsm":     (0.0, 1.0),
}


def ml_features(ds2d):
    """predictors (2D) -> normalisierte Eingabe der Form (lat, lon, 5)."""
    cols = []
    for name in ML_ORDER:
        lo, hi = ML_CLIP[name]
        v = np.clip(ds2d[name].values.astype(np.float64), lo, hi)
        if name == "RHmean":
            v = v / 100.0                      # Prozent (predictors-Dateien) -> Anteil 0-1 (Training)
        cols.append(v)
    X = np.stack(cols, axis=-1).astype(np.float32)
    return (X - ML_MEAN) / ML_SCALE


def make_predictor(models_dir):
    """Lädt xgb.pkl und liefert eine Funktion  ds2d -> prob (0..1)  pro Zelle und Stunde."""
    path = Path(models_dir) / "xgb.pkl"
    if not path.exists():
        raise SystemExit(f"{path} nicht gefunden (--models-dir)")
    with open(path, "rb") as fh:
        model = pickle.load(fh)

    def predict(ds2d):
        X = ml_features(ds2d)
        p = model.predict_proba(X.reshape(-1, X.shape[-1]))[:, 1]
        return np.clip(np.nan_to_num(p.reshape(X.shape[:-1]), nan=0.0), 0.0, 1.0)
    return predict


# -------------------------------------------------------
# Wahrscheinlichkeit
# -------------------------------------------------------
def compute_probability(ds2d, predict, interval_hours=1):
    """predict: Funktion ds2d -> 1-h-Wahrscheinlichkeit (0..1). Rückgabe: Wahrscheinlichkeit in % für das Intervall."""
    prob = predict(ds2d)

    n_high = int((prob > 0.5).sum())
    if n_high:
        print(f"  ⚠️  {n_high} Gitterpunkte mit prob_1h > 50 % (max {prob.max():.3f})")

    ih = max(1, int(interval_hours))
    return np.clip((1.0 - np.power(1.0 - prob, ih)) * 100.0, 0.0, 100.0)


A_REF_KM2 = (0.25 * 111.195) ** 2 * np.cos(np.radians(45.0))   # 0,25°-Zelle bei 45°N ≈ 546 km² -> k(40 km) = 9,2


def radius_prob(prob, lat, lon, radius_km, ref_km2=A_REF_KM2):
    """Wahrscheinlichkeit für >=1 Gewitter im Umkreis radius_km (in %), konsistent zu 1-(1-p)**9.2.
    prob: Wahrscheinlichkeit in % (Skala einer ~0,25°-Zelle)."""
    if radius_km <= 0:
        return prob
    dy = abs(float(lat[1] - lat[0])) * 111.195
    dx = abs(float(lon[1] - lon[0])) * 111.195 * np.cos(np.radians(float(np.mean(lat))))
    ry, rx = int(np.ceil(radius_km / dy)), int(np.ceil(radius_km / dx))
    yy, xx = np.mgrid[-ry:ry + 1, -rx:rx + 1]
    disk = (((yy * dy) ** 2 + (xx * dx) ** 2) <= radius_km ** 2).astype(float)
    disk /= disk.sum()                                   # Mittelwert statt Summe
    k = np.pi * radius_km ** 2 / ref_km2                 # äquivalente Zahl unabhängiger Zellen (9,2 bei 40 km)
    logq = np.log1p(-np.clip(prob / 100.0, 0.0, 1.0 - 1e-6))
    m = convolve(logq, disk, mode="nearest")
    return np.clip((1.0 - np.exp(k * m)) * 100.0, 0.0, 100.0)


# -------------------------------------------------------
# Clipping
# -------------------------------------------------------
def load_clip(path):
    """GeoJSON (Feature/FeatureCollection/Geometry) -> eine vereinigte Shapely-Geometrie."""
    with open(path, encoding="utf-8") as fh:
        gj = json.load(fh)
    feats = gj["features"] if gj.get("type") == "FeatureCollection" else [gj]
    geoms = [shape(f["geometry"] if "geometry" in f else f) for f in feats]
    g = unary_union(geoms)
    return g if g.is_valid else make_valid(g)


def _polygons(g):
    """Alle Polygon-Anteile einer beliebigen Geometrie (Linien/Punkte aus Schnitten fallen weg)."""
    if g.is_empty:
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
        g = shape(ft["geometry"])
        if not g.is_valid:
            g = make_valid(g)
        polys = [orient(p, 1.0) for p in _polygons(g.intersection(clip))]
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


def prob_to_features(prob, lat, lon, min_level=5, decimals=3):
    """Füllkonturen je 5-%-Klasse -> Liste von GeoJSON-Features (ohne Zeitinfo)."""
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
                "prob_min": lo, "prob_max": hi,
                "label": f"{lo:.0f}–{hi:.0f} %",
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
        "max_prob": round(float(np.nanmax(prob)), 1),
    }


def _j(x):
    return json.dumps(x, separators=(",", ":"), ensure_ascii=False)


def write_geojson(path, window, features, run_str, title="Gewitterwahrscheinlichkeit", compact=False, model=MODEL_NAME):
    """Eine normale GeoJSON-FeatureCollection. Gültigkeit steht einmal im Kopf, nie in den Polygonen.
    Standard (compact=True): alles in einer Zeile. Sonst: Kopf je Zeile, ein Feature pro Zeile."""
    head = {"name": title, "run": run_str}
    if model:
        head["model"] = model
    head.update({"unit": "%", **window})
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


def write_days(outdir, windows, run_str, compact=False, filename="latest.geojson", model=MODEL_NAME):
    """Tag n -> <outdir>/tag<n>/latest.geojson; alte, nicht mehr belegte tagN-Ordner werden geleert."""
    paths = []
    for n, (w, feats) in enumerate(windows, start=1):
        d = os.path.join(outdir, f"tag{n}")
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, filename)
        write_geojson(path, w, feats, run_str, compact=compact, model=model)
        paths.append(path)
    n = len(windows) + 1
    while os.path.exists(os.path.join(outdir, f"tag{n}", filename)):   # Reste älterer Läufe entfernen
        os.remove(os.path.join(outdir, f"tag{n}", filename))
        n += 1
    return paths


# -------------------------------------------------------
# 24-h-Aggregation
# -------------------------------------------------------
def combine(probs, method, block=BLOCK_HOURS):
    """probs: Liste zeitlich sortierter 1-h-Felder in % -> Wahrscheinlichkeit für das Tagesfenster."""
    stack = np.stack(probs, axis=0) / 100.0
    if method == "max":
        out = stack.max(axis=0)
    else:
        if method == "block":   # Maximum je Block, dann Union der Blöcke
            stack = np.stack([stack[i:i + block].max(axis=0)
                              for i in range(0, len(stack), block)])
        # union: mindestens ein Gewitter in einem der Fenster (Unabhängigkeit angenommen)
        out = 1.0 - np.prod(1.0 - stack, axis=0)
    return np.clip(out * 100.0, 0.0, 100.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="data/output")
    ap.add_argument("--out", default="gewitter", help="Ausgabeordner (-> <out>/tag1/latest.geojson, tag2, ...)")
    ap.add_argument("--models-dir", default=MODELS_PATH, help="Ordner mit xgb.pkl")
    ap.add_argument("--radius-km", type=float, default=40.0,
                    help="Umkreis [km]: Wahrscheinlichkeit für ≥1 Gewitter im Radius (0 = aus)")
    ap.add_argument("--mode", choices=["24h", "1h", "both"], default="24h")
    ap.add_argument("--combine", choices=["block", "union", "max"], default="block",
                    help="block: Maximum je 3 h, dann Union (Standard); union: 1-Π(1-p) über alle Stunden; "
                         "max: Maximum der Stunden")
    ap.add_argument("--partial", action="store_true", help="auch unvollständige Tagesfenster ausgeben (sonst Abbruch)")
    ap.add_argument("--min-level", type=float, default=5.0,
                    help="Klassen unterhalb dieser Untergrenze [%%] werden weggelassen (Standard 5 -> 0–5 %% entfällt)")
    ap.add_argument("--decimals", type=int, default=3, help="Nachkommastellen der Koordinaten (3 ≈ 100 m)")
    ap.add_argument("--clip", default="json/deutschland.json", help="GeoJSON, auf das geschnitten wird")
    ap.add_argument("--no-clip", action="store_true", help="nicht auf --clip zuschneiden")
    ap.add_argument("--pretty", action="store_true", help="lesbar: Kopf und Features zeilenweise (Standard: alles in einer Zeile)")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)

    predict = make_predictor(a.models_dir)
    print(f"Modell: {MODEL_NAME}")
    files = sorted(glob.glob(os.path.join(a.pred, "predictors_*.nc")))
    if not files:
        raise SystemExit(f"Keine predictors_*.nc in {a.pred}")

    clip = None if a.no_clip else load_clip(a.clip)

    items, lat, lon, run_str, run_dt = [], None, None, "?", None
    for f in files:
        ds = xr.open_dataset(f)
        interval = int(ds.attrs.get("interval_hours", 1))
        run_str = f"{ds.attrs.get('date', '?')} {ds.attrs.get('run', '??Z')}"
        run_dt = pd.Timestamp(f"{ds.attrs['date']} {str(ds.attrs['run'])[:2]}:00")
        lat, lon = ds["latitude"].values, ds["longitude"].values
        t = pd.to_datetime(ds["time"].values)
        t0, t1 = t[0], t[-1]
        prob = compute_probability(ds.isel(time=0, drop=True), predict, interval_hours=interval)
        print(f"{os.path.basename(f)}: {t0} → {t1}  max={prob.max():.1f}%")
        items.append((t0, t1, interval, prob))
        ds.close()
    items.sort(key=lambda x: x[0])

    inside = None
    if clip is not None:
        inside = contains_xy(clip, *np.meshgrid(lon, lat))   # Gitterpunkte innerhalb des Umrisses

    windows = []

    def add_window(p, t_start, t_end, hours):
        f = prob_to_features(p, lat, lon, a.min_level, a.decimals)
        p_win = p
        if clip is not None:
            f = clip_features(f, clip, a.decimals)
            if inside.any():
                p_win = np.where(inside, p, np.nan)          # max_prob nur innerhalb des Clips
        w = make_window(t_start, t_end, hours, p_win)
        windows.append((w, f))
        print(f"  + {w['valid_from']} – {w['valid_to']}  ({hours} h, max {w['max_prob']} %, {len(f)} Klassen)")

    # --- 1-h-Fenster ---
    if a.mode in ("1h", "both"):
        for t0, t1, interval, prob in items:
            add_window(radius_prob(prob, lat, lon, a.radius_km), t0, t1, interval)

    # --- Tagesfenster (Plan je Lauf, siehe tools/windows.py) ---
    if a.mode in ("24h", "both"):
        for n, (ws, we) in enumerate(run_windows(run_dt), start=1):
            g = [x for x in items if x[0] >= ws and x[1] <= we]
            need = int((we - ws).total_seconds() // 3600)
            hours = sum(x[2] for x in g)
            if not g:
                print(f"  tag{n} ({ws:%d.%m. %H}Z–{we:%d.%m. %H}Z): keine Daten, übersprungen")
                continue
            if hours < need and not a.partial:
                raise SystemExit(f"tag{n} ({ws:%d.%m. %H}Z–{we:%d.%m. %H}Z): nur {hours} von {need} h vorhanden "
                                 f"(--partial zum Erzwingen)")
            p = radius_prob(combine([x[3] for x in g], a.combine), lat, lon, a.radius_km)
            add_window(p, g[0][0], g[-1][1], hours)

    if not windows:
        raise SystemExit("Kein Fenster erzeugt (evtl. --partial verwenden)")
    for pth in write_days(a.out, windows, run_str, compact=not a.pretty):
        print(f"  → {pth}")

    print("✅ Fertig!")


if __name__ == "__main__":
    main()