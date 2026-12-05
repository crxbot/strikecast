#!/usr/bin/env python3
"""
gefrregen_geojson.py  –  Gefrierender Regen als GeoJSON (eine einzige Risikofläche)
  Gefrierender Regen = Regen bei T2m < -0.1 °C ODER T_Erdoberfläche < -0.1 °C

Eigenständig (kein Import aus gewitter_geojson.py).

Es gibt keine Prozent-Stufen mehr: Eingezeichnet wird nur die Fläche, in der gefrierender
Regen auftreten könnte, also überall dort, wo im Umkreis (--radius-km) mindestens ein
Gitterpunkt des Modells gefrierenden Regen zeigt.

Die Fläche wird über den Abstand zum nächsten Ereignispunkt (km) bestimmt. Dieses glatte
Abstandsfeld wird fein hochinterpoliert (--upsample) und bei Abstand = radius konturiert.
Ergebnis: runde Kreisbögen statt Treppen, ohne dass Fläche verloren geht.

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
  python gefrregen_geojson.py --radius-km 15 --temp -0.1 --rain-min 0.1 --upsample 5 --pretty

Die Tagesfenster ergeben sich aus dem Lauf (jeder Lauf: 3 Tage; siehe tools/windows.py).
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))   # windows.py
from windows import run_windows  # noqa: E402

import numpy as np
import pandas as pd
import xarray as xr
from contourpy import FillType, contour_generator
from scipy.ndimage import distance_transform_edt, zoom
from shapely import contains_xy, make_valid
from shapely.errors import GEOSException
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

TITLE = "Gefrierender Regen"

# Eine einzige Fläche: überall, wo im Umkreis mind. ein Gitterpunkt das Ereignis zeigt
LEVELS = np.array([5.0, 100.0])      # Kontur bei 5 (entspricht Abstand = radius)
CLASS_NAMES = ["Gefrierender Regen möglich"]
COLORS = ["#1e88e5"]


# -------------------------------------------------------
# Risikofeld (Abstand -> runde Konturen)
# -------------------------------------------------------
def risk_field(event, lat, lon, radius_km, upsample=4):
    """Abstand zum nächsten Ereignispunkt (km) -> Feld mit Werten 0..100, dessen
    LEVELS[0]-Kontur exakt bei Abstand = radius liegt.
    Gibt (Feld grob, Feld fein, lat_fein, lon_fein) zurück."""
    dlat_km = abs(float(lat[1] - lat[0])) * 111.0
    dlon_km = abs(float(lon[1] - lon[0])) * 111.0 * np.cos(np.radians(float(np.mean(lat))))

    if event.any():
        d = distance_transform_edt(~event, sampling=(dlat_km, dlon_km))
    else:
        d = np.full(event.shape, 1e6)

    k = (100.0 - LEVELS[0]) / radius_km            # d=0 -> 100, d=radius -> LEVELS[0]

    def to_val(dist):
        return np.clip(LEVELS[0] + (radius_km - dist) * k, 0.0, 100.0)

    coarse = to_val(d)
    if upsample <= 1:
        return coarse, coarse, lat, lon

    d_fine = np.clip(zoom(d, upsample, order=3, mode="nearest"), 0.0, None)
    lat_f = np.linspace(lat[0], lat[-1], d_fine.shape[0])
    lon_f = np.linspace(lon[0], lon[-1], d_fine.shape[1])
    return coarse, to_val(d_fine), lat_f, lon_f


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
        hi_eff = hi + 1e-6 if i == len(LEVELS) - 2 else hi   # 100 mit einschließen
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
    ap.add_argument("--radius-km", type=float, default=50.0,
                    help="Umkreis: Fläche reicht so weit über jeden Ereignispunkt hinaus")
    ap.add_argument("--upsample", type=int, default=4,
                    help="Verfeinerung des Gitters für runde Konturen (1 = aus, 4-6 empfohlen)")
    ap.add_argument("--temp", type=float, default=-0.1, help="Schwelle T2m / Oberfläche (°C), Kriterium: < Wert")
    ap.add_argument("--rain-min", type=float, default=0.1, help="Regen im 1-h-Fenster >= Wert (mm)")
    ap.add_argument("--clip", default="json/deutschland.json", help="GeoJSON, auf das geschnitten wird")
    ap.add_argument("--no-clip", action="store_true", help="nicht auf --clip zuschneiden")
    ap.add_argument("--partial", action="store_true", help="auch unvollständige Tagesfenster ausgeben (sonst Abbruch)")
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

    windows = []
    for n, (ws, we) in enumerate(run_windows(run_dt), start=1):      # Plan je Lauf, siehe tools/windows.py
        g = [x for x in items if x[0] >= ws and x[1] <= we]
        need = int((we - ws).total_seconds() // 3600)
        hours = sum(x[2] for x in g)
        if not g or (hours < need and not a.partial):
            raise SystemExit(f"tag{n} ({ws:%d.%m. %H}Z–{we:%d.%m. %H}Z): nur {hours} von {need} h vorhanden "
                             f"(--partial zum Erzwingen)")
        t_start, t_end = g[0][0], g[-1][1]

        # Gefrierender Regen: Regen bei T2m oder Oberfläche < Schwelle
        ice = np.zeros_like(g[0][3], dtype=bool)
        for x in g:
            rain, t2m_c, tg_c = x[3:]
            cold = t2m_c < a.temp
            if tg_c is not None:
                cold |= tg_c < a.temp
            ice |= (rain >= a.rain_min) & cold

        # Abstandsfeld: grob für has_risk, fein für runde Konturen
        p, p_fine, lat_f, lon_f = risk_field(ice, lat, lon, a.radius_km, a.upsample)
        feats = prob_to_features(p_fine, lat_f, lon_f, decimals=a.decimals)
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