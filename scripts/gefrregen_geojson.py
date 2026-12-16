#!/usr/bin/env python3
"""
gefrregen_geojson.py  –  Gefrierender Regen als GeoJSON
  Gefrierender Regen = Regen bei T2m < Schwelle ODER T_Erdoberfläche < Schwelle

Eigenständig (kein Import aus gewitter_geojson.py). Zwei Modi (--mode):

  prob (Standard)  Nachbarschaftswahrscheinlichkeit aus EINEM deterministischen Lauf (kein echtes Ensemble)
  area             eine einzige Risikofläche: überall, wo im Umkreis (--radius-km) mind. ein Gitterpunkt
                   gefrierenden Regen zeigt (harte Schwellen, Abstandsfeld)

Modus prob:
  1. Weiche Schwellen (statt hartem Ja/Nein), je Gitterpunkt und Stunde:
       p_cold = max( expit((temp - T2m)/w), expit((temp - TG)/w) )     w = --soft-width (°C)
       p_rain = clip(Regen / --rain-min, 0, 1)
       p_ev   = p_rain * p_cold
  2. Zeitliche Unschärfe: p_ev einer Stunde = Maximum über alle Stunden im Abstand <= --time-tol h.
  3. Fenster (Tag): Maximum über alle Stunden des Fensters ("irgendwann im Fenster").
  4. Nachbarschaft: Mittelwert von p_ev über einen Kreis mit --radius-km (am Rand normiert); ein Treffer
     irgendwo im Kreis zählt mindestens mit --peak (Maximum im Umkreis); danach leichte Gauß-Glättung (--sigma-km) und feine Hochinterpolation (--upsample).
  5. Konturen bei PROB_LEVELS (Prozent) -> gefüllte Flächen (Polygon/MultiPolygon, Löcher korrekt).
  Das Ergebnis ist ein "Modell-Signal" in Prozent, keine kalibrierte Wahrscheinlichkeit.

Modus area:
  Harte Schwellen (T < --temp, Regen >= --rain-min) -> Abstand zum nächsten Ereignispunkt (km),
  fein hochinterpoliert (--upsample) und bei Abstand = --radius-km konturiert. Keine Prozent-Stufen.
  (--time-tol, --soft-width und --sigma-km wirken in diesem Modus nicht.)

Regen = RAIN_GSP + RAIN_CON (ohne Schnee/Graupel), im Prädiktor als RAIN_MM (mm pro 1-h-Fenster).
Benötigt in predictors_*.nc die Variablen RAIN_MM und T2M. Optional: TG (sonst nur T2m-Kriterium).

Properties je Feature:
  prob:  label, color, fill, prob_min, prob_max
  area:  label, color, fill
Ausgabe: <out>/tag1/latest.geojson, <out>/tag2/latest.geojson, ...
Gültigkeit (valid_from/valid_to, UTC), run, window_hours, has_risk, method (und im Modus prob max_prob)
stehen einmal im Kopf.

Die Polygone werden auf den Umriss aus --clip (Standard json/deutschland.json) geschnitten;
has_risk/max_prob im Kopf beziehen sich nur auf Gitterpunkte innerhalb des Umrisses. --no-clip schaltet das ab.

Mit --partial werden unvollständige Tagesfenster ausgegeben und Tagesfenster ganz ohne Daten
übersprungen (die Tagesnummer bleibt dabei stabil: tag3 bleibt tag3).

Aufruf:
  python gefrregen_geojson.py
  python gefrregen_geojson.py --radius-km 25 --time-tol 1 --soft-width 0.7 --upsample 5 --pretty
  python gefrregen_geojson.py --mode area --radius-km 15 --upsample 5 --pretty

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
from scipy.ndimage import convolve, distance_transform_edt, gaussian_filter, maximum_filter, zoom
from scipy.special import expit
from shapely import contains_xy, make_valid
from shapely.errors import GEOSException
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

TITLE = "Gefrierender Regen"

# --- Modus prob: Wahrscheinlichkeitsklassen (Prozent)
PROB_LEVELS = np.array([5.0, 10.0, 20.0, 40.0, 60.0, 80.0, 100.0])
PROB_COLORS = ["#bbdefb", "#64b5f6", "#1e88e5", "#1565c0", "#7b1fa2", "#4a148c"]
PROB_METHOD = "Nachbarschaftswahrscheinlichkeit eines Modelllaufs (kein Ensemble)"


def prob_names():
    names = []
    for i in range(len(PROB_LEVELS) - 1):
        lo, hi = int(PROB_LEVELS[i]), int(PROB_LEVELS[i + 1])
        names.append(f"≥ {lo} %" if i == len(PROB_LEVELS) - 2 else f"{lo}–{hi} %")
    return names


# --- Modus area: eine einzige Fläche (Kontur bei 5 entspricht Abstand = radius)
AREA_LEVELS = np.array([5.0, 100.0])
AREA_NAMES = ["Gefrierender Regen möglich"]
AREA_COLORS = ["#1e88e5"]
AREA_METHOD = "Umkreis um Gitterpunkte mit gefrierendem Regen (harte Schwellen)"


# -------------------------------------------------------
# Modus prob: Ereigniswahrscheinlichkeit (weiche Schwellen)
# -------------------------------------------------------
def event_prob(rain, t2m_c, tg_c, temp, rain_min, soft_width, t850_c=None, fzra_p=None, snow=None):
    """Weiche Variante von 'Regen >= rain_min UND Boden kalt (UND Warmluft in 850 hPa)' -> 0..1."""
    w = max(float(soft_width), 1e-6)
    p_cold = expit((temp - t2m_c) / w)
    if tg_c is not None:
        p_cold = np.maximum(p_cold, expit((temp - tg_c) / w))
    p_rain = np.clip(rain / max(float(rain_min), 1e-9), 0.0, 1.0)
    p_ev = p_rain * p_cold

    # Warm-Nose-Check: Schließt Schneefall aus, wenn die ganze Luftsäule in 850 hPa (< -1.5 °C) eiskalt ist
    if t850_c is not None:
        p_ev = p_ev * expit((t850_c - (-1.5)) / 1.0)


    # Birk (2021): Niederschlag (Regen + Schnee-Wasser) x P(gefrierender Regen | Niederschlag).
    # NaN (keine Niederschlagsschicht erkannt, z. B. dünne Nieselwolke) -> Heuristik oben.
    if fzra_p is not None:
        total = rain if snow is None else rain + snow
        p_birk = np.clip(total / max(float(rain_min), 1e-9), 0.0, 1.0) * fzra_p
        p_ev = np.where(np.isnan(fzra_p), p_ev, p_birk)

    return p_ev.astype(np.float32)


def time_max(items, tol_h):
    """Je Zeitschritt das Maximum über alle Zeitschritte mit |Δt| <= tol_h Stunden -> Liste von Feldern.
    items: Tupel (t_start, t_end, interval, feld)."""
    if tol_h <= 0:
        return [x[3] for x in items]
    tol = pd.Timedelta(hours=float(tol_h))
    out = []
    for x in items:
        nb = [y[3] for y in items if abs(y[0] - x[0]) <= tol]
        out.append(np.maximum.reduce(nb))
    return out


def circular_kernel(radius_km, dlat_km, dlon_km):
    """Kreisförmiger Kernel (Summe = 1) auf dem Gitter."""
    ry = max(int(np.ceil(radius_km / dlat_km)), 0)
    rx = max(int(np.ceil(radius_km / dlon_km)), 0)
    y, x = np.mgrid[-ry:ry + 1, -rx:rx + 1]
    k = (((y * dlat_km) ** 2 + (x * dlon_km) ** 2) <= radius_km ** 2).astype(float)
    if k.sum() == 0:
        k[ry, rx] = 1.0
    return k / k.sum()


def prob_field(p_event, lat, lon, radius_km, sigma_km=10.0, upsample=4, peak=0.0, order=3):
    """p_event (0..1) -> Nachbarschaftswahrscheinlichkeit in Prozent.
    peak (0..1): Ein Treffer irgendwo im Kreis zählt mindestens mit diesem Wert (Maximum im Umkreis,
                 skaliert mit peak). 0 = reiner Kreis-Mittelwert (Flächenanteil, bisheriges Verhalten).
    order: Spline-Ordnung beim Hochskalieren (3 = kubisch, 1 = linear ohne Überschwinger).
    Gibt (Feld grob, Feld fein, lat_fein, lon_fein) zurück."""
    dlat_km = abs(float(lat[1] - lat[0])) * 111.0
    dlon_km = abs(float(lon[1] - lon[0])) * 111.0 * np.cos(np.radians(float(np.mean(lat))))

    kern = circular_kernel(radius_km, dlat_km, dlon_km)
    pe = p_event.astype(np.float64)
    num = convolve(pe, kern, mode="constant", cval=0.0)
    den = convolve(np.ones_like(pe), kern, mode="constant", cval=0.0)
    nep = num / np.maximum(den, 1e-12)                       # am Gitterrand normiert

    if peak and peak > 0:                                    # einzelne Spitzen bleiben sichtbar
        pm = maximum_filter(pe, footprint=kern > 0, mode="constant", cval=0.0)
        nep = np.maximum(nep, float(peak) * pm)

    if sigma_km and sigma_km > 0:
        nep = gaussian_filter(nep, sigma=(sigma_km / dlat_km, sigma_km / dlon_km), mode="nearest")

    coarse = np.clip(nep * 100.0, 0.0, 100.0)
    if upsample <= 1:
        return coarse, coarse, lat, lon

    fine = np.clip(zoom(coarse, upsample, order=order, mode="nearest"), 0.0, 100.0)
    lat_f = np.linspace(lat[0], lat[-1], fine.shape[0])
    lon_f = np.linspace(lon[0], lon[-1], fine.shape[1])
    return coarse, fine, lat_f, lon_f


# -------------------------------------------------------
# Modus area: Abstand -> runde Konturen
# -------------------------------------------------------
def risk_field(event, lat, lon, radius_km, upsample=4):
    """Abstand zum nächsten Ereignispunkt (km) -> Feld mit Werten 0..100, dessen
    AREA_LEVELS[0]-Kontur exakt bei Abstand = radius liegt.
    Gibt (Feld grob, Feld fein, lat_fein, lon_fein) zurück."""
    dlat_km = abs(float(lat[1] - lat[0])) * 111.0
    dlon_km = abs(float(lon[1] - lon[0])) * 111.0 * np.cos(np.radians(float(np.mean(lat))))

    if event.any():
        d = distance_transform_edt(~event, sampling=(dlat_km, dlon_km))
    else:
        d = np.full(event.shape, 1e6)

    k = (100.0 - AREA_LEVELS[0]) / radius_km            # d=0 -> 100, d=radius -> AREA_LEVELS[0]

    def to_val(dist):
        return np.clip(AREA_LEVELS[0] + (radius_km - dist) * k, 0.0, 100.0)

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


def field_to_features(field, lat, lon, levels, names, colors, with_prob, min_level=0, decimals=3):
    """Füllkonturen eines 0..100-Feldes -> Liste von GeoJSON-Features (ohne Zeitinfo).
    with_prob=True: zusätzlich prob_min/prob_max in den Properties."""
    gen = contour_generator(np.asarray(lon, float), np.asarray(lat, float),
                            np.asarray(field, float), name="serial",
                            fill_type=FillType.OuterOffset)
    features = []
    for i in range(len(levels) - 1):
        lo, hi = float(levels[i]), float(levels[i + 1])
        if lo < min_level:
            continue
        hi_eff = hi + 1e-6 if i == len(levels) - 2 else hi   # 100 mit einschließen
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
        props = {"label": names[i], "color": colors[i], "fill": colors[i]}
        if with_prob:
            props.update({"prob_min": int(lo), "prob_max": int(hi)})
        features.append({"type": "Feature", "properties": props, "geometry": geom})
    return features


def make_window(t0_utc, t1_utc, hours, field, levels, method, with_prob):
    pmax = float(np.nanmax(field))
    w = {
        "valid_from": f"{t0_utc:%Y-%m-%dT%H:%M:%S}Z",
        "valid_to": f"{t1_utc:%Y-%m-%dT%H:%M:%S}Z",
        "window_hours": int(hours),
        "has_risk": bool(pmax >= levels[0]),
    }
    if with_prob:
        w["max_prob"] = int(round(pmax))
    w["method"] = method
    return w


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
    """windows: Liste von (n, window, features). Tag n -> <outdir>/tag<n>/latest.geojson.
    Die Tagesnummer n bleibt stabil, auch wenn ein Tag übersprungen wurde.
    Alte tagN-Dateien, die in diesem Lauf nicht belegt wurden, werden entfernt."""
    paths, keep = [], set()
    for n, w, feats in windows:
        d = os.path.join(outdir, f"tag{n}")
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, filename)
        write_geojson(path, w, feats, run_str, compact=compact)
        paths.append(path)
        keep.add(n)
    for p in glob.glob(os.path.join(outdir, "tag*", filename)):   # Reste älterer Läufe entfernen
        num = os.path.basename(os.path.dirname(p))[3:]
        if num.isdigit() and int(num) not in keep:
            os.remove(p)
    return paths


# -------------------------------------------------------
# main
# -------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["prob", "area"], default="prob",
                    help="prob = Nachbarschaftswahrscheinlichkeit (Prozentklassen), "
                         "area = eine einzige Risikofläche (harte Schwellen)")
    ap.add_argument("--pred", default="data/output")
    ap.add_argument("--out", default="gefrregen", help="Ausgabeordner (-> <out>/tag1/latest.geojson, tag2, ...)")
    ap.add_argument("--radius-km", type=float, default=None,
                    help="prob: Nachbarschaftsradius (Standard 25); "
                         "area: Fläche reicht so weit über jeden Ereignispunkt hinaus (Standard 50)")
    ap.add_argument("--time-tol", type=float, default=1.0,
                    help="[prob] zeitliche Unschärfe in Stunden (Ereignis zählt auch ±Wert h früher/später; 0 = aus)")
    ap.add_argument("--soft-width", type=float, default=0.7,
                    help="[prob] Breite der weichen Temperaturschwelle in °C (kleiner = härter)")
    ap.add_argument("--sigma-km", type=float, default=5.0,
                    help="[prob] Gauß-Glättung des Wahrscheinlichkeitsfeldes in km (0 = aus)")
    ap.add_argument("--peak", type=float, default=0.3,
                    help="[prob] Mindestwert (0..1) für einen Treffer irgendwo im Radius, damit einzelne "
                         "Ereignisse nicht im Mittelwert untergehen (0 = reiner Mittelwert, bisheriges Verhalten)")
    ap.add_argument("--upsample", type=int, default=4,
                    help="Verfeinerung des Gitters für runde Konturen (1 = aus, 4-6 empfohlen)")
    ap.add_argument("--temp", type=float, default=-0.1,
                    help="Schwelle T2m / Oberfläche (°C). prob: Mitte der weichen Schwelle (p_cold = 50 %%); "
                         "area: Kriterium < Wert")
    ap.add_argument("--rain-min", type=float, default=0.1,
                    help="Regen im 1-h-Fenster (mm). prob: ab hier p_rain = 100 %% (darunter linear); "
                         "area: Kriterium >= Wert")
    ap.add_argument("--clip", default="json/deutschland.json", help="GeoJSON, auf das geschnitten wird")
    ap.add_argument("--no-clip", action="store_true", help="nicht auf --clip zuschneiden")
    ap.add_argument("--partial", action="store_true",
                    help="auch unvollständige Tagesfenster ausgeben und Fenster ohne Daten überspringen (sonst Abbruch)")
    ap.add_argument("--decimals", type=int, default=3, help="Nachkommastellen der Koordinaten (3 ≈ 100 m)")
    ap.add_argument("--pretty", action="store_true", help="lesbar: Kopf und Features zeilenweise")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    is_prob = a.mode == "prob"
    radius = a.radius_km if a.radius_km is not None else (25.0 if is_prob else 50.0)
    levels = PROB_LEVELS if is_prob else AREA_LEVELS
    names = prob_names() if is_prob else AREA_NAMES
    colors = PROB_COLORS if is_prob else AREA_COLORS
    method = PROB_METHOD if is_prob else AREA_METHOD

    files = sorted(glob.glob(os.path.join(a.pred, "predictors_*.nc")))
    if not files:
        raise SystemExit(f"Keine predictors_*.nc in {a.pred}")

    clip = None if a.no_clip else load_clip(a.clip)

    # (t_start, t_end, interval_h, rain, t2m_c, tg_c)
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
        t850_c = (ds["T850"].isel(time=0).values.astype(np.float64) - 273.15) if "T850" in ds else None
        fzra_p = ds["FZRA_P"].isel(time=0).values if "FZRA_P" in ds else None
        snow = ds["SNOW_CM"].isel(time=0).values if "SNOW_CM" in ds else None      # 1 cm = 1 mm Wasser
        items.append((t[0], t[-1], interval, rain, t2m_c, tg_c, t850_c, fzra_p, snow))
        ds.close()
    items.sort(key=lambda x: x[0])

    # Modus prob: weiche Ereigniswahrscheinlichkeit je Zeitschritt + zeitliche Unschärfe
    # (auch über Fenstergrenzen hinweg)
    p_smooth = None
    if is_prob:
        p_items = [(x[0], x[1], x[2], event_prob(x[3], x[4], x[5], a.temp, a.rain_min, a.soft_width, *x[6:]))
                   for x in items]
        p_smooth = time_max(p_items, a.time_tol)

    inside = None
    if clip is not None:
        inside = contains_xy(clip, *np.meshgrid(lon, lat))   # Gitterpunkte innerhalb des Umrisses

    windows = []
    for n, (ws, we) in enumerate(run_windows(run_dt), start=1):      # Plan je Lauf, siehe tools/windows.py
        idx = [i for i, x in enumerate(items) if x[0] >= ws and x[1] <= we]
        need = int((we - ws).total_seconds() // 3600)
        hours = sum(items[i][2] for i in idx)

        if not idx:
            if a.partial:
                print(f"  ⚠️  tag{n} ({ws:%d.%m. %H}Z–{we:%d.%m. %H}Z): keine Daten, übersprungen")
                continue
            raise SystemExit(f"tag{n} ({ws:%d.%m. %H}Z–{we:%d.%m. %H}Z): keine Daten vorhanden "
                             f"(--partial zum Überspringen)")
        if hours < need and not a.partial:
            raise SystemExit(f"tag{n} ({ws:%d.%m. %H}Z–{we:%d.%m. %H}Z): nur {hours} von {need} h vorhanden "
                             f"(--partial zum Erzwingen)")
        t_start, t_end = items[idx[0]][0], items[idx[-1]][1]

        if is_prob:
            # Fenster: Maximum über alle Stunden ("irgendwann im Fenster")
            p_event = np.maximum.reduce([p_smooth[i] for i in idx])
            # grob für has_risk/max_prob, fein für runde Konturen
            p, p_fine, lat_f, lon_f = prob_field(p_event, lat, lon, radius, a.sigma_km, a.upsample,
                                                 peak=a.peak, order=1)
        else:
            # Gefrierender Regen (hart): Regen bei T2m oder Oberfläche < Schwelle
            ice = np.zeros_like(items[idx[0]][3], dtype=bool)
            for i in idx:
                rain, t2m_c, tg_c = items[i][3:6]
                cold = t2m_c < a.temp
                if tg_c is not None:
                    cold |= tg_c < a.temp
                ice |= (rain >= a.rain_min) & cold
            p, p_fine, lat_f, lon_f = risk_field(ice, lat, lon, radius, a.upsample)

        feats = field_to_features(p_fine, lat_f, lon_f, levels, names, colors,
                                  with_prob=is_prob, decimals=a.decimals)
        p_win = p
        if clip is not None:
            feats = clip_features(feats, clip, a.decimals)
            if inside.any():
                p_win = np.where(inside, p, np.nan)          # has_risk/max_prob nur innerhalb des Clips
        w = make_window(t_start, t_end, hours, p_win, levels, method, with_prob=is_prob)
        windows.append((n, w, feats))
        extra = f", max {w['max_prob']} %" if is_prob else ""
        print(f"  + tag{n}: {w['valid_from']} – {w['valid_to']}  ({hours} h, "
              f"Risiko: {'ja' if w['has_risk'] else 'nein'}{extra}, {len(feats)} Fläche(n))")

    if not windows:
        raise SystemExit("Kein Fenster erzeugt (Daten liegen außerhalb aller Fenster von run_windows)")
    for pth in write_days(a.out, windows, run_str, compact=not a.pretty):
        print(f"  → {pth}")

    print("✅ Fertig!")


if __name__ == "__main__":
    main()