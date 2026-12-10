"""
Baut metadata.json aus den erzeugten GeoJSON-Dateien (gewitter/tagN/latest.geojson).

Aus dem Kopf jeder Datei werden valid_from, valid_to, window_hours und
max_prob (Gewitter) bzw. has_risk (Gefrierender Regen) gelesen. Die Polygone selbst kommen nicht in die metadata.json.

Aufruf: python meta.py <ordner> <run> [<datum>]
Beispiel: python meta.py gewitter 12 20261202   (oder gefrregen)
Nur Standardbibliothek.
"""
import json
import os
import re
import sys
from datetime import datetime, timezone

TAG_RE = re.compile(r"^tag(\d+)$")
FILENAME = "latest.geojson"

# Anzeigenamen für Ordner, bei denen capitalize() nicht passt
DISPLAY_NAMES = {"gefrregen": "Gefrierender Regen", "schnee": "Schneefall", "windboen": "Windböen"}
# Je nach Typ steht im Kopf max_prob (Gewitter, Prozentstufen) oder has_risk (Gefr. Regen, eine Fläche)
OPTIONAL_KEYS = ("max_prob", "has_risk", "max_cm", "max_kmh")


def display_name(folder):
    """Anzeigename zum Ordner; windboen<km/h> (z. B. windboen65) -> 'Windböen ≥ 65 km/h'."""
    f = folder.lower()
    m = re.fullmatch(r"windboen(\d+)", f)
    if m:
        return f"Windböen ≥ {m.group(1)} km/h"
    return DISPLAY_NAMES.get(f, folder.capitalize())


def read_head(path):
    """Liest die GeoJSON-Datei und gibt nur den Kopf (ohne Features) zurück."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        sys.exit(f"{path}: nicht lesbar ({e})")
    if data.get("type") != "FeatureCollection":
        sys.exit(f"{path}: keine FeatureCollection")
    for key in ("valid_from", "valid_to", "window_hours"):
        if key not in data:
            sys.exit(f"{path}: Kopf enthält kein '{key}'")
    if not any(k in data for k in OPTIONAL_KEYS):
        sys.exit(f"{path}: Kopf enthält weder 'max_prob' noch 'has_risk'")
    return data


def build_meta(out_dir, run, date):
    days = []
    for name in os.listdir(out_dir):
        m = TAG_RE.match(name)
        path = os.path.join(out_dir, name, FILENAME)
        if not m or not os.path.isfile(path):
            continue
        head = read_head(path)
        entry = {
            "day": int(m.group(1)),
            "path": f"{name}/{FILENAME}",
            "valid_from": head["valid_from"],
            "valid_to": head["valid_to"],
            "window_hours": head["window_hours"],
            "run": head.get("run"),          # Lauf, aus dem dieser Tag stammt (z. B. "20261204 06Z")
        }
        for key in OPTIONAL_KEYS:
            if key in head:
                entry[key] = head[key]
        days.append(entry)
    if not days:
        sys.exit(f"Keine tagN/{FILENAME} in {out_dir} gefunden.")
    days.sort(key=lambda d: d["day"])

    # type/name kommen vom Ordnernamen (z. B. "gewitter" -> type "gewitter", name "Gewitter")
    folder = os.path.basename(os.path.normpath(out_dir))
    return {
        "name": display_name(folder),
        "type": folder.lower(),
        "run": run,
        "date": date,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
        "num_days": len(days),
        "days": days,
    }


def main():
    out_dir = sys.argv[1]
    run = sys.argv[2]
    date = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] else datetime.now(timezone.utc).strftime("%Y%m%d")

    meta = build_meta(out_dir, run, date)

    meta_path = os.path.join(out_dir, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, separators=(",", ":"))
    print(f"metadata.json geschrieben: {meta_path} ({meta['num_days']} Tage)")


if __name__ == "__main__":
    main()