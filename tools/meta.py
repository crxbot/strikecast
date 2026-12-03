"""
Baut metadata.json aus den erzeugten GeoJSON-Dateien (gewitter/tagN/latest.geojson).

Aus dem Kopf jeder Datei werden run, valid_from, valid_to, window_hours und
max_prob gelesen. Die Polygone selbst kommen nicht in die metadata.json.

Aufruf: python meta_strikecast.py <ordner> <run> [<datum>]
Beispiel: python meta_strikecast.py gewitter 12 20261202
Nur Standardbibliothek.
"""
import json
import os
import re
import sys
from datetime import datetime, timezone

TAG_RE = re.compile(r"^tag(\d+)$")
FILENAME = "latest.geojson"


def read_head(path):
    """Liest die GeoJSON-Datei und gibt nur den Kopf (ohne Features) zurück."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        sys.exit(f"{path}: nicht lesbar ({e})")
    if data.get("type") != "FeatureCollection":
        sys.exit(f"{path}: keine FeatureCollection")
    for key in ("valid_from", "valid_to", "window_hours", "max_prob"):
        if key not in data:
            sys.exit(f"{path}: Kopf enthält kein '{key}'")
    return data


def build_meta(out_dir, run, date):
    days = []
    for name in os.listdir(out_dir):
        m = TAG_RE.match(name)
        path = os.path.join(out_dir, name, FILENAME)
        if not m or not os.path.isfile(path):
            continue
        head = read_head(path)
        days.append({
            "day": int(m.group(1)),
            "path": f"{name}/{FILENAME}",
            "valid_from": head["valid_from"],
            "valid_to": head["valid_to"],
            "window_hours": head["window_hours"],
            "max_prob": head["max_prob"],
        })
    if not days:
        sys.exit(f"Keine tagN/{FILENAME} in {out_dir} gefunden.")
    days.sort(key=lambda d: d["day"])

    # type/name kommen vom Ordnernamen (z. B. "gewitter" -> type "gewitter", name "Gewitter")
    folder = os.path.basename(os.path.normpath(out_dir))
    return {
        "name": folder.capitalize(),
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
