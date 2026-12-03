#!/usr/bin/env python3
"""
merge_days.py  –  übernimmt nicht aktualisierte Tage aus dem bisherigen Stand (R2) in den neuen Ordner.

Teillauf (06Z/12Z/18Z) erzeugt nur tag1 (bzw. tag1+tag2). Die weiteren Tage kommen unverändert aus dem
vorherigen Stand. Ein alter tagN wird übernommen, wenn er nicht älter ist als das Ende des vorherigen
Tags (valid_from >= valid_to des Vortags). Veraltete Tage (z. B. nach einem ausgefallenen 00Z-Lauf)
werden verworfen.

Mit <erwartete_tage> bricht das Skript mit Fehler ab, wenn nach dem Merge weniger Tage vorhanden sind.
Der Workflow lädt dann nichts hoch, der bisherige Stand in R2 bleibt unverändert.

Aufruf: python merge_days.py <alter_ordner> <neuer_ordner> [<erwartete_tage>]
Nur Standardbibliothek.
"""
import json
import os
import re
import shutil
import sys

TAG_RE = re.compile(r"^tag(\d+)$")
FILENAME = "latest.geojson"


def head(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return d["valid_from"], d["valid_to"], d.get("run")


def tags(folder):
    out = {}
    if os.path.isdir(folder):
        for name in os.listdir(folder):
            m = TAG_RE.match(name)
            if m and os.path.isfile(os.path.join(folder, name, FILENAME)):
                out[int(m.group(1))] = os.path.join(folder, name, FILENAME)
    return out


def merge(old_dir, new_dir, expect=None):
    new, old = tags(new_dir), tags(old_dir)
    if not new:
        sys.exit(f"{new_dir}: keine neuen tagN gefunden")
    last = max(new)
    expected = head(new[last])[1]
    n = last + 1
    while n in old:
        vf, vt, run = head(old[n])
        if vf < expected:
            print(f"  tag{n}: verworfen, veraltet (beginnt {vf}, erwartet ab {expected})")
            break
        dest = os.path.join(new_dir, f"tag{n}")
        os.makedirs(dest, exist_ok=True)
        shutil.copyfile(old[n], os.path.join(dest, FILENAME))
        print(f"  tag{n}: übernommen ({vf} – {vt}, Lauf {run})")
        expected = vt
        n += 1
    have = len(tags(new_dir))
    print(f"  -> {have} Tage nach dem Merge")
    if expect and have < expect:
        sys.exit(f"::error::Nur {have} von {expect} Tagen nach dem Merge (R2-Stand unvollständig/veraltet). "
                 f"Abbruch ohne Upload; zuerst einen 00Z-Lauf ausführen.")


if __name__ == "__main__":
    merge(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
