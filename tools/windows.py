#!/usr/bin/env python3
"""
windows.py  –  Tagesfenster je Modelllauf (einzige Stelle, an der der Plan definiert ist).

Konvektiver Tag = 06 UTC bis 06 UTC. Jeder Lauf berechnet ALLE drei Tage neu
(gilt für Gewitter, Gefrierenden Regen und Schnee gleichermaßen):

  Lauf   tag1 (mit START_OFFSET_H = 4)         tag2            tag3            hmin hmax
  00Z    04 UTC -> 06 UTC (Folgetag, 26 h)     06 -> 06 (24 h) 06 -> 06 (24 h) 4    78 h
  06Z    10 UTC -> 06 UTC (Folgetag, 20 h)     06 -> 06 (24 h) 06 -> 06 (24 h) 4    72 h
  12Z    16 UTC -> 06 UTC (Folgetag, 14 h)     06 -> 06 (24 h) 06 -> 06 (24 h) 4    66 h
  18Z    22 UTC -> 06 UTC (Folgetag, 8 h)      06 -> 06 (24 h) 06 -> 06 (24 h) 4    60 h

Alle Läufe enden bei 06 UTC des dritten Tages, daher ist kein Merge mit dem alten Stand mehr nötig.

START_OFFSET_H: Ein Lauf ist erst ca. 4:45 h nach seinem Termin bei DWD verfügbar. tag1 beginnt deshalb
nicht zur Laufzeit, sondern erst bei Lauf + START_OFFSET_H (Stunden, die bei Veröffentlichung schon
vergangen sind, fließen nicht mehr ein). Beispiel 00Z: tag1 = 04 -> 06 UTC (26 h), 18Z: 22 -> 06 UTC (8 h).
Es werden dann auch nur die Modellschritte ab hmin (= START_OFFSET_H) geladen und verarbeitet.

Aufruf (Debug):  python tools/windows.py 2026120412
"""
import sys
from datetime import datetime, timedelta

DAY_START_UTC = 6                       # Tagesgrenze
FIRST_END_OFFSET_H = 24 + DAY_START_UTC  # 06 UTC des Folgetags, gemessen ab 00 UTC des Laufdatums
START_OFFSET_H = 4                       # Verfügbarkeitsverzögerung: tag1 beginnt bei Lauf + 4 h

# Anzahl der Tage (tag1, tag2, ...), die der jeweilige Lauf neu berechnet
DAYS_PER_RUN = {0: 3, 6: 3, 12: 3, 18: 3}


def run_windows(run):
    """Liste von (start, ende) für tag1, tag2, ... des Laufs `run` (datetime/Timestamp, UTC, volle Stunde)."""
    if run.hour not in DAYS_PER_RUN:
        raise ValueError(f"Kein Fensterplan für Lauf {run.hour:02d}Z (erlaubt: "
                         + ", ".join(f"{h:02d}Z" for h in DAYS_PER_RUN) + ")")
    base = run - timedelta(hours=run.hour)            # 00 UTC des Laufdatums
    end = base + timedelta(hours=FIRST_END_OFFSET_H)  # 06 UTC Folgetag
    out, start = [], run + timedelta(hours=START_OFFSET_H)
    for _ in range(DAYS_PER_RUN[run.hour]):
        out.append((start, end))
        start, end = end, end + timedelta(hours=24)
    return out


def hmin_for(run):
    """Erster benötigter Vorhersageschritt (h) des Laufs (Start von tag1 relativ zum Lauf)."""
    return int((run_windows(run)[0][0] - run).total_seconds() // 3600)


def hmax_for(run):
    """Letzter benötigter Vorhersageschritt (h) des Laufs."""
    return int((run_windows(run)[-1][1] - run).total_seconds() // 3600)


if __name__ == "__main__":
    r = datetime.strptime(sys.argv[1], "%Y%m%d%H")
    for n, (s, e) in enumerate(run_windows(r), start=1):
        print(f"tag{n}: {s:%Y-%m-%d %H}Z -> {e:%Y-%m-%d %H}Z  ({int((e - s).total_seconds() // 3600)} h)")
    print("hmin:", hmin_for(r))
    print("hmax:", hmax_for(r))