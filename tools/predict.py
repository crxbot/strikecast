#!/usr/bin/env python3
"""
predict_strikecast_icon.py  –  Strikecast-Prädiktoren aus ICON-EU (statt ECMWF)

Erzeugt dieselben predictors_<datum>_<run>Z_stepAAA-BBB.nc wie predict_strikecast.py,
so dass bin_strikecast_gewitter.py unverändert weiterläuft.

Berechnet werden nur die Größen, die die LUT braucht:
  MU_MIXR, lsm, mcpr, RHmean (500-850 hPa), MU_LI   (+ CIN, z_sfc, MU_CAPE für den Debug-Block / Info)

  MU_MIXR / MU_LI: Most-Unstable-Parcel wie im AR-CHaMo-IFS-Skript, d.h. Maximum von theta-e über
                   die Druckflächen 700..1000 hPa (Flächen in den untersten 50 hPa bzw. unter dem Boden
                   werden ausgeschlossen); Fallback auf das 2-m-Parcel, wenn keine Fläche übrig bleibt.
                   MU_LI mit virtueller Temperatur.
  mcpr:            mittlere konvektive Niederschlagsrate in kg m-2 s-1 aus cp = RAIN_CON + SNOW_CON
                   (Differenz zweier Schritte / 3600). Einheit der LUT-Achse ist aus dem IFS-Skript
                   abgeleitet, noch nicht vom Autor bestätigt.
  SNOW_CM:         Neuschnee im 1-h-Fenster in cm = (SNOW_GSP + SNOW_CON) * SNOW_CM_PER_MM (Differenz zweier Schritte);
                   schnee_geojson.py summiert nur noch dieses Feld über das Tagesfenster

Eingabe (von strikecast_download.py):
  data/<PARAM>/<Lauf>_PTxxxH00M.grib2, Druckflächen: data/T, data/RELHUM, Statisches: data/grid/
Gitter: native ICON-Dreiecke werden über CLAT/CLON per inverser Distanzgewichtung auf ein
reguläres 0.0625°-Gitter gebracht; liegen die Daten schon regulär vor, wird bilinear interpoliert.
"""
import argparse
import glob
import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree

import download as sc
from windows import hmax_for

def read_opt(run, key, h):
    try:
        return read_2d(run, key, h)
    except FileNotFoundError:
        return None

LEVELS = (500, 600, 700, 850, 925, 1000)     # alle geladenen Druckflächen (= sc.PL_LEVELS)
T_LEVELS = (500, 700, 850, 925, 1000)       # Temperatur: 500 (LI) + MU-Level; T600 wird nicht gebraucht
RH_LEVELS = (500, 600, 700, 850)             # RHmean inkl. Ränder (das IFS-Skript mittelt strikt dazwischen)
MU_LEVELS = (700, 850, 925, 1000)            # Suchbereich für max. theta-e (MU-Parcel), 700..1000 hPa
RES = 0.0625
LAT_MIN, LAT_MAX = 47.0, 55.5
LON_MIN, LON_MAX = 5.5, 15.5
TARGET_LAT = np.arange(LAT_MIN, LAT_MAX + 1e-6, RES)
TARGET_LON = np.arange(LON_MIN, LON_MAX + 1e-6, RES)

rd, rv = 287.04, 461.50
eps = rd / rv
SNOW_CM_PER_MM = 1.0    # Schneehöhe (cm) pro mm Wasseräquivalent; 1.0 entspricht Verhältnis 10:1
MCPR_MAX = 0.00296      # oberes Ende der LUT-Achse mcpr (kg m-2 s-1)

DATA = Path("data")
_RG = None


# ------------------------------------------------------------------ GRIB / Regridding
def open_grib(path, **filt):
    bk = {"indexpath": ""}
    if filt:
        bk["filter_by_keys"] = filt
    return xr.open_dataset(path, engine="cfgrib", backend_kwargs=bk)


class Regridder:
    def __init__(self, data_dir):
        clat = self._vals(sc.grid_path(data_dir, "CLAT"))
        clon = self._vals(sc.grid_path(data_dir, "CLON"))
        if np.nanmax(np.abs(clat)) < 3.5:                  # Bogenmaß -> Grad
            clat, clon = np.degrees(clat), np.degrees(clon)
        m = ((clat > TARGET_LAT.min() - 1) & (clat < TARGET_LAT.max() + 1)
             & (clon > TARGET_LON.min() - 1.5) & (clon < TARGET_LON.max() + 1.5))
        k = np.cos(np.radians(50.0))
        tree = cKDTree(np.c_[clon[m] * k, clat[m]])
        LON, LAT = np.meshgrid(TARGET_LON, TARGET_LAT)
        d, i = tree.query(np.c_[LON.ravel() * k, LAT.ravel()], k=4)
        w = 1.0 / np.maximum(d, 1e-6) ** 2
        self.w = w / w.sum(axis=1, keepdims=True)
        self.i, self.mask, self.shape, self.n = i, m, LAT.shape, clat.size

    @staticmethod
    def _vals(path):
        ds = open_grib(str(path))
        v = ds[list(ds.data_vars)[0]].values.astype(np.float64).ravel()
        ds.close()
        return v

    def __call__(self, vals):
        vals = np.asarray(vals, dtype=np.float64).ravel()
        if vals.size != self.n:
            raise ValueError(f"Feld hat {vals.size} Punkte, CLAT/CLON {self.n}")
        return (vals[self.mask][self.i] * self.w).sum(axis=1).reshape(self.shape).astype(np.float32)


def regrid(da):
    """DataArray -> 2D-Array (TARGET_LAT x TARGET_LON, Süd->Nord)."""
    global _RG
    da = da.squeeze(drop=True)
    if "latitude" in da.dims and "longitude" in da.dims:
        da = da.sortby("latitude").sortby("longitude")
        f = RegularGridInterpolator((da.latitude.values, da.longitude.values), da.values.astype(np.float64),
                                    bounds_error=False, fill_value=np.nan)
        LON, LAT = np.meshgrid(TARGET_LON, TARGET_LAT)
        return f(np.stack([LAT, LON], axis=-1)).astype(np.float32)
    if _RG is None:
        _RG = Regridder(DATA)
    return _RG(da.values)


def read_2d(run, key, h):
    p = sc.local_path(DATA, run, key, h)
    if not p.exists():
        raise FileNotFoundError(p)
    ds = open_grib(str(p))
    out = regrid(ds[list(ds.data_vars)[0]])
    ds.close()
    return out


def read_static(name):
    p = sc.grid_path(DATA, name)
    if not p.exists():
        raise FileNotFoundError(p)
    ds = open_grib(str(p))
    out = regrid(ds[list(ds.data_vars)[0]])
    ds.close()
    return out


def read_pl(run, key, h, levels=LEVELS):
    """Alle Dateien <PARAM>/<Lauf>_PTxxxH00M*.grib2 durchsuchen -> {Level_hPa: 2D-Array} für LEVELS."""
    pat = str(DATA / sc.FIELDS[key] / f"{run:%Y%m%d%H}_{sc.step_name(h)[:-6]}*.grib2")
    files = sorted(glob.glob(pat))
    if not files:
        raise FileNotFoundError(pat)
    out = {}
    for f in files:
        ds = open_grib(f, typeOfLevel="isobaricInhPa")
        da = ds[list(ds.data_vars)[0]]
        levs = np.atleast_1d(ds["isobaricInhPa"].values).astype(float)
        levs = np.where(levs > 2000, levs / 100.0, levs)          # ggf. Pa -> hPa
        if "isobaricInhPa" in da.dims:
            for n, lev in enumerate(levs):
                if int(round(lev)) in levels:
                    out[int(round(lev))] = regrid(da.isel(isobaricInhPa=n))
        elif int(round(levs[0])) in levels:
            out[int(round(levs[0]))] = regrid(da)
        ds.close()
    missing = [l for l in levels if l not in out]
    if missing:
        raise FileNotFoundError(f"{sc.FIELDS[key]} Schritt {h}: Flächen {missing} fehlen")
    return out


# ------------------------------------------------------------------ Meteorologie (aus predict_strikecast.py übernommen)
def es_buck(T_K):
    Tc = T_K - 273.16
    return 6.1121 * np.exp((18.678 - Tc / 234.5) * (Tc / (257.14 + Tc)))


def theta_ep_bolton(T_K, p_hPa, q_kgkg):
    r = q_kgkg / np.maximum(1.0 - q_kgkg, 1e-9)
    e = np.maximum(r * p_hPa / (r + eps), 1e-6)
    T_lcl = 2840.0 / (3.5 * np.log(np.maximum(T_K, 1.0)) - np.log(np.maximum(e, 1e-9)) - 4.805) + 55.0
    return (T_K * (1000.0 / np.maximum(p_hPa, 1.0)) ** (0.2854 * (1.0 - 0.28 * r))
            * np.exp(r * (1.0 + 0.81 * r) * (3376.0 / np.maximum(T_lcl, 1.0) - 2.54)))


def q_from_rh(T_K, rh_pct, p_hPa):
    """Spezifische Feuchte (kg/kg) aus T, RELHUM und Druck."""
    e = np.clip(rh_pct, 0.0, 100.0) / 100.0 * es_buck(T_K)
    r = 0.622 * e / np.maximum(p_hPa - e, 1e-3)
    return r / (1.0 + r)


def calc_mu_parcel(t_pl, rh_pl, ps_Pa, t2m, td2m):
    """Most-Unstable-Parcel: Fläche mit max. theta-e zwischen 700 und 1000 hPa (wie AR-CHaMo-IFS-Skript).

    Ausgeschlossen werden Flächen mit p > p_sfc - 50 hPa (unter dem Boden bzw. in den untersten 50 hPa).
    Wo keine Fläche übrig bleibt (sehr hohes Gelände), wird das 2-m-Parcel verwendet.
    Rückgabe: (theta_e des Parcels, q des Parcels in kg/kg)
    """
    ps_hPa = ps_Pa / 100.0
    best_theta = np.full(ps_hPa.shape, -9999.0)
    best_q = np.zeros(ps_hPa.shape)
    with np.errstate(invalid="ignore", divide="ignore"):
        for lev in MU_LEVELS:
            q = q_from_rh(t_pl[lev], rh_pl[lev], float(lev))
            th = theta_ep_bolton(t_pl[lev], float(lev), q)
            ok = (lev <= ps_hPa - 50.0) & np.isfinite(th) & np.isfinite(q)
            better = ok & (th > best_theta)
            best_theta = np.where(better, th, best_theta)
            best_q = np.where(better, q, best_q)

    none = best_theta < -9000.0
    e_d = es_buck(td2m)
    r_sfc = np.clip(0.622 * e_d / (ps_hPa - e_d), 0.0, 0.06)
    q_sfc = r_sfc / (1.0 + r_sfc)
    th_sfc = theta_ep_bolton(t2m, ps_hPa, q_sfc)
    best_theta = np.where(none, th_sfc, best_theta)
    best_q = np.where(none, q_sfc, best_q)
    return best_theta, best_q


def calc_li(t500, q500, theta_e_parcel, n=40):
    """Lifted Index bei 500 hPa mit virtueller Temperatur: Tv(Umgebung) - Tv(Parcel)."""
    lo, hi = np.full_like(t500, 200.0), np.full_like(t500, 330.0)
    for _ in range(n):
        mid = 0.5 * (lo + hi)
        e = es_buck(mid)
        rs = np.clip(0.622 * e / (500.0 - e), 0.0, 0.06)
        f = theta_ep_bolton(mid, 500.0, rs / (1.0 + rs)) - theta_e_parcel
        hi = np.where(f > 0, mid, hi)
        lo = np.where(f > 0, lo, mid)
    tp = 0.5 * (lo + hi)
    r_parcel = eps * es_buck(tp) / (500.0 - es_buck(tp))
    r_env = q500 / (1.0 - q500)
    li = t500 * (1.0 + 0.61 * r_env) - tp * (1.0 + 0.61 * r_parcel)
    return np.clip(li, -20.0, 20.0)


def compute_predictors(t2m, td2m, ps, conv0_mm, conv1_mm, fr_land, t_pl, rh_pl, interval_s=3600.0):
    """Alle Eingaben 2D (Süd->Nord). t_pl/rh_pl: {hPa: 2D}. Konvektiver Niederschlag (RAIN_CON+SNOW_CON,
    akkumuliert) in mm (kg/m²) zu Intervallanfang (conv0) und -ende (conv1)."""
    rh_pl = {k: np.clip(v, 0.0, 100.0) for k, v in rh_pl.items()}
    rh_mean = np.mean([rh_pl[l] for l in RH_LEVELS], axis=0)

    # Most-Unstable-Parcel (700..1000 hPa) -> MU_MIXR und MU_LI
    theta_e_mu, q_mu = calc_mu_parcel(t_pl, rh_pl, ps, t2m, td2m)
    mu_mixr = np.clip(q_mu * 1000.0, 0.0, 60.0)                    # g/kg, wie q_maxthep*1000 im IFS-Skript
    q500 = q_from_rh(t_pl[500], rh_pl[500], 500.0)
    mu_li = calc_li(t_pl[500], q500, theta_e_mu)

    # mcpr: Rate in kg m-2 s-1 (= mm/s) über das Intervall
    conv_mm = np.maximum(conv1_mm - conv0_mm, 0.0)
    mcpr = np.clip(conv_mm / interval_s, 0.0, MCPR_MAX)

    return {
        "MU_LI":   mu_li,
        "MU_MIXR": mu_mixr,
        "lsm":     np.clip(fr_land, 0.0, 1.0),
        "RHmean":  rh_mean,
        "mcpr":    mcpr,
        # nur Info / Debug-Block im Bin-Skript:
        "PREC_MM": conv_mm,                 # konvektiver Niederschlag (RAIN_CON+SNOW_CON) im Intervall
        "T2M":     t2m,
        "T850":    t_pl[850],
    }


# ------------------------------------------------------------------ Schreiben
def save(pred, run, prev, step, out_dir):
    date = f"{run:%Y%m%d}"
    outfile = os.path.join(out_dir, f"predictors_{date}_{run:%H}Z_step{prev:03d}-{step:03d}.nc")
    run_naive = run.replace(tzinfo=None)
    times = np.array([run_naive + timedelta(hours=prev), run_naive + timedelta(hours=step)], dtype="datetime64[ns]")
    ds = xr.Dataset(
        {n: (["time", "latitude", "longitude"], np.stack([a, a], axis=0).astype(np.float32)) for n, a in pred.items()},
        coords={"time": times, "latitude": ("latitude", TARGET_LAT), "longitude": ("longitude", TARGET_LON)},
        attrs={"date": date, "run": f"{run:%H}Z", "step_start": prev, "step_end": step,
               "interval_hours": step - prev, "source": "DWD ICON-EU Open Data",
               "created": datetime.utcnow().isoformat(),
               "notes": "Strikecast-Prädiktoren aus ICON-EU (1-h-Fenster, Zustand am Intervallanfang)"},
    )
    ds.to_netcdf(outfile)
    print(f"  💾 {outfile}")


def main():
    global DATA
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default=os.path.join("data", "output"))
    ap.add_argument("--hmax", type=int, default=None, help="Standard: je Lauf aus tools/windows.py")
    ap.add_argument("--clean", action="store_true", help="alte predictors_*.nc im Ausgabeordner vorher löschen")
    a = ap.parse_args()
    DATA = Path(a.data)
    os.makedirs(a.out, exist_ok=True)
    if a.clean:
        for f in glob.glob(os.path.join(a.out, "predictors_*.nc")):
            os.remove(f)

    runs = sc.list_local_runs(DATA)          # Lauf wird aus den heruntergeladenen Dateien erkannt
    if not runs:
        raise SystemExit("Keine lokalen Läufe in data/ gefunden")
    run = runs[-1].replace(tzinfo=None)
    import datetime as _dt
    run = run.replace(tzinfo=_dt.timezone.utc)
    if a.hmax is None:
        a.hmax = hmax_for(run)
    print(f"=== Strikecast ICON-EU: Lauf {run:%Y-%m-%d %H} UTC, Schritte 0..{a.hmax} h ===")

    fr_land = read_static("FR_LAND")

    for prev in range(0, a.hmax):
        step = prev + 1
        print(f"Schritt {prev}h → {step}h")
        try:
            t2m, td2m, ps = (read_2d(run, k, prev) for k in ("t2m", "td2m", "ps"))
            # cp = RAIN_CON + SNOW_CON, akkumuliert ab Laufbeginn
            if prev == 0:
                conv0 = np.zeros_like(t2m)
            else:
                conv0 = read_2d(run, "rain_con", prev) + read_2d(run, "snow_con", prev)
            conv1 = read_2d(run, "rain_con", step) + read_2d(run, "snow_con", step)
            t_pl, rh_pl = read_pl(run, "t_pl", prev, T_LEVELS), read_pl(run, "rh_pl", prev)
        except FileNotFoundError as e:
            print(f"  ⚠️  fehlt, übersprungen: {e}")
            continue
        tg = read_opt(run, "tg", prev)

        rain = None
        try:
            r0 = np.zeros_like(t2m) if prev == 0 else read_2d(run, "rain_gsp", prev) + read_2d(run, "rain_con", prev)
            r1 = read_2d(run, "rain_gsp", step) + read_2d(run, "rain_con", step)
            rain = np.maximum(r1 - r0, 0.0)
        except FileNotFoundError as e:
            print(f"  ⚠️  Regen fehlt: {e}")

        # Neuschnee im 1-h-Fenster (cm) = (SNOW_GSP + SNOW_CON) * SNOW_CM_PER_MM, Differenz zweier Schritte
        snow = None
        try:
            s0 = (np.zeros_like(t2m) if prev == 0
                  else read_2d(run, "snow_gsp", prev) + read_2d(run, "snow_con", prev))
            s1 = read_2d(run, "snow_gsp", step) + read_2d(run, "snow_con", step)
            snow = np.maximum(s1 - s0, 0.0) * SNOW_CM_PER_MM
        except FileNotFoundError as e:
            print(f"  ⚠️  Schnee fehlt: {e}")

        # Maximale Böe im 1-h-Fenster in km/h (VMAX_10M in m/s, Schritt = Intervallende)
        vmax = None
        try:
            vmax = read_2d(run, "vmax10", step) * 3.6
        except FileNotFoundError as e:
            print(f"  ⚠️  Böen fehlen: {e}")

        pred = compute_predictors(t2m, td2m, ps, conv0, conv1, fr_land, t_pl, rh_pl,
                                  interval_s=(step - prev) * 3600.0)
        pred["TD2M"] = td2m
        if rain is not None:
            pred["RAIN_MM"] = rain
        if snow is not None:
            pred["SNOW_CM"] = snow            # cm Neuschnee im 1-h-Fenster (wird von schnee_geojson.py aufsummiert)
        if vmax is not None:
            pred["VMAX_KMH"] = vmax           # km/h, wird von windboen_geojson.py über das Fenster maximiert
        if tg is not None:
            pred["TG"] = tg
        save(pred, run, prev, step, a.out)
    print("✅ Fertig")


if __name__ == "__main__":
    main()