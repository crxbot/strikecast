"""Gefrierender Regen nach Birk et al. (2021), "Modified Bourgouin", auf Druckflächen.

Rückgabe je Gitterpunkt (0..1): P(Regen gefriert | Niederschlag fällt).
NaN = keine Niederschlagsschicht im Profil erkannt (Aufrufer nutzt dann die Boden-Heuristik).
"""
import numpy as np

G, RD, T0 = 9.81, 287.04, 273.15


def es_water(t):
    return 6.112 * np.exp(17.62 * t / (243.12 + t))


def es_ice(t):
    return 6.112 * np.exp(22.46 * t / (272.62 + t))


def wet_bulb(t, p, e, iters=12):
    tw = t - 1.0
    for _ in range(iters):
        es, gam = es_water(tw), 6.6e-4 * (1.0 + 1.15e-3 * tw)
        f = es - gam * p * (t - tw) - e
        tw = tw - f / (es * 17.62 * 243.12 / (243.12 + tw) ** 2 + gam * p)
    return np.minimum(tw, t)


def layer_energies(tw, z, nlayers=10):
    """Energie (J/kg) der abwechselnd warmen/kalten Schichten, vom Boden aus."""
    n, m = tw.shape
    E, layer, rows = np.zeros((n, nlayers)), np.zeros(n, int), np.arange(n)
    for i in range(m - 1):
        a, b, dz = tw[:, i], tw[:, i + 1], z[:, i + 1] - z[:, i]
        cross = (a > 0) != (b > 0)
        f = np.where(cross, a / np.where(cross, a - b, 1.0), 1.0)
        E[rows, layer] += np.where(cross, a * f * dz / 2, (a + b) * dz / 2)
        layer = np.minimum(layer + cross, nlayers - 1)
        E[rows, layer] += np.where(cross, b * (1 - f) * dz / 2, 0.0)
    return E * (G / T0)


def prob_ice(t, rhice, z):
    n, m = t.shape
    moist = rhice > 0.75
    cand, start, tmin = np.full(n, np.nan), np.zeros(n), np.full(n, np.inf)
    dry_start, blocked, inside = z[:, 0].copy(), np.zeros(n, bool), np.zeros(n, bool)
    for i in range(m + 1):
        mi = moist[:, i] if i < m else np.zeros(n, bool)
        end = inside & ~mi
        if end.any():
            top = z[:, i - 1]
            blocked |= end & (start - dry_start > 1500.0)
            cand = np.where(end & (top - start > 1000.0) & ~blocked, tmin, cand)
            dry_start = np.where(end, top, dry_start)
        if i < m:
            new = mi & ~inside
            start = np.where(new, z[:, i], start)
            tmin = np.where(new, t[:, i], np.where(mi, np.minimum(tmin, t[:, i]), tmin))
        inside = mi
    poly = -0.065 * cand**4 - 3.1544 * cand**3 - 56.414 * cand**2 - 449.6 * cand - 1308.0
    pi = np.where(cand <= -15, 100.0, np.where(cand >= -7, 0.0, np.clip(poly, 0, 100)))
    return np.where(np.isnan(cand), np.nan, pi)


def birk(tw, t, rhice, z):
    """(prob_rain, prob_fzra) in Prozent; Achse 1 = Höhe, Index 0 = 2 m."""
    E = layer_energies(tw, z)
    warm = tw[:, 0] > 0
    total = np.clip(E, 0, None).sum(1)
    aloft = np.where(warm, np.clip(E[:, 2:], 0, None).sum(1), np.clip(E[:, 1:], 0, None).sum(1))
    re = np.clip(np.where(warm, np.where(aloft > 0, -E[:, 1], 0.0), -E[:, 0]), 0, None)
    me = np.where(aloft > 0, aloft, total)
    fz = np.clip(-2.1 * re + 0.2 * me + 458.0, 0, 100)
    fz = np.where(me < 5.0, fz * 0.2 * me, fz)
    pice = prob_ice(t, rhice, z)
    fz = np.clip((100 - pice) + pice / 100 * fz, 0, 100)
    nan = np.isnan(pice)
    return (np.where(nan, np.nan, np.where(warm, fz, 0.0)),
            np.where(nan, np.nan, np.where(warm, 0.0, fz)))


def freezing_rain_prob(t_pl, rh_pl, ps_Pa, t2m, td2m, tg=None, temp=-0.1, width=0.7):
    """t_pl [K] / rh_pl [%]: {hPa: 2D}; t2m, td2m, tg in K; ps in Pa."""
    levs = sorted(set(t_pl) & set(rh_pl), reverse=True)        # unten -> oben
    shape = t2m.shape
    ps = ps_Pa.ravel().astype(float) / 100
    ts = t2m.ravel().astype(float) - T0
    es_s = es_water(td2m.ravel().astype(float) - T0)
    P, T, E, Z = [ps], [ts], [es_s], [np.zeros_like(ps)]
    for lev in levs:
        above = lev < ps                                        # unter Boden -> Nullschicht
        p = np.where(above, lev, P[-1])
        t = np.where(above, t_pl[lev].ravel() - T0, T[-1])
        e = np.where(above, np.clip(rh_pl[lev].ravel(), 0, 100) / 100 * es_water(t), E[-1])
        tv = (0.5 * (t + T[-1]) + T0) * (1 + 0.378 * 0.5 * (e / p + E[-1] / P[-1]))
        Z.append(Z[-1] + RD * tv / G * np.log(P[-1] / p))       # hypsometrisch, m über Grund
        P.append(p), T.append(t), E.append(e)
    P, T, E, Z = (np.stack(a, axis=1) for a in (P, T, E, Z))
    rain, fzra = birk(wet_bulb(T, P, E), T, E / es_ice(T), Z)
    if tg is not None:                                          # Regen auf gefrorenem Boden
        cold = 0.5 * (1 + np.tanh((temp - (tg.ravel() - T0)) / (2 * width)))
        fzra = fzra + rain * cold
    return (np.clip(fzra, 0, 100) / 100).reshape(shape).astype(np.float32)
