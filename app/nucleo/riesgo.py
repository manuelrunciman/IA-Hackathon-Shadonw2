"""Semáforo de helada por noche (18:00 a 07:00, hora de Perú)."""
from datetime import timedelta

UMBRAL_ROJO = 0.0   # °C a 2 m: helada
UMBRAL_AMBAR = 4.0  # °C a 2 m: posible helada a ras del suelo
NIVELES = ("verde", "ambar", "rojo")


def noche_de(h):
    if h.hour >= 18:
        return h.date()
    if h.hour <= 7:
        return (h - timedelta(days=1)).date()
    return None


def noches(horas):
    out = {}
    for k, h in enumerate(horas):
        d = noche_de(h)
        if d:
            out.setdefault(d, []).append(k)
    return out


def noches_completas(horas):
    """Solo noches que llegan al amanecer: con una noche a medias, el semáforo podría dar un falso verde."""
    return {d: ks for d, ks in noches(horas).items() if len(ks) >= 12 and 6 <= horas[ks[-1]].hour <= 7}


def nivel(tmin):
    if tmin <= UMBRAL_ROJO:
        return "rojo"
    return "ambar" if tmin <= UMBRAL_AMBAR else "verde"


def resumen(sal, horas, idx, lugar, noche):
    """JSON de una noche en un lugar: la ÚNICA fuente de datos de frases, boletín y aviso IA."""
    i, j = lugar["i"], lugar["j"]
    t = sal[idx, i, j, 1] - 273.15
    k = int(t.argmin())
    # se clasifica el valor redondeado, para que color y número mostrado nunca se contradigan
    tmin = round(float(t[k]), 1) + 0.0
    bajo = [horas[idx[n]] for n, v in enumerate(t) if round(float(v), 1) <= UMBRAL_AMBAR]
    viento = ((sal[idx, i, j, 2] ** 2 + sal[idx, i, j, 3] ** 2) ** 0.5).max() * 3.6
    return {
        "lugar": lugar["nombre"], "provincia": lugar["provincia"], "altitud_m": lugar["altitud"],
        "dia": noche.day, "mes": noche.month, "nivel": nivel(tmin), "tmin_c": tmin,
        "hora_tmin": horas[idx[k]].strftime("%H:%M"),
        "hora_inicio_riesgo": bajo[0].strftime("%H:%M") if bajo else None,
        "humedad_pct": int(round(float(sal[idx[k], i, j, 0]))),
        "viento_max_kmh": int(round(float(viento))),
        "horas_con_datos": len(idx),
    }
