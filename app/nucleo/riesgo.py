"""Semáforo de helada por noche (18:00 a 07:00, hora de Perú)."""
import math
from datetime import timedelta

UMBRAL_ROJO = 0.0   # °C a 2 m: helada
UMBRAL_AMBAR = 4.0  # °C a 2 m: posible helada a ras del suelo
NIVELES = ("verde", "ambar", "rojo")


def noche_de(h):
    if h.hour >= 18:
        return h.date()
    if h.hour <= 6:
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
    return {d: ks for d, ks in noches(horas).items() if len(ks) >= 12 and horas[ks[-1]].hour == 6}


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
    h0 = [horas[idx[n]] for n, v in enumerate(t) if round(float(v), 1) <= UMBRAL_ROJO]
    viento = ((sal[idx, i, j, 2] ** 2 + sal[idx, i, j, 3] ** 2) ** 0.5).max() * 3.6
    hum = float(sal[idx[k], i, j, 0])
    return {
        "horas_helada": sum(round(float(v), 1) <= UMBRAL_ROJO for v in t),
        "horas_riesgo": len(bajo),
        "rocio_c": punto_rocio(float(t[k]), hum),
        "lugar": lugar["nombre"], "provincia": lugar["provincia"], "altitud_m": lugar["altitud"],
        "dia": noche.day, "mes": noche.month, "nivel": nivel(tmin), "tmin_c": tmin,
        "hora_tmin": horas[idx[k]].strftime("%H:%M"),
        "hora_inicio_riesgo": bajo[0].strftime("%H:%M") if bajo else None,
        "hora_fin_riesgo": bajo[-1].strftime("%H:%M") if bajo else None,
        "ini_helada": h0[0].strftime("%H:%M") if h0 else None, "fin_helada": h0[-1].strftime("%H:%M") if h0 else None,
        "humedad_pct": int(round(float(sal[idx[k], i, j, 0]))),
        "viento_max_kmh": int(round(float(viento))),
        "horas_con_datos": len(idx),
    }


def punto_rocio(temp_c, humedad_pct):
    """Fórmula de Magnus. La humedad se limita a 1-100 %: fuera de ese rango no tiene sentido físico."""
    h = min(max(humedad_pct, 1.0), 100.0)
    g = math.log(h / 100) + 17.62 * temp_c / (243.12 + temp_c)
    return round(243.12 * g / (17.62 - g), 1) + 0.0


def zona(sal, idx):
    """Cifras de toda la zona del modelo, celda por celda de 3 km."""
    minimas = (sal[idx, :, :, 1].min(axis=0) - 273.15).round(1)
    return {
        "minima_c": round(float(minimas.min()), 1),
        "media_c": round(float(minimas.mean()), 1),
        "pct_helada": int(round(100 * float((minimas <= UMBRAL_ROJO).mean()))),
        "pct_riesgo": int(round(100 * float((minimas <= UMBRAL_AMBAR).mean()))),
    }


def dia_de(h):
    """El «día» va de 08:00 a 07:00 del siguiente, para que contenga entera la noche que le sigue."""
    return (h - timedelta(hours=8)).date()


def tres_dias(horas, desde):
    """{fecha: índices} de los 3 primeros días a partir de `desde` que cubre el pronóstico."""
    out = {}
    for k, h in enumerate(horas):
        d = dia_de(h)
        if d >= desde:
            out.setdefault(d, []).append(k)
    # un resto de pocas horas al final no es un día
    return dict([(d, ks) for d, ks in sorted(out.items()) if len(ks) >= 6][:3])
