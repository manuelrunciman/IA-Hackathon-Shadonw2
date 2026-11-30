"""
shadonw · Consulta espacial (T06): lat/lon → celda WRF → valores de A y B → JSON del contrato.

Reglas (ver SDD_Shadonw/docs/diseno-tecnico.md):
- Grilla WRF 70 × 35: fila 0 = SUR, columna 0 = OESTE (wrf_lats y wrf_lons crecientes).
- El modelo trabaja en kelvin; aquí se convierte a °C UNA sola vez.
- status: "ok" | "outside" (fuera de la grilla) | "missing" (dentro, pero sin dato finito).
"""
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np

from config import DECIMALES, RESOLUCION_KM, ZONA_HORARIA


def k_a_c(t_k):
    """Kelvin → °C."""
    return t_k - 273.15


def a_utc(t):
    """Acepta datetime, 'YYYYMMDDHH' (formato Kaggle) o ISO 8601; devuelve datetime en UTC."""
    if isinstance(t, datetime):
        return t if t.tzinfo else t.replace(tzinfo=timezone.utc)
    s = str(t)
    if len(s) == 10 and s.isdigit():
        return datetime.strptime(s, "%Y%m%d%H").replace(tzinfo=timezone.utc)
    return a_utc(datetime.fromisoformat(s.replace("Z", "+00:00")))


def utc_a_lima(t):
    """Hora UTC → hora local de Lima (maneja el cambio de fecha)."""
    return a_utc(t).astimezone(ZoneInfo(ZONA_HORARIA))


DIAS = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"]


def hora_corta(t):
    """'lun 30/11 · 05:00' en hora de Lima (sin depender del idioma del sistema)."""
    h = utc_a_lima(t)
    return f"{DIAS[h.weekday()]} {h:%d/%m · %H:%M}"


def iso_utc(t):
    return a_utc(t).strftime("%Y-%m-%dT%H:%M:%SZ")


def celda(lat, lon, wrf_lats, wrf_lons):
    """
    Celda (fila, columna) más cercana, o None si el punto cae fuera de la grilla.
    Se acepta hasta media celda más allá del primer/último centro.
    """
    wrf_lats, wrf_lons = np.asarray(wrf_lats), np.asarray(wrf_lons)
    mlat = abs(wrf_lats[1] - wrf_lats[0]) / 2
    mlon = abs(wrf_lons[1] - wrf_lons[0]) / 2
    if not (wrf_lats.min() - mlat <= lat <= wrf_lats.max() + mlat):
        return None
    if not (wrf_lons.min() - mlon <= lon <= wrf_lons.max() + mlon):
        return None
    return int(np.abs(wrf_lats - lat).argmin()), int(np.abs(wrf_lons - lon).argmin())


def comparar(t_mapa_k, puntos, wrf_lats, wrf_lons, valid_time_utc, model_version, retrieved_at_utc=None):
    """
    t_mapa_k : (70, 35) temperatura en kelvin para UNA hora (salida del modelo, fila 0 = sur).
    puntos   : [("A", lat, lon), ("B", lat, lon)]
    Devuelve el dict del contrato frontend ↔ backend.
    """
    out = []
    for label, lat, lon in puntos:
        c = celda(lat, lon, wrf_lats, wrf_lons)
        if c is None:
            out.append(dict(label=label, status="outside", cell=None, temperature_c=None))
            continue
        v = float(t_mapa_k[c])
        if not np.isfinite(v):
            out.append(dict(label=label, status="missing", cell=list(c), temperature_c=None))
            continue
        out.append(dict(label=label, status="ok", cell=list(c), temperature_c=round(k_a_c(v), DECIMALES)))
    return dict(
        valid_time_utc=iso_utc(valid_time_utc),
        retrieved_at_utc=iso_utc(retrieved_at_utc or datetime.now(timezone.utc)),
        model_version=model_version,
        resolution_km=RESOLUCION_KM,
        points=out,
    )


def resumen(resp):
    """Frase para el ganadero a partir del JSON del contrato."""
    p = {x["label"]: x for x in resp["points"]}
    a, b = p["A"], p["B"]
    for x in (a, b):
        if x["status"] == "outside":
            return f"El lugar {x['label']} está fuera de la zona que cubre el modelo; no se puede comparar."
        if x["status"] == "missing":
            return f"No hay dato para el lugar {x['label']} a esa hora; no se puede comparar."
    if a["cell"] == b["cell"]:
        return (f"A y B caen en la misma celda de {resp['resolution_km']} km: "
                f"el modelo les da la misma temperatura ({a['temperature_c']} °C).")
    d = round(a["temperature_c"] - b["temperature_c"], DECIMALES)
    if d == 0:
        return f"A y B tendrán la misma temperatura ({a['temperature_c']} °C)."
    frio, otro = ("A", "B") if d < 0 else ("B", "A")
    return f"{frio} estará {abs(d)} °C más frío que {otro}."
