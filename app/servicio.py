"""
shadonw · Servicio (T06): GFS actual → nuestro modelo → mapas 3 km → consulta de A y B.

Lo pesado (bajar el GFS y predecir) se hace UNA vez por pronóstico; las consultas leen ese resultado.
La interfaz (main.py) decide cómo guardarlo en caché.
"""
import json
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from config import (
    DEMO_FECHA_FIN,
    DEMO_FECHA_INICIO,
    GFS_CACHE,
    GFS_DEMO_CACHE,
    LUGARES,
    MODEL_VERSION,
    PESOS,
    STATIC,
)
from consulta import celda, comparar, k_a_c
from gfs_forecast import get_gfs_forecast

HORAS_PRONOSTICO = 48
CACHE_HORAS = 3          # el GFS se actualiza 4 veces al día; no hace falta bajarlo más seguido
# A las 00 UTC (7 p. m. en Lima) la referencia WRF del concurso tiene un salto (más frío y más húmedo que las
# horas vecinas; el gradiente de T aprendido cambia de signo). El modelo lo imita: sirve para Kaggle, pero en la
# app crearía una "helada a las 7 de la noche" falsa. No se usa para buscar el momento más frío y se avisa.
HORAS_UTC_DUDOSAS = (0,)


def hora_dudosa(t):
    return int(str(t)[-2:]) in HORAS_UTC_DUDOSAS


class FaltaArchivo(Exception):
    """Falta static.npz o los pesos: la app no puede usar el modelo."""


@dataclass
class Pronostico:
    Y: np.ndarray              # (H, 70, 35, 4) RH %, T K, U, V · fila 0 = sur
    times: np.ndarray          # (H,) 'YYYYMMDDHH' UTC
    retrieved_at_utc: datetime
    model_version: str
    X: np.ndarray | None = None  # (H, 17, 13, 4) GFS 27 km · fila 0 = norte (para mapa RF-04)
    historico: bool = False      # True solo en modo Demo: noche fría (fechas pasadas)


def cargar_static(ruta=STATIC):
    if not ruta.exists():
        raise FaltaArchivo(f"No encuentro {ruta}. Bájalo de Kaggle a data/ (ver data/README.md).")
    return dict(np.load(ruta))


def cargar_modelo(static, ruta=PESOS):
    if not ruta.exists():
        raise FaltaArchivo(f"No encuentro los pesos en {ruta}. Descarga model_final.pt del notebook de Kaggle a models/.")
    from modelo import cargar          # importa torch solo si hay pesos
    return cargar(static, ruta=ruta, version=MODEL_VERSION)


def pronostico_actual(modelo, horas=HORAS_PRONOSTICO):
    """Baja el GFS actual de Open-Meteo (con caché en disco) y corre nuestro modelo."""
    X, times = get_gfs_forecast(forecast_hours=horas, past_hours=2,
                                cache_path=str(GFS_CACHE), cache_max_age_h=CACHE_HORAS)
    Y, times = modelo.predecir(X, times)
    bajado = datetime.fromtimestamp(GFS_CACHE.stat().st_mtime, timezone.utc) if GFS_CACHE.exists() \
        else datetime.now(timezone.utc)
    return Pronostico(Y, times, bajado, modelo.version or MODEL_VERSION, X=X)


def pronostico_historico(
    modelo,
    start_date=DEMO_FECHA_INICIO,
    end_date=DEMO_FECHA_FIN,
    cache_path=GFS_DEMO_CACHE,
):
    """
    Descarga (o lee de caché en disco) un GFS histórico y lo pasa por nuestro modelo.
    Solo para el modo Demo: noche fría del producto; NUNCA usar para entrenar.
    """
    X = times = None
    if cache_path and cache_path.exists():
        d = np.load(cache_path)
        ini_cache = str(d["start_date"].item()) if "start_date" in d.files else ""
        fin_cache = str(d["end_date"].item()) if "end_date" in d.files else ""
        if ini_cache == str(start_date) and fin_cache == str(end_date):
            X, times = d["X"], d["times"]

    if X is None or times is None:
        X, times = get_gfs_forecast(start_date=start_date, end_date=end_date)
        if cache_path:
            np.savez_compressed(
                cache_path,
                X=X,
                times=times,
                start_date=np.array(str(start_date)),
                end_date=np.array(str(end_date)),
            )

    Y, times = modelo.predecir(X, times)
    bajado = datetime.fromtimestamp(cache_path.stat().st_mtime, timezone.utc) if (cache_path and cache_path.exists()) \
        else datetime.now(timezone.utc)
    return Pronostico(Y, times, bajado, modelo.version or MODEL_VERSION, X=X, historico=True)


def horas_futuras(p, ahora=None):
    """Índices de las horas desde la hora actual en adelante."""
    ahora = (ahora or datetime.now(timezone.utc)).strftime("%Y%m%d%H")
    idx = [i for i, t in enumerate(p.times) if t >= ahora]
    return idx or list(range(len(p.times)))


def consultar(p, i_hora, puntos, static):
    """puntos: [("A", lat, lon), ("B", lat, lon)] → JSON del contrato para la hora p.times[i_hora]."""
    return comparar(p.Y[i_hora, ..., 1], puntos, static["wrf_lats"], static["wrf_lons"],
                    valid_time_utc=p.times[i_hora], model_version=p.model_version,
                    retrieved_at_utc=p.retrieved_at_utc)


def punto_mas_frio(p, i_hora, static):
    """(lat, lon, temperatura °C, altura m) de la celda más fría a esa hora (RF-03: se lee sin colores)."""
    T = p.Y[i_hora, ..., 1]
    i, j = np.unravel_index(np.nanargmin(T), T.shape)
    return float(static["wrf_lats"][i]), float(static["wrf_lons"][j]), round(float(T[i, j]) - 273.15, 1), \
        float(static["dem"][i, j])


def cargar_lugares(ruta=LUGARES):
    """Centros poblados de app/lugares.json (nombre, distrito, provincia, lat, lon, altitud_m)."""
    return json.loads(ruta.read_text(encoding="utf-8"))


def minimo_proximas(p, lat, lon, static, horas=24, ahora=None):
    """(índice de hora, °C) del momento más frío en las próximas `horas` para ese punto, o None si está fuera."""
    c = celda(lat, lon, static["wrf_lats"], static["wrf_lons"])
    if c is None:
        return None
    idx = [i for i in horas_futuras(p, ahora)[:horas] if not hora_dudosa(p.times[i])]
    serie = p.Y[idx, c[0], c[1], 1]
    k = int(np.nanargmin(serie))
    return idx[k], round(float(k_a_c(serie[k])), 1)
