"""Capa de predicción. El frontend solo usa: estado(), firma() y predecir().

Contrato (no cambia aunque cambies de modelo):
  Xw      (N, 3, 17, 13, 4)  GFS [t-2, t-1, t] en unidades físicas, fila 0 = norte
  tiempos (N,)               'YYYYMMDDHH' en UTC de la hora t
  est                        static.npz: dem, wrf_lats, wrf_lons, gfs_lats, gfs_lons
  salida  (N, 70, 35, 4)     RH (%), T (K), U, V (m/s), fila 0 = sur

Qué modelo se carga lo decide models/modelo.json. Sin pesos NO se predice nada.
"""
import importlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

MODELS = Path(__file__).resolve().parents[2] / "models"


class ModeloNoDisponible(RuntimeError):
    pass


def _config():
    ruta = MODELS / "modelo.json"
    if not ruta.exists():
        raise ModeloNoDisponible("Falta models/modelo.json")
    return json.loads(ruta.read_text(encoding="utf-8"))


def _archivos():
    c = _config()
    return [MODELS / c["pesos"], MODELS / c["normalizacion"]]


def estado():
    """Lista de archivos que faltan (vacía = modelo listo)."""
    return [f"models/{p.name}" for p in _archivos() if not p.exists()]


def firma():
    """Cambia al reemplazar pesos o configuración: invalida las cachés."""
    return tuple((p.name, p.stat().st_mtime_ns) for p in [MODELS / "modelo.json", *_archivos()] if p.exists())


@lru_cache(maxsize=1)
def _cargar(_firma, dem, wlat, wlon, glat, glon):
    c = _config()
    modulo = importlib.import_module(f"{__name__}.adaptadores.{c['adaptador']}")
    est = {"dem": np.array(dem).reshape(70, 35), "wrf_lats": np.array(wlat), "wrf_lons": np.array(wlon),
           "gfs_lats": np.array(glat), "gfs_lons": np.array(glon)}
    return modulo.Predictor(*_archivos(), est)


def predecir(Xw, tiempos, est):
    faltan = estado()
    if faltan:
        raise ModeloNoDisponible("Faltan: " + ", ".join(faltan))
    Xw = np.asarray(Xw, dtype=np.float32)
    if Xw.ndim != 5 or Xw.shape[1:] != (3, 17, 13, 4) or len(Xw) != len(tiempos):
        raise ValueError(f"Entrada inválida: {Xw.shape}, {len(tiempos)} tiempos")
    if not np.isfinite(Xw).all():
        raise ValueError("La entrada GFS tiene valores vacíos")
    claves = ("dem", "wrf_lats", "wrf_lons", "gfs_lats", "gfs_lons")
    modelo = _cargar(firma(), *(tuple(np.asarray(est[k], dtype=float).ravel().tolist()) for k in claves))
    sal = np.asarray(modelo(Xw, np.asarray(tiempos).astype(str)))
    if sal.shape != (len(Xw), 70, 35, 4) or not np.isfinite(sal).all():
        raise ValueError(f"Salida inválida del modelo: {sal.shape}")
    return sal      # sin recortes ni correcciones: lo mismo que va a la submission
