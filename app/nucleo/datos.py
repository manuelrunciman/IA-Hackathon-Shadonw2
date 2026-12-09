"""static.npz, GFS actual (con caché en disco) y noche demo."""
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from gfs_forecast import get_gfs_forecast, make_windows   # el oficial, sin cambios

APP = Path(__file__).resolve().parents[1]
STATIC = APP.parent / "data" / "static.npz"
CACHE = APP / "cache" / "gfs_actual.npz"
DEMO = APP / "demo" / "noche_fria.npz"          # GFS pasado de Open-Meteo (se puede subir)
DEMO_LOCAL = APP / "demo" / "local_test.npz"    # recorte de test.npz (NO subir)
TTL_HORAS = 3
HORAS_PRONOSTICO = 72
HORAS_PASADAS = 27       # cubre entero el día en curso (desde las 08:00) más la ventana t-2
UTC_A_PERU = timedelta(hours=-5)


def cargar_estaticos(ruta=STATIC):
    if not Path(ruta).exists():
        raise FileNotFoundError("Falta data/static.npz (pestaña Data de Kaggle).")
    with np.load(ruta) as z:
        est = {k: np.asarray(z[k], dtype=float) for k in ("dem", "wrf_lats", "wrf_lons", "gfs_lats", "gfs_lons")}
    # grillas 2D para el producto. WRF/DEM: fila 0 = sur; GFS: fila 0 = norte
    est["lat"], est["lon"] = np.meshgrid(est["wrf_lats"], est["wrf_lons"], indexing="ij")
    est["glat"], est["glon"] = np.meshgrid(est["gfs_lats"], est["gfs_lons"], indexing="ij")
    return est


def a_hora_peru(t):
    return datetime.strptime(str(t), "%Y%m%d%H") + UTC_A_PERU


def ahora_peru():
    return (datetime.now(timezone.utc) + UTC_A_PERU).replace(tzinfo=None)


def ventanas(X, times):
    """Ventanas oficiales; descarta las 2 primeras horas, que no tienen historia real."""
    Xw, tw = make_windows(X, times)
    return np.asarray(Xw[2:], dtype=np.float32), np.asarray(tw[2:]).astype(str)


def guardar(ruta, X, times, fuente):
    X = np.asarray(X)
    if X.ndim != 4 or X.shape[1:] != (17, 13, 4) or len(X) < 3 or not np.isfinite(X).all():
        raise ValueError(f"GFS con formato inesperado: {X.shape}")
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tmp = ruta.with_name(ruta.stem + ".tmp.npz")
    np.savez_compressed(tmp, X=X, times=np.asarray(times).astype(str), fuente=fuente)
    os.replace(tmp, ruta)     # atómico: nunca queda un caché a medias


def _leer(ruta):
    with np.load(ruta) as z:
        return z["X"], z["times"], str(z["fuente"])


def _info(fuente, edad=None, respaldo=False):
    return {"fuente": fuente, "edad_h": edad, "respaldo": respaldo}


def gfs_actual():
    """(X, times, info). Descarga si el caché venció; si falla, usa la última descarga."""
    edad = (time.time() - CACHE.stat().st_mtime) / 3600 if CACHE.exists() else None
    respaldo = False
    if edad is None or edad >= TTL_HORAS:
        try:
            X, times = get_gfs_forecast(forecast_hours=HORAS_PRONOSTICO, past_hours=HORAS_PASADAS)
            guardar(CACHE, X, times, "GFS actual (Open-Meteo)")
            edad = 0.0
        except Exception as e:
            if edad is None:
                raise RuntimeError(f"No se pudo descargar el GFS y no hay caché: {e}") from e
            respaldo = True
    X, times, fuente = _leer(CACHE)
    return X, times, _info(fuente, edad, respaldo)


def prediccion_en_disco(Xw, tw, firma, calcular, avance=None, trozo=6):
    """Calcula el modelo por trozos y guarda cada uno: si el GFS y los pesos no cambiaron, no se repite,
    y si la persona recarga a medias, el cálculo sigue donde quedó."""
    import hashlib
    carpeta = APP / "cache" / "pred"
    carpeta.mkdir(parents=True, exist_ok=True)
    for viejo in carpeta.glob("*.npy"):      # se limpian los de más de 2 días
        if time.time() - viejo.stat().st_mtime > 48 * 3600:
            viejo.unlink(missing_ok=True)
    out = []
    for n, a in enumerate(range(0, len(Xw), trozo)):
        x, tt = np.ascontiguousarray(Xw[a:a + trozo]), tw[a:a + trozo]
        clave = hashlib.sha256(x.tobytes() + "|".join(map(str, tt)).encode() + repr(firma).encode()).hexdigest()[:32]
        ruta = carpeta / f"{clave}.npy"
        try:
            y = np.load(ruta)
        except Exception:
            y = np.asarray(calcular(x, tt), dtype=np.float32)
            tmp = carpeta / f"{clave}.tmp.npy"
            np.save(tmp, y)
            os.replace(tmp, ruta)
        out.append(y)
        if avance:
            avance(min(a + trozo, len(Xw)), len(Xw))
    return np.concatenate(out)


def gfs_demo():
    ruta = DEMO if DEMO.exists() else DEMO_LOCAL
    if not ruta.exists():
        raise FileNotFoundError("Aún no existe la noche demo. Ejecuta una vez: python app/preparar_demo.py")
    X, times, fuente = _leer(ruta)
    return X, times, _info(fuente)
