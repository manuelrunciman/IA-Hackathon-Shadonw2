"""Cálculo y lectura del pronóstico. El cálculo (pesado) lo hace app/actualizar_pronostico.py;
la página solo lee el archivo guardado, así no gasta tiempo ni batería al abrirse."""
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

import prediccion
from nucleo import datos

CARPETA = datos.APP / "cache"


def ruta(es_demo):
    return CARPETA / ("pronostico_demo.npz" if es_demo else "pronostico.npz")


def calcular(es_demo, avance=None):
    """Descarga el GFS (o usa la noche demo), corre el modelo y devuelve (sal, gfs, horas_utc, info)."""
    est = datos.cargar_estaticos()
    X, times, info = datos.gfs_demo() if es_demo else datos.gfs_actual()
    Xw, tw = datos.ventanas(X, times)
    if not es_demo:   # solo lo que se muestra: de hoy 00:00 al amanecer de la tercera noche
        hoy = datos.ahora_peru().date()
        limite = datetime.combine(hoy + timedelta(days=3), datetime.min.time()) + timedelta(hours=8)
        ok = [k for k, x in enumerate(tw) if hoy <= datos.a_hora_peru(x).date() and datos.a_hora_peru(x) < limite]
        Xw, tw = Xw[ok], tw[ok]
    sal = datos.prediccion_en_disco(Xw, tw, prediccion.firma(), lambda x, tt: prediccion.predecir(x, tt, est), avance)
    return sal, Xw[:, -1], tw, info


def guardar(es_demo, resultado):
    sal, gfs, tw, info = resultado
    CARPETA.mkdir(parents=True, exist_ok=True)
    destino = ruta(es_demo)
    tmp = destino.with_name(destino.stem + ".tmp.npz")
    np.savez_compressed(tmp, sal=sal, gfs=gfs, tiempos=np.asarray(tw).astype(str), fuente=info["fuente"],
                        respaldo=bool(info["respaldo"]), edad_h=-1.0 if info["edad_h"] is None else info["edad_h"],
                        generado=time.time(), firma=repr(prediccion.firma()))
    import os
    os.replace(tmp, destino)


def leer(es_demo):
    """(sal, gfs, horas_peru, info). FileNotFoundError si no hay archivo; ValueError si es de otros pesos."""
    destino = ruta(es_demo)
    if not destino.exists():
        raise FileNotFoundError(str(destino))
    with np.load(destino) as z:
        if str(z["firma"]) != repr(prediccion.firma()):
            raise ValueError("pesos")
        info = {"fuente": str(z["fuente"]), "respaldo": bool(z["respaldo"]),
                "edad_h": float(z["edad_h"]), "generado_h": (time.time() - float(z["generado"])) / 3600}
        return z["sal"], z["gfs"], [datos.a_hora_peru(x) for x in z["tiempos"]], info
