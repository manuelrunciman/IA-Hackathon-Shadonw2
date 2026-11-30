"""
shadonw · Modelo en la app (T05): cargar los pesos de models/ y predecir igual que en el notebook.

Contrato:
    cargar(ruta) -> objeto con todo lo necesario (redes + normalización + LAGS)
    predecir(modelo, Xw, horas_utc, static) -> (N, 70, 35, 4)  RH %, T K, U m/s, V m/s · fila 0 = SUR

`model_final.pt` (lo guarda train/submission_notebook.ipynb) trae:
    states (una por semilla), cfg, lags, MU, SD, CLIM, ASD, RSD, YMU, YSD, LAPSE, DD
Hay que reconstruir la clase Net del notebook (misma arquitectura) y la misma preparación del GFS.
Prueba de aceptación: con una muestra de test, la salida coincide con la del notebook.
"""
from config import PESOS


def cargar(ruta=PESOS):
    """TODO T05: torch.load(ruta, map_location='cpu'), reconstruir Net por cada state y ponerlas en eval()."""
    raise NotImplementedError("T05: cargar los pesos de models/model_final.pt")


def predecir(modelo, Xw, horas_utc, static):
    """
    Xw        : (N, len(LAGS), 17, 13, 4) ventanas del GFS (app/gfs_forecast.make_windows), unidades físicas.
    horas_utc : (N,) hora UTC 0–23 de cada ventana.
    TODO T05: promedio de las semillas, base GFS + corrección por altura, RH recortada a 0–100.
    """
    raise NotImplementedError("T05: predicción con el modelo del equipo")
