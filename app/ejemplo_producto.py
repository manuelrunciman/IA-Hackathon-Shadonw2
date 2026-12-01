"""
Hackathon IA PUCP 2026 · Ejemplo mínimo de producto, de punta a punta.

    GFS actual (Open-Meteo)  ->  tu modelo de downscaling  ->  algo útil para un usuario

Este ejemplo hace un "alerta de heladas" muy simple para las próximas 24 horas:
  1. Descarga el pronóstico GFS actual con gfs_forecast.py (grilla 17x13).
  2. Lo pasa por `predecir()`, que devuelve mapas de 3 km (70x35) de RH, T, U, V.
  3. Marca las zonas donde la temperatura baja de 0 °C y guarda un mapa en salidas/.

`predecir()` usa el checkpoint original del fork V2 de Gracia (model_final.pt).

Uso:
    pip install -r requirements.txt
    python app/ejemplo_producto.py
    python app/ejemplo_producto.py --desde 2026-07-01 --hasta 2026-07-02   # fechas pasadas

Por defecto lee data/static.npz (se baja de la competencia en Kaggle, pestaña Data)
y guarda el mapa en app/salidas/.
"""
import argparse
import csv
import os
from pathlib import Path
from datetime import datetime, timedelta, timezone

import numpy as np

from gfs_forecast import get_gfs_forecast, make_windows
from modelo import ModeloDownscaling

VARS = ["RH", "T", "U", "V"]
APP = Path(__file__).resolve().parent          # carpeta app/
RAIZ = APP.parent                                # raíz del repositorio


# ---------------------------------------------------------------------------
# 1. MODELO ENTRENADO EN KAGGLE
# ---------------------------------------------------------------------------
def predecir(Xw, static, times, checkpoint=None):
    """
    Entrada:
      Xw     : (N, 3, 17, 13, 4) ventanas [t-2, t-1, t] del GFS, en unidades físicas
               (RH %, T K, U m/s, V m/s). Fila 0 = norte.
      static : contenido de static.npz (dem, wrf_lats, wrf_lons, ...)
    Salida:
      Y      : (N, 70, 35, 4) mapas a 3 km, mismas unidades. FILA 0 = SUR (como en Kaggle).

    Usa el mismo checkpoint y preprocesamiento que el fork V2 del notebook.
    """
    return ModeloDownscaling(checkpoint or RAIZ / "models" / "model_final.pt", static).predecir(Xw, times)


# ---------------------------------------------------------------------------
# 2. LO QUE EL PRODUCTO HACE CON LA SALIDA DEL MODELO
# ---------------------------------------------------------------------------
def alerta_heladas(Y, times, umbral_c=0.0):
    """Para cada píxel: posible helada en el periodo y hora UTC de la mínima."""
    T_c = Y[..., 1] - 273.15                               # (N, 70, 35)
    tmin = T_c.min(axis=0)
    hora_min = np.asarray(times)[T_c.argmin(axis=0)]
    helada = tmin < umbral_c
    return tmin, hora_min, helada


def a_hora_lima(t_utc):
    return (datetime.strptime(str(t_utc), "%Y%m%d%H") - timedelta(hours=5)).strftime("%a %d/%m %H:00")


def priorizar_parcelas(Y, times, static, parcelas):
    """Ordena parcelas por mínima pronosticada en la próxima noche disponible (hora Lima)."""
    fechas = [datetime.strptime(str(t), "%Y%m%d%H") - timedelta(hours=5) for t in times]
    inicio = fechas[0].replace(hour=18, minute=0)
    if fechas[0].hour < 6:
        inicio -= timedelta(days=1)
    fin = inicio + timedelta(hours=12)
    indices = [i for i, fecha in enumerate(fechas) if inicio <= fecha <= fin]
    if not indices:
        raise ValueError("El pronóstico no cubre la próxima noche (18:00–06:00 Lima)")
    salida = []
    for p in parcelas:
        lat, lon = float(p["lat"]), float(p["lon"])
        if not np.isfinite([lat, lon]).all() or not (static["wrf_lats"].min() <= lat <= static["wrf_lats"].max()
                                                  and static["wrf_lons"].min() <= lon <= static["wrf_lons"].max()):
            raise ValueError(f"Parcela fuera del dominio: {p['parcela']}")
        r = int(np.abs(static["wrf_lats"] - lat).argmin())
        c = int(np.abs(static["wrf_lons"] - lon).argmin())
        idx = min(indices, key=lambda i: Y[i, r, c, 1])
        punto = Y[idx, r, c]
        salida.append(dict(parcela=p["parcela"], cultivo=p["cultivo"], etapa=p["etapa"],
                           celda=(r, c), altitud_m=round(float(static["dem"][r, c])),
                           minima_c=round(float(punto[1] - 273.15), 1),
                           hora_lima=fechas[idx].strftime("%Y-%m-%d %H:00"),
                           rh=round(float(punto[0]), 1),
                           viento_ms=round(float(np.hypot(punto[2], punto[3])), 1)))
    return sorted(salida, key=lambda p: p["minima_c"])


def guardar_mapa(tmin, helada, static, titulo, ruta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lats, lons = static["wrf_lats"], static["wrf_lons"]
    ext = [lons.min(), lons.max(), lats.min(), lats.max()]
    fig, ax = plt.subplots(1, 2, figsize=(9, 8), constrained_layout=True)
    im = ax[0].imshow(tmin, origin="lower", extent=ext, cmap="coolwarm")   # origin=lower: fila 0 = sur
    ax[0].set_title("Temperatura mínima (°C)")
    fig.colorbar(im, ax=ax[0], shrink=0.7)
    ax[1].imshow(static["dem"], origin="lower", extent=ext, cmap="gray")
    ax[1].contourf(np.linspace(ext[0], ext[1], tmin.shape[1]), np.linspace(ext[2], ext[3], tmin.shape[0]),
                   helada.astype(float), levels=[0.5, 1.5], colors=["#4aa3ff"], alpha=0.6)
    ax[1].set_title("Zonas con helada (azul) sobre el relieve")
    for a in ax:
        a.set_xlabel("Longitud"); a.set_ylabel("Latitud")
    fig.suptitle(titulo)
    fig.savefig(ruta, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Ejemplo de producto: alerta de heladas")
    ap.add_argument("--static", default=str(RAIZ / "data" / "static.npz"), help="ruta a static.npz (de Kaggle)")
    ap.add_argument("--horas", type=int, default=24, help="horas de pronóstico hacia adelante")
    ap.add_argument("--desde", help="fecha pasada YYYY-MM-DD (opcional)")
    ap.add_argument("--hasta", help="fecha pasada YYYY-MM-DD (opcional)")
    ap.add_argument("--checkpoint", type=Path, default=RAIZ / "models" / "model_final.pt")
    ap.add_argument("--parcelas", type=Path, help="CSV propio: parcela,lat,lon,cultivo,etapa")
    a = ap.parse_args()

    if not os.path.exists(a.static):
        raise SystemExit(f"No encuentro {a.static}. Baja la data de Kaggle a la carpeta data/ (ver README).")
    static = dict(np.load(a.static))
    if a.desde:
        X, times = get_gfs_forecast(start_date=a.desde, end_date=a.hasta or a.desde)
    else:
        X, times = get_gfs_forecast(forecast_hours=a.horas, cache_path=str(APP / "gfs_cache.npz"))
    Xw, times = make_windows(X, times)
    if not a.desde:
        futuro = np.asarray(times) >= datetime.now(timezone.utc).strftime("%Y%m%d%H")
        Xw, times = Xw[futuro], np.asarray(times)[futuro]
    if not len(times):
        raise SystemExit("No hay horas futuras disponibles en la descarga/caché")
    Y = predecir(Xw, static, times, a.checkpoint)
    assert Y.shape[1:] == (70, 35, 4), f"predecir() debe devolver (N, 70, 35, 4), devolvió {Y.shape}"

    tmin, hora_min, helada = alerta_heladas(Y, times)
    os.makedirs(APP / "salidas", exist_ok=True)
    ruta = str(APP / "salidas" / "alerta_heladas.png")
    periodo = f"{a_hora_lima(times[0])} a {a_hora_lima(times[-1])} (hora de Lima)"
    guardar_mapa(tmin, helada, static, f"Alerta de heladas · {periodo}", ruta)

    print(f"Periodo: {periodo}")
    print(f"Temperatura mínima en el dominio: {tmin.min():.1f} °C")
    print(f"Zonas con helada: {100 * helada.mean():.0f}% del territorio")
    if helada.any():
        i, j = np.unravel_index(tmin.argmin(), tmin.shape)
        print(f"Punto más frío: lat {static['wrf_lats'][i]:.2f}, lon {static['wrf_lons'][j]:.2f}, "
              f"{static['dem'][i, j]:.0f} m, {tmin[i, j]:.1f} °C el {a_hora_lima(hora_min[i, j])}")
    print("Mapa guardado en", ruta)
    if a.parcelas:
        with a.parcelas.open(newline="", encoding="utf-8-sig") as f:
            parcelas = list(csv.DictReader(f))
        if not parcelas or any(not all(p.get(k) for k in ("parcela", "lat", "lon", "cultivo", "etapa")) for p in parcelas):
            raise ValueError("CSV requiere filas con parcela,lat,lon,cultivo,etapa")
        print("Prioridad relativa para revisar/proteger esta noche (misma celda puede cubrir varias parcelas):")
        for p in priorizar_parcelas(Y, times, static, parcelas):
            print(f"{p['parcela']} ({p['cultivo']}, {p['etapa']}): {p['minima_c']} °C a las {p['hora_lima']} Lima; "
                  f"RH {p['rh']} %, viento {p['viento_ms']} m/s, altitud celda {p['altitud_m']} m, celda {p['celda']}")


if __name__ == "__main__":
    main()
