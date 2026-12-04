"""Elige la noche más fría (según TU modelo) y la guarda en disco para el modo demo.

  python app/preparar_demo.py                                    # GFS pasado de Open-Meteo
  python app/preparar_demo.py --desde 2026-07-01 --hasta 2026-07-07
  python app/preparar_demo.py --fuente test                      # data/test.npz, sin internet
"""
import argparse
from datetime import timedelta

import numpy as np

import prediccion
from gfs_forecast import get_gfs_forecast
from nucleo import datos, riesgo
from nucleo.lugares import ubicar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fuente", choices=["openmeteo", "test"], default="openmeteo")
    ap.add_argument("--desde", default="2026-07-01")
    ap.add_argument("--hasta", default="2026-07-07")
    a = ap.parse_args()

    est = datos.cargar_estaticos()
    if a.fuente == "test":
        with np.load(datos.STATIC.parent / "test.npz") as z:
            X, times = z["X"], z["times"].astype(str)
        destino, fuente = datos.DEMO_LOCAL, "data/test.npz de la competencia"
    else:
        X, times = get_gfs_forecast(start_date=a.desde, end_date=a.hasta)
        destino, fuente = datos.DEMO, "GFS pasado (Open-Meteo)"

    Xw, tw = datos.ventanas(X, times)
    sal = prediccion.predecir(Xw, tw, est)
    horas = [datos.a_hora_peru(t) for t in tw]
    completas = riesgo.noches_completas(horas)
    if not completas:
        raise SystemExit("El rango no contiene noches completas (18:00 a 06:00, hora de Perú).")
    celdas = [(l["i"], l["j"]) for l in ubicar(est)]
    frio = {d: np.mean([sal[ks, i, j, 1].min() for i, j in celdas]) for d, ks in completas.items()}
    noche = min(frio, key=frio.get)

    ks = completas[noche]
    ini, fin = horas[ks[0]] - timedelta(hours=2), horas[ks[-1]]
    sel = [k for k, t in enumerate(times) if ini <= datos.a_hora_peru(t) <= fin]
    datos.guardar(destino, np.asarray(X)[sel], np.asarray(times)[sel], fuente)
    print(f"Noche demo: {noche} ({fuente}) -> {destino}")


if __name__ == "__main__":
    main()
