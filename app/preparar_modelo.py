"""Prepara el modelo para el producto SIN tocar el notebook ni los pesos.

modelo.pt solo guarda los pesos; la app necesita además la normalización y la
climatología. Se recalculan desde data/train.npz igual que en el starter.

  python app/preparar_modelo.py                              # genera models/norm.npz
  python app/preparar_modelo.py --verificar submission.csv   # comprueba que es tu submission

Si tu modelo final se entrenó con otro corte, usa --hasta (el starter usa 2024061600).
Si usa otra normalización, genera su .npz y apúntalo en models/modelo.json.
"""
import argparse
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

import prediccion

RAIZ = Path(__file__).resolve().parents[1]


def normalizacion(hasta):
    with np.load(RAIZ / "data" / "train.npz") as z:
        X, Y, t = z["X"], z["Y"], z["times"].astype(str)
    trn = t < hasta
    h = np.array([int(k[-2:]) for k in t])
    clim = np.stack([Y[trn][h[trn] == k].mean(0) for k in range(24)])
    destino = prediccion._archivos()[1]
    np.savez_compressed(destino, mu_x=X[trn].mean((0, 1, 2)), sd_x=X[trn].std((0, 1, 2)),
                        clim=clim, anom_sd=(Y[trn] - clim[h[trn]]).std((0, 1, 2)))
    print(f"Guardado {destino} ({trn.sum()} horas de entrenamiento)")


def ventanas(X, t):
    """Como windows() del starter: si falta una hora previa, repite la hora t."""
    ts = [datetime.strptime(k, "%Y%m%d%H") for k in t]
    pos = {k: i for i, k in enumerate(ts)}
    return np.stack([[X[pos.get(k - timedelta(hours=lag), i)] for lag in (2, 1, 0)]
                     for i, k in enumerate(ts)]).astype(np.float32)


def verificar(csv, tolerancia):
    import pandas as pd
    with np.load(RAIZ / "data" / "test.npz") as z:
        X, t = z["X"], z["times"].astype(str)
    with np.load(RAIZ / "data" / "static.npz") as z:
        est = dict(z)
    P = prediccion.predecir(ventanas(X, t), t, est)
    sub = pd.read_csv(csv)
    partes = sub["id"].str.split("_", expand=True)
    ti = partes[0].map({k: i for i, k in enumerate(t)}).to_numpy()
    r, c = partes[1].astype(int).to_numpy(), partes[2].astype(int).to_numpy()
    dif = np.abs(P[ti, r, c] - sub[["RH", "T", "U", "V"]].to_numpy()).max(axis=0)
    print("Diferencia máxima por variable (RH, T, U, V):", np.round(dif, 4))
    if (dif > tolerancia).any():
        raise SystemExit("NO COINCIDE: la app no está usando el mismo modelo que tu submission.")
    print("COINCIDE: la app reproduce tu submission.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hasta", default="2024061600")
    ap.add_argument("--verificar", metavar="submission.csv")
    ap.add_argument("--tolerancia", type=float, default=0.01)
    a = ap.parse_args()
    if a.verificar:
        verificar(a.verificar, a.tolerancia)
    else:
        normalizacion(a.hasta)
