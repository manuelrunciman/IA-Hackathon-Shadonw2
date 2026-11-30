"""
shadonw · Ensamble de varias semillas entrenadas por separado (p. ej. en varios notebooks de CPU en paralelo).

Cada notebook `shadonw-ens-<tag>-cpu` deja en su Output:
    pred_test_<tag>.npy   (horas_test, 70, 35, 4)  predicción de test en unidades físicas
    model_<tag>.pt        pesos + normalización (mismo formato que model_final.pt)

Uso (desde la raíz del repo, con data/test.npz y data/sample_submission.csv):
    python train/ensamblar.py salidas_kaggle/            # carpeta con los .npy y .pt bajados de Kaggle
→ submission.csv (promedio de todas las predicciones) y models/model_final.pt (todas las redes juntas,
  la app las promedia igual que aquí).
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

VARS = ["RH", "T", "U", "V"]


def ensamblar_predicciones(carpeta, data="data", salida="submission.csv"):
    archivos = sorted(glob.glob(os.path.join(carpeta, "**", "pred_test_*.npy"), recursive=True))
    assert archivos, f"No hay pred_test_*.npy en {carpeta}"
    P = np.mean([np.load(f) for f in archivos], axis=0)
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    tte = np.load(os.path.join(data, "test.npz"))["times"].astype(str)
    assert P.shape[0] == len(tte), (P.shape, len(tte))
    sample = pd.read_csv(os.path.join(data, "sample_submission.csv"))
    pos = {k: i for i, k in enumerate(tte)}
    parts = sample["id"].str.split("_", expand=True)
    ti = parts[0].map(pos).values
    r, c = parts[1].astype(int).values, parts[2].astype(int).values
    sub = pd.DataFrame({"id": sample["id"]})
    for k, v in enumerate(VARS):
        sub[v] = P[ti, r, c, k].round(3)
    # mismas comprobaciones que pide diseno-tecnico.md
    assert len(sub) == len(sample) and sub["id"].is_unique and np.isfinite(sub[VARS].values).all()
    sub.to_csv(salida, index=False)
    print(f"{salida}: promedio de {len(archivos)} modelos {[os.path.basename(f) for f in archivos]} · {sub.shape}")


def unir_pesos(carpeta, salida="models/model_final.pt"):
    import torch
    archivos = sorted(f for f in glob.glob(os.path.join(carpeta, "**", "model_*.pt"), recursive=True)
                      if os.path.basename(f) != "model_final.pt")
    if not archivos:
        print("(sin model_*.pt: no se unen pesos)")
        return
    cks = [torch.load(f, map_location="cpu", weights_only=False) for f in archivos]
    base = dict(cks[0])
    # la normalización sale de prepare(ALL): debe ser idéntica en todos; si no, la app no puede promediarlos
    for ck in cks[1:]:
        for k in ("MU", "SD", "CLIM", "ASD", "RSD", "YMU", "YSD", "LAPSE", "DD"):
            assert torch.allclose(ck[k], base[k], atol=1e-4), f"{k} distinto en {archivos}"
        assert ck["lags"] == base["lags"] and ck["cfg"]["width"] == base["cfg"]["width"]
    base["states"] = [s for ck in cks for s in ck["states"]]
    base["seeds"] = [ck.get("seed") for ck in cks]
    base.pop("seed", None)
    os.makedirs(os.path.dirname(salida), exist_ok=True)
    torch.save(base, salida)
    print(f"{salida}: {len(base['states'])} redes de {[os.path.basename(f) for f in archivos]}")


if __name__ == "__main__":
    carpeta = sys.argv[1] if len(sys.argv) > 1 else "salidas_kaggle"
    ensamblar_predicciones(carpeta)
    unir_pesos(carpeta)
