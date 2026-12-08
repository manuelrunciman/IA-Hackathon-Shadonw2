"""Adaptador para nuestro modelo final: models/model_final.pt (ensamble de 7 redes, 0.49704).

No copia la red: usa app/modelo.py, que tiene la misma arquitectura que el notebook de la
submission y promedia las redes igual que ella. model_final.pt ya trae la normalización
(MU, SD, CLIM, ...), por eso en models/modelo.json "normalizacion" apunta al mismo archivo.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # app/ (para importar modelo)
import modelo  # noqa: E402


class Predictor:
    def __init__(self, pesos, normalizacion, est):
        ck = torch.load(pesos, map_location="cpu", weights_only=False)
        self.m = modelo.Modelo(ck, est)
        if self.m.c.lags != [2, 1, 0]:
            raise ValueError(f"El contrato de la app usa ventanas [t-2, t-1, t]; el modelo pide {self.m.c.lags}")

    def __call__(self, Xw, tiempos):
        return self.m.predecir_ventanas(np.asarray(Xw, np.float32), modelo.horas_utc(tiempos))
