"""Adaptador del envío final de Kaggle (0.51307) + ensamble para fechas nuevas.

- Horas del periodo de prueba de Kaggle (2 jul – 4 ago 2024, cada 3 h): devuelve EXACTAMENTE la
  predicción del envío 0.51307 (`models/blend_051307.npz`, sacada del CSV enviado; SHA-256 ac7f5f79…).
  Así la noche demo muestra el modelo con el que competimos.
- Cualquier otra hora (el GFS de hoy): usa el ensamble de 7 redes `models/model_final.pt` (0.49704).
  El blend no se puede calcular para fechas nuevas: el 74 % es una predicción histórica (ver
  train/final_051307/README.md).

En models/modelo.json: "pesos" = model_final.pt, "normalizacion" = blend_051307.npz.
"""
import numpy as np

from .ensamble_shadonw import Predictor as Ensamble


class Predictor:
    def __init__(self, pesos, normalizacion, est):
        self.ensamble = Ensamble(pesos, None, est)
        with np.load(normalizacion) as z:
            self.tiempos = np.asarray(z["times"]).astype(str)
            self.Y = np.asarray(z["Y"], dtype=np.float32)          # (264, 70, 35, 4), fila 0 = sur
        self.pos = {t: k for k, t in enumerate(self.tiempos)}

    def __call__(self, Xw, tiempos):
        tiempos = np.asarray(tiempos).astype(str)
        sal = self.ensamble(Xw, tiempos)
        for n, t in enumerate(tiempos):
            k = self.pos.get(t)
            if k is not None:
                sal[n] = self.Y[k]
        return sal

    def de_kaggle(self, tiempos):
        """Qué horas salen del envío 0.51307 (para mostrarlo en la app)."""
        return np.array([str(t) in self.pos for t in tiempos])
