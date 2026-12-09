# Envío final de Kaggle · 0.51307 (público)

Archivo enviado: `blend_v11_5_v12_20s_14_v6Tab65_v5A35.csv` (29 MB; está en el dataset de Kaggle, no en GitHub) · SHA-256 `ac7f5f79ff400c38…` (coincide con la descripción del envío en Kaggle).
Autor del blend: Daniel Samanamud. Integrado al repo el 8 dic 2026.

## Qué es

Una mezcla de varias familias de modelos más dos correcciones con modelos de árboles:

```
Base = float32(0.74·P + 0.03·1C_3s + 0.04·seq24_3s + 0.05·v11_5s + 0.14·v12_20s)
RH   = clip(Base.RH, 0, 100)
TUV  = Base.TUV + alpha · (0.65·corr_V6Tab630 + 0.35·corr_V5A422)
alpha 00 UTC = (0.5625, 0.75, 0.75) · alpha 03–21 UTC = (0.45, 0.60, 0.45)
```

| Componente | Peso | Código en esta carpeta |
|---|---|---|
| P (blend histórico 0.51029) | 74 % | ver “Límite” abajo |
| 1C capacity, 3 semillas | 3 % | `codigo/train/mejora_v7/` |
| seq24 v9, 3 semillas | 4 % | `codigo/data/experimentos_mejora/seq24_v9*/` |
| v11 diurnal ConvNeXt, 5 semillas | 5 % | `codigo/data/experimentos_mejora/v11_diurnal_convnext/` |
| v12 diurnal, 20 semillas | 14 % | `codigo/data/experimentos_mejora/v12_diurnal_uno/` (mezcla: `codigo/data/experimentos_mejora/v12_diurnal_uno/faseb_20seeds/blend20.py`) |
| Corrección V6-Tab 630 | 65 % de la corrección | `codigo/data/experimentos_mejora/stacker_v6_fulloof/` |
| Corrección V5-A 422 | 35 % de la corrección | `codigo/data/experimentos_mejora/stacker_v5_viento_3reg/` |

`meta.json` lista los SHA-256 de los 247 pesos; `reportes/` tiene los informes de cada fase.

## Dónde están los pesos y predicciones (1.3 GB)

No caben en GitHub. Están en el dataset de Kaggle (privado hasta el cierre del concurso, luego público) [danielsamanamud/shadonw-blend-adaptador-completo](https://www.kaggle.com/datasets/danielsamanamud/shadonw-blend-adaptador-completo) (licencia CC0):
`pesos/` (1.1 GB), `predicciones/` y `replay/` (npz/npy congelados).

```bash
kaggle datasets download danielsamanamud/shadonw-blend-adaptador-completo -p paquete --unzip
```

## Verificar el CSV final (2 minutos, CPU)

```bash
cp train/final_051307/replay/replay_blend20.py paquete/replay/
python -B paquete/replay/replay_blend20.py
# REPLAY_PASS: 646800 filas, cero discrepancias
```

Comprobado el 8 dic 2026 en Linux (Python 3.14, numpy 2.x): **REPLAY_PASS, 646 800 filas, cero discrepancias.**
El replay recombina las predicciones congeladas con la fórmula de arriba; no reentrena los modelos.

## Límite (dicho con claridad)

- **P** (74 % de la mezcla) es una predicción histórica (el blend de 0.51029). Sus pesos originales no están en el paquete, así que el resultado completo no se puede reentrenar de cero solo con este paquete. Sí se puede verificar bit a bit.
- La app (`app/`) **no** usa este blend: usa el ensamble de 7 redes `models/model_final.pt` (0.49704), que corre en vivo en CPU con el GFS de Open-Meteo. El blend de Kaggle necesita más de 240 modelos y predicciones previas, así que no sirve para una app en tiempo real.
