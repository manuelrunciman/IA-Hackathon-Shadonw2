# models/

`model_final.pt` es el modelo que carga la app. Los pesos del envío final de Kaggle (0.51307, 1.3 GB) no caben aquí: ver `train/final_051307/README.md`.

`model_final_v2_045278.pt`: checkpoint anterior de Daniel (0.45278), solo de referencia; lo usa `train/promover_checkpoint.py`.

## Modelo actual

`model_final.pt` (44.6 MB): **ensamble de 7 redes, score público 0.49704** (30 nov), el mismo de la submission.
- 3 redes de Gracia (semillas 0, 1, 2; antes 0.49423 solas).
- 4 redes entrenadas en notebooks de CPU en paralelo con todos los datos (feb–jun): s10, s11 (weight_decay 1e-4) y s20, s21 (1e-2).
CNN con bloques dilatados (ancho 96, ventana GFS t−2, t−1, t). Todas comparten la misma normalización (MU, SD, CLIM, ...).
`app/modelo.py` (`cargar`) promedia las 7 redes, igual que la submission. Se unieron con `train/ensamblar.py`.

## Cómo lo carga la app (Streamlit)

`models/modelo.json` usa el adaptador `app/prediccion/adaptadores/ensamble_shadonw.py`, que reutiliza `app/modelo.py`.
`model_final.pt` ya trae la normalización, así que **no hace falta `norm.npz`** ni correr `preparar_modelo.py`.
Comprobado el 8 dic: la predicción por la app coincide con `app/modelo.py` (dif. máx. 1e-4) y los 66 tests pasan.
