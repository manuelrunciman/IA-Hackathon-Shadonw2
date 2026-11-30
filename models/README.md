# models/

Aquí van los **pesos de tu modelo final**: los mismos que generaron tu submission de Kaggle y que carga tu producto.

- Guarda solo los pesos, sin el estado del optimizador. Por ejemplo, en PyTorch: `torch.save(model.state_dict(), "models/modelo.pt")`.
- Si aun así pasan de **100 MB** (el límite de GitHub), súbelos a Google Drive o Hugging Face, con acceso para cualquiera con el link, y pon el link en el README principal y aquí.

Link a los pesos (solo si no están en esta carpeta): [pegar link]

## Modelo actual

`model_final.pt` (19.6 MB): modelo de Gracia, **score público 0.49423** (26 nov). 3 semillas (0, 1, 2) de la CNN con bloques dilatados
(ancho 96, ventana GFS de horas t−2, t−1, t), entrenadas con todos los datos (feb–jun). Incluye la normalización (MU, SD, CLIM, ...).
Lo carga `app/modelo.py` (`cargar`), que promedia las 3 redes igual que el notebook `train/submission_notebook.ipynb`.
