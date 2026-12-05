# Shadonw · heladas a 3 km en la Cordillera Blanca

**Para quién:** agricultores y familias del Callejón de Huaylas, y las municipalidades que les avisan.
**Qué decide:** si esta noche hay que proteger cultivos y animales, y antes de qué hora.

Toma el GFS actual (27 km, Open-Meteo), lo lleva a 3 km con nuestro modelo de Kaggle y muestra:

- Semáforo de helada por lugar, con una frase de decisión (castellano y runasimi).
- Mapa del modelo a 3 km frente al GFS a 27 km; al tocar se ve el nombre del sitio (OpenStreetMap) o sus coordenadas, y ambos valores.
- Consulta A/B de dos lugares o dos noches.
- Vista municipal con boletín en PNG, texto para WhatsApp, tabla CSV para informes y una versión ligera (HTML sin JavaScript) para celulares básicos.
- Aviso redactado con IA (opcional), con cifras validadas; sin clave usa plantillas.
- Modo demo con una noche fría pasada guardada en disco.
- Compatible con lectores de pantalla (TalkBack, VoiceOver): encabezados, etiquetas y datos también en texto.
- Botón "Usar mi ubicación" en Mi lugar: pronóstico de tu zona (pide permiso; necesita https o localhost).

**Video pitch:** _PENDIENTE_
**Integrantes:** _PENDIENTE_

## Instalar y ejecutar

Python 3.12 o superior.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# copia static.npz (pestaña Data de Kaggle) en data/
streamlit run app/streamlit_app.py
```

Abre http://localhost:8501.
Municipalidades: `http://localhost:8501/?vista=municipio` abre directo su sección (todos ven la misma información). Desde un celular en la misma red usa la "Network URL" de la terminal.

Opcional: define `ANTHROPIC_API_KEY` para el aviso con IA (modelo configurable con `AVISO_MODELO`).

## Modelo

| Archivo | Qué es |
|---|---|
| `models/modelo.pt` | Pesos de la submission final (solo `state_dict`) |
| `models/norm.npz` | Normalización y climatología, calculadas desde `train.npz` |
| `models/modelo.json` | Qué adaptador y archivos carga la app |
| `train/submission_notebook.ipynb` | Entrenamiento reproducible |

La primera vez, o al cambiar de pesos (necesita `train.npz`, `test.npz` y `static.npz` en `data/`):

```bash
python app/preparar_modelo.py                              # genera models/norm.npz
python app/preparar_modelo.py --verificar submission.csv   # debe decir COINCIDE
python app/preparar_demo.py                                # regenera la noche demo
```

**Mejorar el modelo.** Misma arquitectura que el starter: reemplaza `modelo.pt` y repite los tres comandos.
Otra arquitectura: añade `app/prediccion/adaptadores/mi_modelo.py` con una clase `Predictor` y cambia
`"adaptador"` en `models/modelo.json`. El frontend no se toca.

## Estructura

```text
app/streamlit_app.py   interfaz
app/nucleo/            datos GFS, semáforo, textos, mapa, boletín, aviso
app/prediccion/        todo lo que toca el modelo
app/gfs_forecast.py    el de la plantilla oficial, sin cambios
```

## Datos y límites

- Entrada del modelo `(N, 3, 17, 13, 4)`, salida `(N, 70, 35, 4)` = RH (%), T (K), U, V (m/s).
- El GFS se guarda en caché y se refresca cada 3 h; si Open-Meteo falla se usa la última descarga.
- Semáforo con temperatura a 2 m: rojo ≤ 0 °C, ámbar ≤ 4 °C. Solo se muestran noches completas.
- Cada lugar usa la celda de 3 km más cercana; su altitud puede diferir de la del pueblo.
- Las coordenadas de los lugares son aproximadas. El quechua de Áncash está por validar (ver QUECHUA.md).
- `gfs_forecast.py` solo se usa en el producto, nunca para entrenar.

Pruebas: `python -m pytest tests`
