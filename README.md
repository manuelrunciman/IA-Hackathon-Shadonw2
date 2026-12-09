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

**Video pitch:** https://youtu.be/0jJf4i7NZRI
**Integrantes:** Carlos Miguel Bances Santamaria, Daniel Arturo Samanamud Patricio, Domingo Manuel Runciman Lavinto, Gracia Rebeca Contreras Trujillo
**Kaggle:** envío final 0.51307 (público), ver `train/final_051307/`

## Instalar y ejecutar

Python 3.12 o superior (probado con 3.13 y 3.14). La primera carga tarda ~1 min (baja el GFS y carga el modelo).

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # torch sin CUDA: mucho más liviano
pip install -r requirements.txt
# copia static.npz (pestaña Data de la competencia en Kaggle) en data/  ← único archivo que no viene en el repo; ver data/README.md (sin él la app muestra un aviso y no predice)
streamlit run app/streamlit_app.py
```

Abre http://localhost:8501.
Municipalidades: `http://localhost:8501/?vista=municipio` abre directo su sección (todos ven la misma información). Desde un celular en la misma red usa la "Network URL" de la terminal.

Opcional: define la variable de entorno `ANTHROPIC_API_KEY` para el aviso con IA (modelo configurable con `AVISO_MODELO`).

## Modelo

Hay dos modelos y conviene no confundirlos:

| | App (este repo, en vivo) | Envío final de Kaggle |
|---|---|---|
| Qué es | Ensamble de 7 redes CNN dilatadas | Mezcla de 5 familias + 2 correcciones con árboles (más de 240 modelos) |
| Score público | 0.49704 | **0.51307** |
| Archivos | `models/model_final.pt` (44.6 MB, trae la normalización) | `train/final_051307/` (código) + dataset de Kaggle (pesos) |
| Cómo se comprueba | `pytest tests` (66 pruebas) | `replay_blend20.py` → REPLAY_PASS, 646 800 filas sin diferencias |

**En la app:** el modo demo muestra una noche del periodo de prueba con las predicciones exactas del 0.51307. Con el GFS de hoy la app usa el ensamble, porque corre en CPU en segundos con el GFS de Open-Meteo; el blend de Kaggle
necesita predicciones previas y cientos de modelos. Detalle del envío final: [`train/final_051307/README.md`](train/final_051307/README.md).

| Archivo | Qué es |
|---|---|
| `models/model_final.pt` | Pesos del ensamble de 7 redes que usa la app |
| `models/modelo.json` | Adaptador que carga la app (`blend_kaggle`) |
| `models/blend_051307.npz` | Predicciones del envío final 0.51307 (264 horas del periodo de prueba, 8 MB), sacadas del CSV enviado |
| `app/prediccion/adaptadores/blend_kaggle.py` | En las horas del periodo de prueba de Kaggle devuelve **exactamente** el 0.51307; en fechas nuevas usa el ensamble |
| `app/prediccion/adaptadores/ensamble_shadonw.py` | Conecta `model_final.pt` con la app (reutiliza `app/modelo.py`) |
| `app/demo/noche_fria.npz` | Noche demo: 18 jul 2024 (periodo de prueba de Kaggle, GFS de Open-Meteo); sus horas 00, 03, …, 12 UTC salen del 0.51307 |
| `train/submission_notebook.ipynb`, `train/entrenar.py` | Entrenamiento del ensamble |
| `train/final_051307/` | Envío final 0.51307: código, manifiestos y replay |

No hace falta preparar nada: los pesos y la noche demo ya están en el repo. Para regenerar la noche demo:
`python app/preparar_demo.py`.

**Cambiar de modelo.** Añade `app/prediccion/adaptadores/mi_modelo.py` con una clase `Predictor` y cambia
`"adaptador"` en `models/modelo.json`. El frontend no se toca.

## Estructura

```text
app/streamlit_app.py   interfaz
app/nucleo/            datos GFS, semáforo, textos, mapa, boletín, aviso
app/prediccion/        todo lo que toca el modelo
app/gfs_forecast.py    el de la plantilla oficial, sin cambios
app/main.py, servicio.py, avisos.py, ...   interfaz anterior (legado; la usan algunos tests)
train/final_051307/    envío final de Kaggle (0.51307): código y verificación
```

## Datos y límites

- Entrada del modelo `(N, 3, 17, 13, 4)`, salida `(N, 70, 35, 4)` = RH (%), T (K), U, V (m/s).
- El GFS se guarda en caché y se refresca cada 3 h; si Open-Meteo falla se usa la última descarga.
- Semáforo con temperatura a 2 m: rojo ≤ 0 °C, ámbar ≤ 4 °C. Solo se muestran noches completas.
- Cada lugar usa la celda de 3 km más cercana; su altitud puede diferir de la del pueblo.
- Las coordenadas de los lugares son aproximadas. El quechua de Áncash está por validar (ver QUECHUA.md).
- `gfs_forecast.py` solo se usa en el producto, nunca para entrenar.

Pruebas: `python -m pytest tests` (66 pruebas)

## Cómo se calcula el pronóstico (para no gastar batería en el celular)

La página **no corre el modelo**: solo lee un archivo ya calculado. El cálculo lo hace aparte:

```
python app/actualizar_pronostico.py            # una vez
python app/actualizar_pronostico.py --cada 3   # repite cada 3 horas, déjalo abierto en otra terminal
```

Si cambias los pesos, vuelve a ejecutarlo (o activa el modo demo para la noche fría guardada). La página avisa si no hay pronóstico o si tiene más de 6 horas.

## Ficha del modelo (pestaña Mallas espaciales)
Las cifras que se muestran (redes, parámetros, bloques, horas de entrada) están en `models/ficha_modelo.json`.
Al cambiar los pesos, edita ese archivo; si quieres mostrar el puntaje de validación, llena `"metrica"`. El frontend no se toca.

## Gráficas de Municipio
`app/nucleo/graficas.py` dibuja en SVG propio (sin librerías): ranking de pueblos, frío según la altura, hora por hora,
próximas noches. Solo reciben datos ya calculados; no tocan el modelo.

## Tocar el mapa para elegir un pueblo
El mapa (recuadro de Leaflet) escribe el pueblo tocado en una caja de texto oculta de Streamlit (`clic-mapa`, `clic-detalle`) y la página se actualiza.
Solo funciona en local, con el recuadro en el mismo origen que la página (ya configurado).
